"""Offline regression cases for M2 data integrity and conservative calibration."""

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from franka_twin import cli
from franka_twin.core import RunData, load_profile
from franka_twin.ident import (
    FrictionFitResult,
    assert_disjoint_splits,
    build_friction_windows,
    estimate_chirp_frf_latency,
    extract_dwell_observations,
    fit_franky_symmetric_approximation,
    identify_dynamic_inertia,
    identify_static_payload,
    pipeline,
)
from franka_twin.ident.payload import _validate_data
from franka_twin.sim import (
    ActuatorPlant,
    PlantConfig,
    RigidBodyModel,
    cad_scaled_dm4310_payload,
    default_panda_armature,
    frames_to_run_data,
    generate_fourier_run,
    generate_paired_dwell_runs,
)

H = 0.001
MASSES = ("m_ee", "m_load", "m_total")
TRAIN = "03_fourier_train_slow"
VAL = "05_fourier_val_select"
TEST = "06_fourier_test_final"


@pytest.fixture(scope="module")
def dwells():
    profile = load_profile(Path(__file__).resolve().parents[1] / "configs/dm4310_d435i.yaml")
    return generate_paired_dwell_runs(profile, cad_scaled_dm4310_payload(), noise_std_tau=0)


@pytest.fixture(scope="module")
def prior(dwells):
    result = identify_static_payload(*dwells, RigidBodyModel())
    assert result.static_accepted is True
    return result


@pytest.mark.parametrize("missing", [*[(k,) for k in MASSES], MASSES])
def test_missing_mass_channels(dwells, missing):
    run = deepcopy(dwells[0])
    for key in missing:
        del run.arrays[key]
    with pytest.raises(ValueError, match="m_ee, m_load, m_total"):
        extract_dwell_observations(run)
    with pytest.raises(ValueError, match="mass channels"):
        _validate_data(run, H, continuous=False)
    if missing == MASSES:
        assert extract_dwell_observations(run, allow_nonzero_load=True)
    else:
        with pytest.raises(ValueError, match="mass channels"):
            extract_dwell_observations(run, allow_nonzero_load=True)


def test_relabelled_frozen_pose(dwells):
    runs = deepcopy(dwells)
    for run in runs:
        target = np.asarray(run.segments[0]["target_q"]) + 9.9e-5
        for seg in run.segments[-2:]:
            seg["target_q"] = target.tolist()
    with pytest.raises(ValueError, match="target_q"):
        identify_static_payload(*runs, RigidBodyModel())


def _trace(seed, n=600):
    rng = np.random.default_rng(seed)
    return RunData(
        meta={"experiment_id": str(seed)},
        arrays={
            "t_abs": H * np.arange(n),
            "dt": np.full(n, H),
            "t_robot_ms": np.arange(n),
            **{k: rng.normal(size=(n, 7)) for k in ("q", "dq", "tau_J", "tau_cmd")},
            **{k: np.zeros(n) for k in MASSES},
        },
    )


def test_cropped_run_and_interior_window_leakage(prior):
    train = _trace(1)
    cropped = RunData(
        {"experiment_id": "renamed"},
        arrays={key: values[1:].copy() for key, values in train.arrays.items()},
    )
    cropped.arrays["tau_cmd"][:] = 0
    with pytest.raises(ValueError, match="window fingerprint"):
        assert_disjoint_splits([train], [cropped])
    result = identify_dynamic_inertia([train], [cropped], prior)
    assert not result.accepted and "window fingerprint" in result.reason
    assert_array_equal(result.inertia_flange_3x3, prior.inertia_flange_3x3)

    val, test = _trace(2), _trace(3)
    assert_disjoint_splits([train], [val], [test])
    for key in ("q", "dq", "tau_J"):
        test.arrays[key][117:367] = np.round(val.arrays[key][31:281], 8)
    with pytest.raises(ValueError, match="window fingerprint"):
        assert_disjoint_splits([train], [val], [test])
    val.meta.update(train.meta)
    result = identify_dynamic_inertia([train], [val], prior)
    assert not result.accepted and "experiment_id" in result.reason


def test_recorded_inertia_requires_all_mass_channels(prior):
    train = _trace(1)
    train.arrays["tau_cmd"][:] = 0
    for key in MASSES:
        del train.arrays[key]
    result = identify_dynamic_inertia([train], [_trace(2)], prior)
    assert not result.accepted and "mass channels" in result.reason


def test_static_baseline_rejection_and_prior_retention(dwells):
    bare, loaded = deepcopy(dwells)
    rb = RigidBodyModel()
    for seg in loaded.segments[16:]:
        a, b = seg["start"], seg["end"]
        loaded.arrays["tau_J"][a:b] = rb.gravity(loaded.arrays["q"][a])
    failed = identify_static_payload(bare, loaded, rb)
    assert failed.heldout_gravity_rms_nm > failed.heldout_zero_rms_nm
    assert failed.static_accepted is False
    result = identify_dynamic_inertia([], [], failed)
    assert result.accepted is False and result.reason == "Static payload validation failed"
    assert_array_equal(result.inertia_flange_3x3, failed.inertia_flange_3x3)


class _UnitArm:
    def mass_matrix(self, q):
        return np.eye(7)

    def gravity(self, q):
        return np.zeros(7)

    def kinetic_energy_grad_q(self, q, v):
        return np.zeros(7)


@pytest.mark.parametrize("smooth", [True, False])
def test_filter_warms_before_delay_and_resets_at_clock_break(smooth):
    run = _trace(1, 160)
    a = run.arrays
    a["dq"][:] = 0.1
    a["dq"][:, -1] = 0
    a["t_robot_ms"][80:] += 1
    a["tau_cmd"][:80] += 5
    expected = np.zeros_like(a["tau_cmd"])
    plant = ActuatorPlant(PlantConfig(delay_steps=3, command_lpf_cutoff_hz=100))
    for i, cmd in enumerate(a["tau_cmd"]):
        if i == 80:
            plant.reset()
        plant.step(cmd)
        expected[i] = plant._u_filt
    data = build_friction_windows(
        [run],
        _UnitArm(),
        command_lpf_cutoff_hz=100,
        delay_steps=3,
        window_steps=10,
        smooth_velocity=smooth,
    )
    assert data.start_index[0] == 3 + 6 * smooth
    assert np.any(data.start_index == 83 + 6 * smooth)
    for i, j, y in zip(data.start_index, data.joint_index, data.y_signed, strict=True):
        assert y == pytest.approx(expected[i : i + 10, j].mean(), abs=1e-12)
    assert_allclose(
        data.rest.y_signed,
        [
            expected[i : i + 10, -1].mean()
            for start in (3, 83)
            for i in range(start, start + 70, 10)
        ],
    )


@pytest.fixture(scope="module")
def simulated_runs():
    plant = ActuatorPlant(
        PlantConfig(friction_model="M0", delay_steps=2, command_lpf_cutoff_hz=100)
    )
    runs = {}
    for seed, name in enumerate((TRAIN, VAL, TEST)):
        plant.reset(dq=np.full(7, 0.12))
        commands = np.random.default_rng(seed).normal(0, 0.02, (120, 7))
        runs[name] = frames_to_run_data(
            [plant.step(cmd) for cmd in commands],
            {"experiment_id": name, "command_lpf_cutoff_hz": 100},
        )
    return runs


@pytest.fixture
def session(monkeypatch, simulated_runs):
    # Tests mutate metadata and arrays, but need only one plant simulation.
    runs = deepcopy(simulated_runs)
    monkeypatch.setattr(pipeline, "_load_optional_run", lambda path: runs.get(path.name))
    return runs


def _calibrate(tmp_path, **options):
    return pipeline.run_offline_calibration(
        tmp_path, tmp_path, models=("M0",), generate_plots=False, **options
    )


def test_pipeline_uses_momentum_and_100hz_in_fit_and_both_evaluations(
    session, tmp_path, monkeypatch
):
    def momentum(run, rb, **kwargs):
        assert kwargs["window_steps"] == 20 and kwargs["command_lpf_cutoff_hz"] == 100
        return SimpleNamespace(best_lag=2, is_ambiguous=False, valid_joints=[0], warnings=[])

    monkeypatch.setattr(pipeline, "estimate_momentum_latency", momentum)
    # The fixture's plant has no rotor inertia.
    report = _calibrate(tmp_path, armature_mode="zero")
    assert report["armature_source"] == "zero_default"
    assert_array_equal(report["armature"], np.zeros(7))
    assert report["delay_steps"] == 2 and report["command_lpf_cutoff_hz"] == 100
    for split in ("val_select", "test_final"):
        assert report[split]["M0"]["l1"]["rmse_nm"]["all_7"] < 1e-10
    fit = FrictionFitResult.load(tmp_path / "friction_models/M0.json")
    assert fit.metadata["command_lpf_cutoff_hz"] == 100 and fit.delay_steps == 2
    params = json.loads((tmp_path / "calibrated_params.json").read_text())
    assert params["command_lpf_cutoff_hz"] == 100


@pytest.mark.parametrize(
    "model, source, expected",
    [
        ("panda", "default_panda_armature", default_panda_armature()),
        ("fr3", "zero_default", np.zeros(7)),
    ],
)
def test_pipeline_default_armature(session, tmp_path, model, source, expected):
    report = _calibrate(tmp_path, delay_override=2, robot_model=model)
    assert report["armature_source"] == source
    assert report["bias_source"] == "zero"
    assert_array_equal(report["bias_torque_nm"], np.zeros(7))
    params = json.loads((tmp_path / "calibrated_params.json").read_text())
    assert_array_equal(params["armature"], expected)
    assert_array_equal(report["armature"], expected)


def test_pipeline_armature_precedence(session, tmp_path):
    session[TRAIN].meta["ground_truth"] = {"armature": [0.02] * 7}
    report = _calibrate(tmp_path, delay_override=2, armature_mode="iv")
    assert report["armature_source"] == "synthetic_ground_truth_prior"
    assert_array_equal(report["armature"], [0.02] * 7)
    explicit = np.full(7, 0.03)
    report = _calibrate(tmp_path, delay_override=2, armature_mode="zero", armature=explicit)
    assert report["armature_source"] == "explicit_prior"
    assert_array_equal(report["armature"], explicit)


def test_calibrate_cli_iv_and_training_bias_replay(session, tmp_path, monkeypatch, capsys):
    armature = 0.8 * default_panda_armature()
    train = generate_fourier_run(
        load_profile("configs/bare.yaml"), duration_s=1.2, amplitude=0.05, armature=armature
    )
    train.meta.pop("ground_truth")
    train.meta["reference_active"] = True
    train.arrays["tau_cmd"][:, 0] -= 1.0
    session[TRAIN] = train
    for name in (VAL, TEST):
        session[name].meta.pop("command_lpf_cutoff_hz")

    evaluate = pipeline.evaluate_model_suite
    replay_configs = []

    def record_configs(run, configs, **kwargs):
        replay_configs.append(configs)
        return evaluate(run, configs, **kwargs)

    monkeypatch.setattr(pipeline, "evaluate_model_suite", record_configs)
    args = [
        "calibrate", "--session", str(tmp_path), "--output", str(tmp_path),
        "--models", "M0", "M1", "--no-plot", "--delay-override", "2",
        "--armature-mode", "iv", "--estimate-bias",
    ]
    assert cli.main(args) == 0
    assert "iv_estimated" in capsys.readouterr().out
    report = json.loads((tmp_path / "calibration_report.json").read_text())
    params = json.loads((tmp_path / "calibrated_params.json").read_text())
    assert params["delay_steps"] == 2
    assert params["armature_source"] == report["armature_source"] == "iv_estimated"
    assert_allclose(params["armature"], armature, atol=0.002)
    assert_array_equal(params["armature"], report["armature"])
    assert report["bias_source"] == "training_ols_intercept"
    assert report["bias_torque_nm"][0] == pytest.approx(-1.0, abs=0.01)
    assert_array_equal(params["bias_torque_nm"], report["bias_torque_nm"])
    assert len(replay_configs) == 2
    for configs in replay_configs:
        for config in configs.values():
            assert_array_equal(config.bias_torque_nm, params["bias_torque_nm"])


def test_pipeline_iv_requires_active_reference(session, tmp_path):
    with pytest.raises(ValueError, match="IV armature requires an active dq_ref"):
        _calibrate(tmp_path, delay_override=2, armature_mode="iv")


@pytest.mark.parametrize("bad", [None, 80, -1])
def test_pipeline_inconsistent_filters(session, tmp_path, bad):
    session[TEST].meta["command_lpf_cutoff_hz"] = bad
    with pytest.raises(ValueError, match="command_lpf_cutoff_hz"):
        _calibrate(tmp_path, delay_override=2)


@pytest.mark.parametrize("best, ambiguous", [(None, True), (None, False), (0, True), (2, True)])
def test_pipeline_no_silent_zero_delay(session, tmp_path, monkeypatch, best, ambiguous):
    estimate = SimpleNamespace(best_lag=best, is_ambiguous=ambiguous, valid_joints=[], warnings=[])
    monkeypatch.setattr(pipeline, "estimate_momentum_latency", lambda *a, **kw: estimate)
    with pytest.raises(ValueError, match="No unambiguous latency estimate available"):
        _calibrate(tmp_path)
    assert not (tmp_path / "calibrated_params.json").exists()


def test_pipeline_static_gate_and_explicit_zero(session, tmp_path, dwells, prior, monkeypatch):
    session.update(
        bare_dwells=dwells[0],
        loaded_dwells=dwells[1],
        inertia_wrist_train=session[TRAIN],
        inertia_wrist_val=session[VAL],
    )
    monkeypatch.setattr(
        pipeline, "identify_static_payload", lambda *a, **kw: replace(prior, static_accepted=False)
    )
    monkeypatch.setattr(pipeline, "identify_dynamic_inertia", lambda *a, **kw: pytest.fail())
    with pytest.warns(RuntimeWarning, match="UNMODELED PAYLOAD WARNING"):
        report = _calibrate(tmp_path, delay_override=0, full_inertia=True)
    assert report["delay_steps"] == 0
    assert report["payload"]["static_accepted"] is False
    assert report["inertia_excitability"] == {}
    assert json.loads((tmp_path / "calibrated_params.json").read_text())["payload"] is None


@pytest.mark.parametrize("clock", ["t_abs", "dt", "t_robot_ms"])
def test_chirp_clock_alone_and_in_pipeline(clock, session, tmp_path):
    run = _trace(5, 2100)
    run.meta["command_lpf_cutoff_hz"] = 100
    a = run.arrays
    a[clock][1000] = a[clock][999] - 1 if clock != "dt" else 2 * H
    kwargs = {"dt_array" if clock == "dt" else clock: a[clock]}
    with pytest.raises(ValueError, match="Clock discontinuity"):
        estimate_chirp_frf_latency(a["tau_cmd"], a["dq"], 3, **kwargs)
    session["chirp_j4"] = run
    with pytest.raises(ValueError, match="Clock discontinuity"):
        _calibrate(tmp_path)


def _fit(name, **params):
    z = np.zeros(7)
    return FrictionFitResult(
        name,
        {key: np.full(7, value, float) for key, value in params.items()},
        z,
        z,
        0,
        z.astype(int),
        z,
        [],
        [],
        {},
    )


def test_quadratic_and_zero_intercept_have_exact_slope_bound():
    fit = _fit("M2", coulomb=0, viscous=0, d2=1, d3=0)
    out = fit_franky_symmetric_approximation(fit)
    s = 0.0003
    assert np.all(out["coulomb"] * np.tanh(s / 0.03) + out["viscous"] * s <= 0.5 * s**2)
    assert_array_equal(out["max_torque"], 0)
    fit.params["viscous"][:] = 0.15
    out = fit_franky_symmetric_approximation(fit)
    assert np.all(out["coulomb"] / 0.03 + out["viscous"] <= 0.075)
    assert np.all(out["max_torque"] > 0)


def test_axis_speed_limits_and_off_grid_discount():
    limits = np.linspace(0.04, 2.3, 7)
    fit = _fit("M4", coulomb=0.001, viscous=0.3, stribeck_delta=0.45, v_stribeck=0.013)
    out = fit_franky_symmetric_approximation(fit, velocity_max=limits, discount=0.8)
    assert_allclose(out["max_torque"], out["coulomb"] + out["viscous"] * limits)
    s = np.geomspace(1e-12, 1, 100003)[:, None] * limits
    force = 0.001 + 0.3 * s + 0.45 * np.exp(-((s / 0.013) ** 2))
    assert np.all(out["coulomb"] * np.tanh(s / 0.03) + out["viscous"] * s <= 0.8 * force)
    for invalid in (np.ones(6), np.ones((1, 7)), [1] * 6 + [0], np.nan):
        with pytest.raises(ValueError, match="velocity_max"):
            fit_franky_symmetric_approximation(fit, velocity_max=invalid)


def test_unmodeled_payload_warning_in_pipeline(session, tmp_path):
    # 1. Pure bare session with no loaded_dwells and full_inertia=False -> no payload warning
    for run in session.values():
        run.meta["profile"] = "bare"
    report_bare = _calibrate(tmp_path / "bare_out", delay_override=0, full_inertia=False)
    assert report_bare["warnings"] == []

    # 2. Loaded session (non-bare profile + loaded_dwells without bare_dwells + full_inertia) -> warns!
    for run in session.values():
        run.meta["profile"] = "dm4310_d435i"
    session["loaded_dwells"] = _trace(9, 200)
    with pytest.warns(RuntimeWarning) as emitted:
        report_loaded = _calibrate(tmp_path / "loaded_out", delay_override=0, full_inertia=True)
    assert any("UNMODELED PAYLOAD WARNING" in str(w.message) for w in emitted)
    assert any("--full-inertia was skipped" in str(w.message) for w in emitted)
    assert any("UNMODELED PAYLOAD WARNING" in w for w in report_loaded["warnings"])
    assert any("--full-inertia was skipped" in w for w in report_loaded["warnings"])
    params = json.loads((tmp_path / "loaded_out" / "calibrated_params.json").read_text())
    assert params["warnings"] == report_loaded["warnings"]
