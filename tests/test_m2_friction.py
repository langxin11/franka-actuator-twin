"""Offline M2 tests on torque-driven simulations and analytic momentum traces."""

from __future__ import annotations

import json
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

import franka_twin.ident.friction as friction
from franka_twin.core import load_profile, save_run
from franka_twin.core.run import RunData
from franka_twin.ident import (
    FrictionFitResult,
    assert_disjoint_splits,
    build_friction_windows,
    detect_contaminated_samples,
    detect_rest_and_breakaway,
    estimate_momentum_latency,
    fit_franky_symmetric_approximation,
    fit_friction_model,
    fit_friction_suite,
    run_data_fingerprint,
)
from franka_twin.ident.pipeline import _json_safe, run_offline_calibration
from franka_twin.sim import (
    ActuatorPlant,
    PlantConfig,
    RigidBodyModel,
    default_m1_friction_params,
    default_panda_armature,
    frames_to_run_data,
    generate_fourier_run,
)
from franka_twin.sim.plant import _m5_forward, plant_config_from_params
from test_m2_mujoco_plant import m5_params

H = 0.001
ROTOR = np.linspace(0.035, 0.065, 7)
BIAS = np.linspace(-0.03, 0.03, 7)
VS = np.geomspace(0.002, 0.3, 24)[18]
FC = np.linspace(0.12, 0.18, 7)
B = np.linspace(0.21, 0.15, 7)
PARAMS = {
    "M0": {},
    "M1": dict(coulomb=FC, viscous=B),
    "M2": dict(coulomb=FC, viscous=B, d2=0.09, d3=0.065),
    "M3": dict(coulomb_neg=FC, viscous_neg=B, coulomb_pos=FC * 1.4, viscous_pos=B * 0.7),
    "M4": dict(coulomb=FC, viscous=B, stribeck_delta=0.16, v_stribeck=VS),
}


def _plant_runs(name):
    plant = ActuatorPlant(
        PlantConfig(
            friction_model=name, friction_params=PARAMS[name], armature=ROTOR, bias_torque_nm=BIAS
        )
    )
    runs = []
    # Start from steady sliding in both directions. Supply the known equilibrium
    # command and let the plant advance all 41 states without resetting velocity.
    for direction in (-1, 1):
        for s in (0.025, 0.06, 0.1, 0.18, 0.4, 0.7, 1.0, 1.35):
            v = np.full(7, s * direction)
            plant.reset(dq=v)
            force = FC + B * s
            if name == "M0":
                force = np.zeros(7)
            if name == "M2":
                force += 0.09 * s**2 + 0.065 * s**3
            if name == "M3" and direction == 1:
                force = FC * 1.4 + B * 0.7 * s
            if name == "M4":
                force += 0.16 * np.exp(-((s / VS) ** 2))
            frames = []
            for _ in range(41):
                u = direction * force + BIAS + plant.true_rb.coriolis(plant.q_raw, plant.dq)
                frames.append(plant.step(u))
            runs.append(frames_to_run_data(frames, {"experiment_id": len(runs)}))
    return build_friction_windows(
        runs, plant.true_rb, smooth_velocity=False, armature=ROTOR, bias_torque=BIAS
    )


@pytest.mark.parametrize("name", PARAMS)
@pytest.mark.integration
def test_plant_recovery_and_serialization(name, tmp_path):
    windows = _plant_runs(name)
    result = fit_friction_model(name, windows)
    assert not result.degraded_joints
    assert_allclose(result.train_window_counts, 16)
    assert np.max(result.train_rmse_per_joint) < 0.003
    params = result.to_plant_friction_params()
    assert params.keys() == PARAMS[name].keys()
    for key, truth in PARAMS[name].items():
        assert_allclose(params[key], truth, atol=0.004, err_msg=key)
    if name == "M4":
        assert_allclose(params["v_stribeck"], VS)
        assert (params["stribeck_delta"] > 0.15).all()
    path = tmp_path / "model.json"
    result.save(path)
    loaded = FrictionFitResult.load(path)
    assert_allclose(loaded.train_rmse_per_joint, result.train_rmse_per_joint)
    for key in params:
        assert_allclose(loaded.params[key], params[key])
    ActuatorPlant(
        PlantConfig(friction_model=name, friction_params=loaded.to_plant_friction_params())
    )


class Arm:
    def mass_matrix(self, q):
        return np.eye(7) * 0.6

    def gravity(self, q):
        return np.zeros(7)

    def kinetic_energy_grad_q(self, q, v):
        return np.zeros(7)


def _trace(v, lag=0):
    v = np.broadcast_to(np.asarray(v)[:, None], (len(v), 7)).copy()
    n = len(v)
    q = H * np.cumsum(v, axis=0) - H * v
    u = np.zeros_like(v)
    drive = (0.6 + ROTOR) * np.diff(v, axis=0) / H + FC * np.sign(v[:-1]) + B * v[:-1] + BIAS
    u[: n - lag - 1] = drive[lag:]
    return RunData(
        {"experiment_id": "trace"},
        arrays=dict(
            q=q, dq=v, tau_cmd=u, dt=np.full(n, H), t_abs=np.arange(n) * H, t_robot_ms=np.arange(n)
        ),
    )


def _excited(lag=0):
    t = H * np.arange(2000)
    return _trace(0.55 * np.sin(13 * t) + 0.07 * np.cos(135 * t), lag)


def test_classical_suite_is_torch_free_and_averages_nonlinear_bases(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    run = _excited()
    v = run.arrays["dq"]
    run.arrays["tau_cmd"] += 0.09 * v * abs(v) + 0.065 * v**3
    windows = build_friction_windows(
        [run], Arm(), smooth_velocity=False, armature=ROTOR, bias_torque=BIAS
    )
    suite = fit_friction_suite(windows)
    assert suite.keys() == PARAMS.keys()
    assert friction.FRICTION_MODELS.keys() >= suite.keys()
    for key, truth in PARAMS["M2"].items():
        assert_allclose(suite["M2"].params[key], truth, atol=1e-10)
    assert_allclose(suite["M2"].train_rmse_per_joint, 0, atol=1e-12)


def test_missing_direction_and_conservative_export():
    run = _trace(np.linspace(0.1, 1, 250))
    windows = build_friction_windows(
        [run], Arm(), smooth_velocity=False, armature=ROTOR, bias_torque=BIAS
    )
    m1 = fit_friction_model("M1", windows)
    m3 = fit_friction_model("M3", windows)
    assert m3.degraded_joints == list(range(7))
    for key in ("coulomb", "viscous"):
        assert_allclose(m3.params[key + "_neg"], m1.params[key])
    for invalid in (dict(discount=0), dict(discount=0.86), dict(velocity_epsilon=0.019)):
        with pytest.raises(ValueError):
            fit_franky_symmetric_approximation(m1, **invalid)
    export = fit_franky_symmetric_approximation(m1)
    assert_allclose(export["coulomb"], FC * 0.5)
    assert_allclose(export["viscous"], B * 0.5)
    assert_allclose(export["max_torque"], (FC + B * 1.5) * 0.5)
    assert np.isfinite(export["rmse_per_joint"]).all()


def test_rank_deficient_direction_and_stribeck_boundary():
    negative = _trace(np.full(150, -0.2))
    positive = _trace(np.linspace(0.03, 0.7, 160))
    windows = build_friction_windows(
        [negative, positive], Arm(), smooth_velocity=False, armature=ROTOR, bias_torque=BIAS
    )
    m3 = fit_friction_model("M3", windows)
    assert m3.degraded_joints == list(range(7))
    assert len(m3.warnings) == 7 and all("-1" in msg for msg in m3.warnings)
    m4 = fit_friction_model("M4", windows, stribeck_grid=[0.1, 0.2])
    assert m4.degraded_joints == list(range(7))
    assert any("boundary" in msg for msg in m4.warnings)
    with pytest.raises(ValueError, match="stribeck_grid"):
        fit_friction_model("M4", windows, stribeck_grid=[0.0])


def test_contamination_and_clock_boundaries():
    run = _trace(np.full(160, 0.1))
    a = run.arrays
    a["tau_J_d"] = a["tau_cmd"].copy()
    a["tau_J_d"][20, 2] += 0.99995
    a["tau_cmd"][51, 4] = a["tau_J_d"][51, 4] = -2
    a["dq"][85, 0] = np.nan
    a["t_robot_ms"][130:] += 1
    a["tau_J_d"][129, 3] += 1
    report = detect_contaminated_samples(run, delay_steps=2, torque_limits=np.full(7, 2))
    assert report.reason_counts == dict(rate_limit=2, torque_limit=1, nonfinite=1)
    np.testing.assert_array_equal(np.flatnonzero(report.mask), np.r_[22:29, 53:60, 85])
    assert report.contaminated_fraction == pytest.approx(15 / 160)
    windows = build_friction_windows(
        [run],
        Arm(),
        delay_steps=2,
        window_steps=10,
        stride_steps=1,
        max_delta_tau=1,
        torque_limits=2,
        smooth_velocity=False,
    )
    assert len(windows.start_index)
    for i in np.unique(windows.start_index):
        assert not report.mask[i : i + 11].any()
        assert i + 10 < 130 or i >= 132


def test_no_history_or_smoothing_across_breaks():
    run = _trace(np.full(200, 0.1))
    run.arrays["t_abs"][80:] += H
    run.arrays["dq"][80:] *= -1
    run.segments = [
        dict(start=12, end=150, contiguous_start=11),
        dict(start=150, end=180, usable=False),
        dict(start=180, end=200),
    ]
    with pytest.warns(RuntimeWarning, match="short block"):
        w = build_friction_windows([run, run], Arm(), delay_steps=3, stride_steps=1)
    for r in [0, 1]:
        idx = w.start_index[(w.run_index == r) & (w.joint_index == 0)]
        np.testing.assert_array_equal(idx, np.r_[20:34, 89:104])
    assert_allclose(abs(w.v_win), 0.1)
    assert_allclose(w.c_plus_g_bar, 0)
    assert_allclose(w.q_bar[0], run.arrays["q"][20:60, 0].mean())


def test_duplicate_id_or_fingerprint():
    run = _excited()
    other = deepcopy(run)
    other.arrays["tau_cmd"][0, 1] += 0.5
    with pytest.raises(ValueError, match="experiment_id"):
        assert_disjoint_splits([run], [other])
    other.meta["experiment_id"] = "another"
    assert_disjoint_splits([run], [other])
    copied = deepcopy(run)
    copied.meta["experiment_id"] = "copied"
    copied.arrays["t_abs"] += 42
    assert run_data_fingerprint(run) == run_data_fingerprint(copied)
    with pytest.raises(ValueError, match="fingerprint"):
        assert_disjoint_splits([run], [other], [copied])


@pytest.mark.parametrize("iv", [True, False])
def test_armature_estimation(iv):
    run = _excited(lag=2)
    run.arrays["dq_ref"] = run.arrays["dq"].copy()
    run.meta["reference_active"] = iv
    windows = build_friction_windows(
        [run],
        Arm(),
        delay_steps=2,
        estimate_armature=True,
        smooth_velocity=False,
        bias_torque=BIAS if iv else None,
    )
    assert windows.metadata["armature_method"] == ("IV" if iv else "NNLS")
    assert_allclose(windows.armature, ROTOR, atol=1e-10)
    assert_allclose(windows.bias_torque, BIAS, atol=1e-10)
    assert_allclose(fit_friction_model("M1", windows).train_rmse_per_joint, 0, atol=1e-10)
    if iv:
        run.arrays["dq_ref"][:] = 0
        with pytest.raises(ValueError, match="weak IV"):
            build_friction_windows([run], Arm(), estimate_armature=True)
    with pytest.raises(ValueError, match="armature"):
        build_friction_windows([run], Arm(), armature=-ROTOR)


def test_integrated_noisy_latency_and_registered_gravity():
    run = _excited(lag=2)
    a = run.arrays
    a["dq"] += np.random.default_rng(106).normal(0, 5e-4, a["dq"].shape)
    a["t_robot_ms"][910:] += 7
    a["tau_cmd"][909] = 1e5
    run.segments = [dict(start=15, end=1950, contiguous_start=12)]
    rb = Arm()
    rb.has_payload = True
    with pytest.warns(RuntimeWarning, match="bare-only"):
        result = estimate_momentum_latency(run, rb, window_steps=20)
    assert result.best_lag == 2 and not result.is_ambiguous
    assert any("g_cfg" in msg for msg in result.warnings)
    v = a["dq"][:, 0]
    count = sum(
        np.min(v[k : k + 21]) > 0.02 or np.max(v[k : k + 21]) < -0.02
        for k in np.r_[22:890, 920:1930]
    )
    assert result.sample_counts_per_joint[0] == count
    assert max(result.scores_by_lag.values()) < 5
    rb.gravity = lambda q: 20 * q
    registered = Arm()
    a["tau_cmd"][:-2] += 20 * a["q"][2:]
    corrected = estimate_momentum_latency(run, rb, reg_rb_model=registered, window_steps=20)
    assert not any("g_cfg" in msg for msg in corrected.warnings)
    assert corrected.scores_by_lag[2] == pytest.approx(result.scores_by_lag[2])
    with pytest.raises(ValueError, match="window_steps"):
        estimate_momentum_latency(run, rb, window_steps=0)


@pytest.mark.parametrize("duration, ambiguous", [(3, False), (5, True)])
@pytest.mark.integration
def test_integrated_latency_on_noisy_plant(duration, ambiguous):
    profile = load_profile(Path(__file__).resolve().parents[1] / "configs/bare.yaml")
    run = generate_fourier_run(profile, duration_s=duration, delay_steps=2, noise_std_dq=5e-4)
    rb = RigidBodyModel()
    result = estimate_momentum_latency(run, rb, window_steps=20)
    assert result.best_lag == 2
    assert result.is_ambiguous == ambiguous
    if ambiguous:
        assert any("Flat" in msg for msg in result.warnings)
    else:
        data = build_friction_windows([run], rb, delay_steps=2, armature=default_panda_armature())
        fitted = fit_friction_model("M1", data)
        assert fitted.train_rmse_per_joint.max() < 0.02
        for key, truth in default_m1_friction_params().items():
            assert_allclose(fitted.params[key], truth, atol=0.01)


def _releases():
    run = _trace(np.r_[np.zeros(40), np.full(80, 0.1), np.zeros(40), np.full(80, -0.1)])
    u = run.arrays["tau_cmd"]
    u[:39] += 0.3
    u[120:159] -= 0.24
    return run


def test_training_bias_restores_symmetric_m3_and_breakaway():
    runs = [_excited(), _releases()]
    injected = BIAS.copy()
    injected[0] = -1.0
    for run in runs:
        run.arrays["tau_cmd"][:, 0] += injected[0] - BIAS[0]
    options = dict(smooth_velocity=False, armature=ROTOR)
    data = build_friction_windows(runs, Arm(), estimate_bias=True, **options)
    assert data.metadata["bias_source"] == "training_ols_intercept"
    assert_allclose(data.bias_torque, injected, atol=1e-12)
    expected = build_friction_windows(runs, Arm(), bias_torque=injected, **options)
    assert expected.metadata["bias_source"] == "explicit"
    assert_allclose(data.y_signed, expected.y_signed, atol=1e-12)
    assert_allclose(data.y_mag, expected.y_mag, atol=1e-12)
    assert data.rest.is_breakaway.sum() == 14
    assert_allclose(data.rest.y_signed, expected.rest.y_signed, atol=1e-12)
    fit = fit_friction_model("M3", data)
    assert not fit.degraded_joints
    assert_allclose(fit.params["coulomb_neg"], FC, atol=1e-12)
    assert_allclose(fit.params["coulomb_pos"], FC, atol=1e-12)
    with pytest.raises(ValueError, match="Cannot combine explicit bias_torque"):
        build_friction_windows(runs, Arm(), bias_torque=injected, estimate_bias=True)


@pytest.mark.parametrize("v", [np.linspace(0.1, 0.5, 160), np.repeat([-0.2, 0.2], 100)])
def test_training_bias_requires_bidirectional_full_rank_windows(v):
    run = _trace(v)
    data = build_friction_windows([run], Arm(), estimate_bias=True, smooth_velocity=False)
    assert_allclose(data.bias_torque, 0)


def test_rest_hysteresis_and_breakaway_direction():
    run = _releases()
    run.arrays["dq"][12] = 0.01  # isolated spike is rejected by the median
    rest = detect_rest_and_breakaway([run], Arm(), bias_torque=BIAS, armature=ROTOR)
    assert rest.is_breakaway.sum() == 14
    assert (~rest.is_breakaway).sum() == 42
    assert_allclose(rest.y_signed[rest.is_breakaway], np.tile([0.3, -0.24], 7))
    assert_allclose(rest.features[rest.is_breakaway, 1], np.tile([0, 1], 7))
    run.arrays["tau_cmd"][120:159] += 0.48
    rest = detect_rest_and_breakaway([run], Arm(), bias_torque=BIAS)
    assert rest.is_breakaway.sum() == 7


def test_missing_neural_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    data = build_friction_windows([_releases()], Arm(), smooth_velocity=False)
    with pytest.raises(ImportError, match="neural"):
        fit_friction_model("M5", data)


def test_m5_numpy_export_is_independent_and_strict(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    data = build_friction_windows([_releases()], Arm(), smooth_velocity=False)
    params = m5_params()
    model = replace(fit_friction_model("M0", data), model_name="M5", params=params)
    exported = model.to_plant_friction_params()
    assert not np.shares_memory(exported["cg_scale"], params["cg_scale"])
    for branch in ("dynamic", "static"):
        for key, value in params[branch].items():
            copy = exported[branch][key]
            assert_allclose(copy, value)
            assert not np.shares_memory(copy, value)
    for invalid in ({}, {**params, "static": params["dynamic"]}, {**params, "unknown": 1}):
        with pytest.raises(ValueError, match="M5"):
            replace(model, params=invalid).to_plant_friction_params()
    params["dynamic"]["b2"][0, 0] = np.inf
    with pytest.raises(ValueError, match="M5"):
        model.to_plant_friction_params()


def test_m5_export_matches_torch():
    torch = pytest.importorskip("torch")
    data = build_friction_windows([_releases()], Arm(), smooth_velocity=False, bias_torque=BIAS)
    model = fit_friction_model("M5", data, epochs=2, seed=42)
    exported = model.to_plant_friction_params()
    assert exported["feature_version"] == 1 and exported["v_transition"] == 0.005
    assert_allclose(exported["cg_scale"], [5, 30, 10, 16, 3, 3, 1])
    rng = np.random.default_rng(17)
    for name, inputs in (("dynamic", 4), ("static", 3)):
        assert all(a.dtype == np.float64 for a in exported[name].values())
        x = rng.normal(size=(32, 7, inputs)).astype(np.float32)
        with torch.no_grad():
            expected = np.stack(
                [
                    net(torch.from_numpy(x[:, j])).numpy()
                    for j, net in enumerate(model.params[name])
                ],
                axis=1,
            )
        actual = _m5_forward(exported[name], x)
        assert np.max(np.abs(actual - expected)) < 1e-6


@pytest.mark.integration
def test_m5_calibration_selection_and_export(tmp_path):
    pytest.importorskip("torch")
    friction = dict(coulomb_neg=0.5, coulomb_pos=0.5)
    armature = default_panda_armature()
    plant = ActuatorPlant(
        PlantConfig(friction_model="M3", friction_params=friction, armature=armature)
    )
    # Drive through both releases with steady sliding intervals on all axes.
    frames = []
    for sign in (1, -1):
        for speed in np.r_[
            np.zeros(30), np.linspace(0, 0.1, 31), np.full(90, 0.1), np.linspace(0.1, 0, 31)
        ]:
            q, v = plant.q_raw, plant.dq
            accel = (sign * speed - v) / plant.config.dt
            mass = plant.true_rb.mass_matrix(q) + np.diag(armature)
            u = mass @ accel + plant.true_rb.coriolis(q, v)
            frames.append(plant.step(u + sign * 0.5))
    save_run(tmp_path / "03_fourier_train_slow", frames_to_run_data(frames, {}))
    for seed, name in enumerate(("05_fourier_val_select", "06_fourier_test_final")):
        run = generate_fourier_run(
            load_profile("configs/bare.yaml"),
            duration_s=0.4,
            amplitude=0.01,
            seed=seed,
            friction_model="M3",
            friction_params=friction,
            delay_steps=0,
        )
        save_run(tmp_path / name, run)
    out = tmp_path / "calibration"
    report = run_offline_calibration(
        tmp_path,
        out,
        models=("M0", "M5"),
        no_neural=False,
        delay_override=0,
        armature=armature,
        generate_plots=False,
    )
    for split in ("val_select", "test_final"):
        assert report[split].keys() == {"M0", "M5"}
        assert report[split]["M5"]["l2"]["full_failure_reason"] is None
    assert report["selected_model"] == "M5"
    assert (out / "friction_models/M5.pt").is_file()
    fit = FrictionFitResult.load(out / "friction_models/M5.json")
    saved = json.loads((out / "calibrated_params.json").read_text())
    assert saved["friction_model"] == "M5"
    assert saved["friction_params"] == _json_safe(fit.to_plant_friction_params())
    (out / "friction_models/M5.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="M5 weight digest mismatch"):
        FrictionFitResult.load(out / "friction_models/M5.json")
    ActuatorPlant(plant_config_from_params(saved)).step(np.zeros(7))


@pytest.mark.integration
def test_optional_neural_roundtrip_and_cleanup(tmp_path):
    torch = pytest.importorskip("torch")
    data = build_friction_windows([_releases()], Arm(), smooth_velocity=False, bias_torque=BIAS)
    model = fit_friction_model("M5", data, epochs=3, seed=42)
    model.save(tmp_path)
    assert (tmp_path / "friction.pt").exists()
    loaded = FrictionFitResult.load(tmp_path)
    assert np.isfinite(loaded.train_rmse_per_joint).all()
    for key, inputs in (("dynamic", 4), ("static", 3)):
        x = torch.zeros(2, inputs)
        for j in range(7):
            pred = loaded.params[key][j](x)
            assert torch.isfinite(pred).all() and (pred >= 0).all()
            torch.testing.assert_close(pred, model.params[key][j](x))
    approx = fit_franky_symmetric_approximation(loaded)
    assert np.isfinite(approx["rmse_per_joint"]).all()
    fit_friction_model("M0", data).save(tmp_path)
    assert not (tmp_path / "friction.pt").exists()
    incomplete = build_friction_windows([_excited()], Arm(), smooth_velocity=False)
    with pytest.raises(ValueError, match="breakaway"):
        fit_friction_model("M5", incomplete)
