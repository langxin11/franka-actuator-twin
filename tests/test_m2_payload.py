"""Offline acceptance tests for paired gravity and six-component inertia fits."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from franka_twin.core import RunData, load_profile
from franka_twin.ident.payload import (
    PayloadIdentificationResult,
    build_inertia_wrist_trajectory,
    cad_dm4310_d435i_inertia_prior,
    compute_inertia_regressor_metrics,
    extract_dwell_observations,
    identify_dynamic_inertia,
    identify_static_payload,
    pair_bare_and_loaded_dwells,
    project_physical_inertia,
    sphere_inertia_prior,
)
from franka_twin.robot.excite import build_fourier_trajectory
from franka_twin.sim import (
    ActuatorPlant,
    PlantConfig,
    RigidBodyModel,
    cad_scaled_dm4310_payload,
    frames_to_run_data,
    rot_z,
)

PROFILE = load_profile(Path(__file__).resolve().parents[1] / "configs/dm4310_d435i.yaml")
READY = PROFILE.ready_rad
TARGETS = READY + np.deg2rad(PROFILE.raw["dwell_poses_deg"])
TOOL = cad_scaled_dm4310_payload()
MASS = TOOL.mass_kg
COM = np.array(TOOL.com_m)
TRUE_I = np.array(TOOL.inertia_col_major).reshape(3, 3, order="F")
PRIOR = PayloadIdentificationResult(
    MASS, COM, sphere_inertia_prior(MASS), "prior_sphere_approximate", True, 0.0
)


def test_strict_physical_projection_and_export():
    bad = np.array([[1, 0.3, -0.5], [0.1, 1, 0], [-0.5, 0, 4]])
    inertia = project_physical_inertia(bad)
    assert_array_equal(inertia, inertia.T)
    a, b, c = np.linalg.eigvalsh(inertia)
    assert 0 < a and a + b > c
    second = 0.5 * np.trace(inertia) * np.eye(3) - inertia
    assert np.linalg.eigvalsh(second)[0] > 1e-9 + 1e-12
    assert_allclose(project_physical_inertia(TRUE_I), TRUE_I, atol=1e-16)
    assert_allclose(PRIOR.inertia_flange_3x3, 0.4 * MASS * 0.045**2 * np.eye(3))
    assert PRIOR.dynamic_inertia_accepted is None
    spec = replace(PRIOR, inertia_flange_3x3=inertia).to_payload_spec()
    assert_array_equal(spec.inertia_col_major, inertia.ravel(order="F"))
    with pytest.raises(ValueError):
        project_physical_inertia(np.full((3, 3), np.inf))


def test_cad_reference_mass_and_attachment_rotation():
    flange = cad_dm4310_d435i_inertia_prior(0.757501)
    expected = np.array([[1665, -127, 193], [-127, 1737, -150], [193, -150, 1282]]) * 1e-6
    assert_allclose(flange, expected, rtol=1e-15, atol=0)
    assert_allclose(cad_dm4310_d435i_inertia_prior(2 * MASS), 2 * expected)
    attachment = cad_dm4310_d435i_inertia_prior(MASS, frame="attachment")
    assert_allclose(rot_z(135) @ attachment @ rot_z(135).T, expected, atol=1e-18)
    assert not np.allclose(rot_z(45) @ attachment @ rot_z(45).T, expected)
    with pytest.raises(ValueError):
        cad_dm4310_d435i_inertia_prior(MASS, frame="gripper")


@pytest.fixture(scope="module")
def bare():
    return RigidBodyModel()


@pytest.fixture(scope="module")
def loaded():
    return RigidBodyModel(payload=TOOL)


def _run(name, q, v, tau):
    n = len(q)
    return RunData(
        meta={"run_id": name, "schema_version": 2},
        arrays=dict(
            t_abs=np.arange(n) * 0.001,
            dt=np.full(n, 0.001),
            q=q,
            dq=v,
            tau_J=tau,
            tau_cmd=np.zeros_like(q),
        ),
    )


def _dwells(rb, name, *, noise=0.0, drift=0.0, offset=0.0):
    rng = np.random.default_rng({"bare": 1, "loaded": 2, "post": 3}[name])
    segments, qs, torques = [], [], []
    for i, target in enumerate(TARGETS):
        for direction in (1, -1):
            q = target + rng.normal(0, 0.002, 7)
            tau = rb.gravity(q) + np.linspace(-0.2, 0.2, 7) + offset + drift * i
            if name == "loaded":
                tau += direction * 0.04
            k = len(segments) * 160
            segments.append(
                dict(
                    start=k,
                    end=k + 160,
                    pair_id=i,
                    role="dwell",
                    target_q=target.tolist(),
                    approach_dir=direction,
                )
            )
            qs.append(q)
            torques.append(tau)
    q = np.repeat(qs, 160, axis=0)
    tau = np.repeat(torques, 160, axis=0) + rng.normal(0, noise, q.shape)
    tau[::160] += 100  # Transient outside the tail.
    run = _run(name, q, np.zeros_like(q), tau)
    run.segments = segments
    run.arrays.update({key: np.zeros(len(q)) for key in ("m_ee", "m_load", "m_total")})
    return run


def test_static_eight_train_three_heldout_and_noisy_fit(bare, loaded):
    empty, full = _dwells(bare, "bare"), _dwells(loaded, "loaded")
    full.segments.reverse()
    result = identify_static_payload(empty, full, bare)
    assert result.paired_bare and result.inertia_source == "prior_cad_approximate"
    assert abs(result.mass_kg - MASS) < 1e-9
    assert_allclose(result.com_flange_m, COM, atol=1e-9)
    assert_allclose(result.to_payload_spec().inertia_col_major, TOOL.inertia_col_major)
    assert result.condition_number == pytest.approx(2.04, abs=0.03)
    assert result.loo_mass_std_kg < 1e-9
    assert result.loo_com_std_m.max() < 1e-9
    # The two actual postures also have slightly different payload gravity.
    gravity = np.stack([loaded.gravity(q) - bare.gravity(q) for q in full.arrays["q"][::160]])
    half = 0.04 + (gravity[::2] - gravity[1::2]) / 2
    assert result.bidir_half_diff_rms_nm == pytest.approx(np.sqrt(np.mean(half**2)))
    assert result.heldout_gravity_rms_nm < 1e-9
    assert result.per_joint_heldout_rms_nm.max() < 1e-9
    assert result.heldout_zero_rms_nm > result.heldout_origin_com_rms_nm > 0.01

    noisy = identify_static_payload(
        _dwells(bare, "bare", noise=0.05),
        _dwells(loaded, "loaded", noise=0.05),
        bare,
        train_pair_ids=range(8),
    )
    assert abs(noisy.mass_kg - MASS) < 0.004
    assert_allclose(noisy.com_flange_m, COM, atol=0.001)
    assert noisy.heldout_gravity_rms_nm < 0.01


def test_pre_post_equal_weight_fixed_mass_and_raw_holdout_bias(bare, loaded):
    a = _dwells(bare, "bare", drift=-0.02)
    b = _dwells(bare, "post", drift=0.02)
    full = _dwells(loaded, "loaded", offset=0.025)
    result = identify_static_payload(
        a,
        full,
        bare,
        fixed_mass_kg=MASS,
        heldout_pair_ids=[8, 9, 10],
        bare_run_post=b,
        inertia_prior="sphere",
    )
    assert result.warnings and "pre/post" in result.warnings[0]
    assert result.inertia_source == "prior_sphere_approximate"
    assert result.loo_mass_std_kg < 1e-12
    assert_allclose(result.com_flange_m, COM, atol=1e-10)
    assert_allclose(result.per_joint_heldout_rms_nm, 0.025, atol=1e-10)
    assert result.heldout_gravity_rms_nm == pytest.approx(0.025)


def test_strict_pairing(bare, loaded):
    a = extract_dwell_observations(_dwells(bare, "bare"))
    b = extract_dwell_observations(_dwells(loaded, "loaded"))
    assert len(pair_bare_and_loaded_dwells(a, b)) == 11
    for invalid, match in [
        (b[2:], "pair_id"),
        (b[1:], "direction"),
        (b + [b[0]], "Duplicate"),
        (a, "Self"),
        ([replace(o, run_id="bare") for o in b], "Self"),
        ([replace(b[0], target_q=b[0].target_q + 1.1e-6), *b[1:]], "target_q"),
    ]:
        with pytest.raises(ValueError, match=match):
            pair_bare_and_loaded_dwells(a, invalid)
    with pytest.raises(ValueError, match="Self"):
        pair_bare_and_loaded_dwells(a, b, bare_obs_post=a)


def test_dwell_validation_and_load_guard(bare):
    run = _dwells(bare, "bare")
    for changes, match in [
        ({"pair_id": None}, "pair_id"),
        ({"approach_dir": 0}, "approach_dir"),
        ({"target_q": [0] * 6}, "target_q"),
        ({"end": 149}, "too short"),
    ]:
        invalid = deepcopy(run)
        invalid.segments[0].update(changes)
        with pytest.raises(ValueError, match=match):
            extract_dwell_observations(invalid)
    for key, value, match in [
        ("q", 1, "peak-to-peak"),
        ("dq", 0.01, "velocity"),
        ("tau_J", np.nan, "Non-finite"),
        ("t_abs", 5, "gaps"),
    ]:
        invalid = deepcopy(run)
        invalid.arrays[key][90:150] = value
        with pytest.raises(ValueError, match=match):
            extract_dwell_observations(invalid)
    run.meta["schema_version"] = 1
    with pytest.raises(ValueError, match="schema_version"):
        extract_dwell_observations(run)
    run.meta["schema_version"] = 2
    run.arrays["m_ee"][0] = 0.15
    with pytest.raises(RuntimeError, match="mismatch"):
        extract_dwell_observations(run, allow_nonzero_load=True)
    run.arrays["m_total"][0] = 0.15
    with pytest.raises(RuntimeError, match="non-zero"):
        extract_dwell_observations(run)
    run.segments[0]["usable"] = False
    assert len(extract_dwell_observations(run, allow_nonzero_load=True)) == 21


def test_no_pose_leakage_or_rank_deficiency(bare, loaded):
    a, b = _dwells(bare, "bare"), _dwells(loaded, "loaded")
    with pytest.raises(ValueError, match="disjoint"):
        identify_static_payload(a, b, bare, train_pair_ids=range(9), heldout_pair_ids=[8, 9, 10])
    for run in (a, b):
        run.arrays["q"][:] = READY
    for fixed in (None, MASS):
        with pytest.raises(ValueError, match="rank"):
            identify_static_payload(a, b, bare, fixed_mass_kg=fixed)


def _inverse_run(rb, seed, builder=build_inertia_wrist_trajectory):
    _, q, v, _ = builder(READY, duration_s=4, seed=seed)
    # Left endpoint inverse dynamics for the prescribed discrete impulse model.
    acc = np.diff(v, axis=0, append=v[-1:]) / 0.001
    tau = np.stack([rb.inverse_dynamics(x, y, z) for x, y, z in zip(q, v, acc)])
    return _run(f"{builder.__name__}-{seed}", q, v, tau)


@pytest.fixture(scope="module")
def dynamics(loaded):
    return _inverse_run(loaded, 1), _inverse_run(loaded, 2)


def test_full_inertia_all_six_components_and_nuisance_projection(dynamics):
    train, held = dynamics
    result = identify_dynamic_inertia([train], [held], PRIOR)
    assert result.accepted and result.payload.dynamic_inertia_accepted
    assert result.inertia_source == "full_dynamic"
    assert result.rank == 6 and result.condition_number < 3
    assert result.projected_floor_count == 0
    assert_allclose(result.raw_principal_moments, np.linalg.eigvalsh(TRUE_I), atol=1e-7)
    assert result.heldout_rmse_nm < 1e-5 < result.prior_heldout_rmse_nm
    assert_allclose(result.inertia_flange_3x3, TRUE_I, atol=1e-7, rtol=0)
    assert result.payload.mass_kg == MASS
    assert_array_equal(result.payload.com_flange_m, COM)
    assert PRIOR.inertia_source == "prior_sphere_approximate"

    corrupted = deepcopy(train)
    v = train.arrays["dq"]
    bias, coulomb, viscous = np.random.default_rng(21).uniform(-0.2, 0.2, (3, 7))
    corrupted.arrays["tau_J"] += bias + np.sign(v) * coulomb + v * viscous
    exact = identify_dynamic_inertia([corrupted], [held], PRIOR, lpf_cutoff_hz=None)
    assert exact.accepted
    assert_allclose(exact.inertia_flange_3x3, TRUE_I, atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    "moments, floor_count",
    [
        ([-0.003, -0.002, -0.002], 3),
        ([1e-10, 1e-10, 1e-10], 3),
        ([-0.005, -0.001, -0.001], 2),
    ],
)
def test_collapsed_inertia_rejected_before_holdout(dynamics, monkeypatch, moments, floor_count):
    train, held = dynamics
    # Identity regressors give an exact unconstrained fit. The held-out target
    # slightly favors the projected tensor over the static prior.
    prior = np.r_[PRIOR.inertia_flange_3x3.diagonal(), np.zeros(3)]
    raw = np.r_[moments, np.zeros(3)]
    projected = np.r_[project_physical_inertia(np.diag(moments)).diagonal(), np.zeros(3)]
    target = 0.501 * projected + 0.499 * prior
    assert np.linalg.norm(target - projected) < np.linalg.norm(target - prior)
    regressions = iter(np.column_stack((np.eye(6), y - prior)) for y in (raw, target))
    monkeypatch.setattr("franka_twin.ident.payload._assemble", lambda *args: next(regressions))

    result = identify_dynamic_inertia([train], [held], PRIOR)
    assert not result.accepted and "collapsed" in result.reason
    assert result.projected_floor_count == floor_count
    assert_allclose(result.raw_principal_moments, moments, atol=1e-15)
    assert result.heldout_rmse_nm is None
    assert result.payload.dynamic_inertia_accepted is False
    assert result.inertia_source == PRIOR.inertia_source
    assert_array_equal(result.inertia_flange_3x3, PRIOR.inertia_flange_3x3)


def test_dynamic_fallback(dynamics):
    train, held = dynamics
    # Two windows are completely spanned by each joint's nuisance terms.
    short = _run("short", *(train.arrays[k][1430:1670] for k in ("q", "dq", "tau_J")))
    flat = deepcopy(train)
    flat.arrays["dq"][:] = 0.0
    flat.arrays["q"][:] = READY
    correct_prior = replace(
        PRIOR, inertia_flange_3x3=TRUE_I, inertia_source="prior_cad_approximate"
    )
    for sample, validation, prior, opts, match in [
        (train, held, correct_prior, {}, "strictly improve"),
        (flat, held, PRIOR, {}, "rank"),
        (short, held, PRIOR, {}, "rank"),
        (train, held, PRIOR, {"max_cond": 1.01}, "condition"),
        (train, train, PRIOR, {}, "Duplicate"),
        (train, held, PRIOR, {"window_steps": 5000}, "windows"),
    ]:
        result = identify_dynamic_inertia([sample], [validation], prior, **opts)
        assert not result.accepted and match in result.reason
        assert result.payload.dynamic_inertia_accepted is False
        assert result.payload.dynamic_inertia_reason == result.reason
        assert result.inertia_source == prior.inertia_source
        assert_array_equal(result.inertia_flange_3x3, prior.inertia_flange_3x3)


def test_no_filter_or_window_crosses_gaps_or_bad_segments(dynamics):
    train, held = dynamics
    damaged = deepcopy(train)
    damaged.arrays["t_abs"][1850:] += 0.01
    damaged.segments = [
        dict(start=0, end=4001, usable=True),
        dict(start=2100, end=2400, usable=False),
    ]
    damaged.arrays["dq"][2100:2400] = 1e6
    damaged.arrays["tau_J"][2100:2400] = 1e6
    pieces = [
        _run(str(i), *(train.arrays[k][s] for k in ("q", "dq", "tau_J")))
        for i, s in enumerate((slice(0, 1850), slice(1850, 2100), slice(2400, None)))
    ]
    separated = identify_dynamic_inertia(pieces, [held], PRIOR)
    split = identify_dynamic_inertia([damaged], [held], PRIOR)
    assert separated.rank == split.rank == 6
    assert separated.sigma_min == pytest.approx(split.sigma_min, abs=1e-13)
    assert separated.accepted and split.accepted
    assert_allclose(separated.inertia_flange_3x3, split.inertia_flange_3x3, atol=1e-15)


@pytest.mark.integration
def test_raw_plant_wrist_run():
    # Plant records acceleration from the preceding interval at each observed state.
    plant = ActuatorPlant(PlantConfig(payload=TOOL, friction_model="M0"))

    def simulate(seed):
        plant.reset()
        _, _, v, _ = build_inertia_wrist_trajectory(READY, duration_s=3, seed=seed)
        frames = []
        for next_v in v[1:]:
            q, dq = plant.q_raw, plant.dq
            cmd = plant.true_rb.inverse_dynamics(q, dq, (next_v - dq) / 0.001)
            frames.append(plant.step(cmd - plant.bare_rb.gravity(q)))
        return frames_to_run_data(frames, {"experiment_id": f"plant-{seed}"})

    train, held = simulate(3), simulate(4)
    raw = identify_dynamic_inertia([train], [held], PRIOR)
    assert raw.heldout_rmse_nm >= raw.prior_heldout_rmse_nm
    assert not raw.accepted
    assert_array_equal(raw.inertia_flange_3x3, PRIOR.inertia_flange_3x3)

    # Synthesize the specified left-endpoint measurement on the same Plant states.
    def left_endpoint(run):
        q, v = run.arrays["q"], run.arrays["dq"]
        tau = np.stack(
            [
                plant.true_rb.inverse_dynamics(x, y, dv / 0.001)
                for x, y, dv in zip(q, v, np.diff(v, axis=0))
            ]
        )
        return _run(run.meta["experiment_id"], q[:-1], v[:-1], tau)

    result = identify_dynamic_inertia([left_endpoint(train)], [left_endpoint(held)], PRIOR)
    assert result.accepted and result.heldout_rmse_nm < result.prior_heldout_rmse_nm
    assert_allclose(result.inertia_flange_3x3, TRUE_I, rtol=0, atol=1e-7)


def test_wrist_endpoints_limits_and_derivatives():
    t, q, v, a = build_inertia_wrist_trajectory(
        READY, lower_limits=READY - 0.02, upper_limits=READY + 0.01
    )
    assert len(t) == 8001
    assert_array_equal(q[[0, -1]], np.stack([READY, READY]))
    assert_array_equal(v[[0, -1]], 0)
    assert_array_equal(a[[0, -1]], 0)
    assert np.all(np.abs(q - READY) < 0.01)
    assert_allclose(np.gradient(q, 0.001, axis=0), v, atol=3e-5)
    assert_allclose(np.gradient(v, 0.001, axis=0), a, atol=5e-4)
    with pytest.raises(ValueError, match="outside"):
        build_inertia_wrist_trajectory(READY, upper_limits=READY - 0.01)


@pytest.mark.parametrize("noisy", [False, True])
def test_wrist_excitation_and_holdout_improvement(dynamics, loaded, noisy):
    wrist, held = deepcopy(dynamics)
    fourier = _inverse_run(loaded, 1, build_fourier_trajectory)
    if noisy:
        rng = np.random.default_rng(240)
        for run in (wrist, fourier, held):
            for key, sd in (("tau_J", 0.012), ("dq", 0.0001), ("q", 0.00001)):
                run.arrays[key] += rng.normal(0, sd, run.arrays[key].shape)
    reference = compute_inertia_regressor_metrics([fourier])
    sigma, cond = compute_inertia_regressor_metrics(wrist.arrays["q"], wrist.arrays["dq"])
    assert sigma > 5 * reference.sigma_min
    assert cond < 3
    result = identify_dynamic_inertia([wrist], [held], PRIOR)
    assert result.sigma_min == pytest.approx(sigma)
    assert result.accepted and result.heldout_rmse_nm < result.prior_heldout_rmse_nm
    if noisy:
        baseline = identify_dynamic_inertia([fourier], [held], PRIOR)
        assert result.heldout_rmse_nm < baseline.heldout_rmse_nm
