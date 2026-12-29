"""Hardware-free regression tests for torque session gates and offline scores."""

from dataclasses import replace
from unittest.mock import Mock

import franky
import numpy as np
import pytest
from numpy.testing import assert_allclose

from franka_twin.robot import FrankaClient, TorqueTrackingSession
from franka_twin.sim import (
    ActuatorPlant,
    JointImpedanceConfig,
    JointImpedanceController,
    PlantConfig,
    RigidBodyModel,
    default_m3_friction_params,
    default_panda_armature,
    frames_to_run_data,
    rot_z,
)
from franka_twin.sim.eval import (
    evaluate_l1_torque,
    evaluate_l2_open_loop,
    evaluate_l3_closed_loop,
    evaluate_model_suite,
    geodesic_rotation_error_deg,
    grouped_joint_summary,
)
from test_m1_core_and_robot import PAYLOAD, READY, OfflineRobot, tick

ZERO = np.zeros(7)


@pytest.fixture
def robot(monkeypatch):
    monkeypatch.setattr(franky, "Robot", Mock(side_effect=AssertionError("Unexpected connection")))
    return OfflineRobot()


def test_preflight_rejects_interior_collision_before_move(robot):
    start = np.array([-2.679, 0.941, -2.797, -3.027, -0.629, 3.083, 2.455])
    goal = start.copy()
    goal[2] = -start[2]
    rb = RigidBodyModel()
    assert rb.check_trajectory_safety(np.stack([start, goal])) == (True, [])
    interior = start.copy()
    interior[2] = -0.545
    assert any(
        a == "link0" and b == "link6" and d < -0.01
        for a, b, d in rb.check_self_collision(interior)[1]
    )
    robot.state.q = start
    robot.move = Mock()
    with pytest.raises(RuntimeError, match="collision at sample"):
        FrankaClient(robot=robot).move_joints_torque(goal)
    robot.move.assert_not_called()


@pytest.mark.parametrize(
    "model, q",
    [
        ("panda", [-0.792, -0.350, -2.072, -2.389, 1.375, 0.438, -0.579]),
        ("fr3", [1.245, 0.148, 1.797, -1.139, -2.33, 0.745, -2.356]),
    ],
)
def test_tool_box_at_flange(model, q, robot):
    box = (0.2, 0.2, 0.3)
    bare = RigidBodyModel(model)
    tool = RigidBodyModel(model, tool_collision_box_m=box)
    assert not bare.has_payload and not tool.has_payload
    assert RigidBodyModel(model, payload=PAYLOAD).has_payload
    assert_allclose(tool.mass_matrix(READY), bare.mass_matrix(READY), atol=1e-12)
    assert_allclose(tool.model.geom("tool_box").size, np.array(box) / 2)
    assert_allclose(tool.model.geom("tool_box").pos, [0, 0, 0.15])
    assert tool.check_trajectory_safety([READY]) == (True, [])
    assert bare.check_trajectory_safety([q]) == (True, [])
    assert not tool.check_trajectory_safety([q])[0]
    robot.state.q = q
    with pytest.raises(RuntimeError, match="tool_collision"):
        FrankaClient(model=model, robot=robot).move_joints_torque(
            q, duration_s=0.01, tool_collision_box_m=box
        )
    assert not robot.moves


def test_trajectory_limits_and_invalid_box():
    rb = RigidBodyModel()
    for box in [(1, 1), (1, 1, 0), (1, -1, 1), (1, 1, np.inf)]:
        with pytest.raises(ValueError, match="tool_collision_box_m"):
            RigidBodyModel(tool_collision_box_m=box)
    q = np.stack([READY, READY])
    assert not rb.check_trajectory_safety(q, q, max_vel=0.01)[0]
    assert not rb.check_trajectory_safety(q, ddq_traj=q, max_acc=np.ones(7))[0]
    assert not rb.check_trajectory_safety(q, max_acc=1)[0]
    assert not rb.check_trajectory_safety(q, stride=0)[0]
    q[-1, 2] = rb.model.jnt_range[2, 1] - 0.01
    ok, issues = rb.check_trajectory_safety(q, stride=10)
    assert not ok and "J3" in issues[0]


@pytest.mark.parametrize("fault", ["Idle", "is_in_control", "velocity", "bare-only", "m_total"])
def test_session_rejects_unsafe_start(robot, fault):
    if fault == "Idle":
        robot.state.robot_mode = franky.RobotMode.Move
    elif fault == "is_in_control":
        robot.is_in_control = True
    elif fault == "velocity":
        robot.state.dq[2] = -0.021
    elif fault == "bare-only":
        robot.state.m_ee = robot.state.m_total = 0.5
    else:
        robot.state.m_load = 0.5
    mode = "runtime" if fault == "m_total" else "bare-only"
    with pytest.raises(RuntimeError, match=fault):
        with TorqueTrackingSession(FrankaClient(robot=robot), desk_load_mode=mode):
            pytest.fail("Unsafe start")
    assert not robot.moves


@pytest.mark.parametrize("fault", ["velocity", "Idle", "errors", "timeout", None])
def test_bounded_stop_and_post_checks(robot, monkeypatch, fault):
    robot.state.m_load = robot.state.m_total = 0.1
    robot.state.robot_mode = "1"
    session = TorqueTrackingSession(
        FrankaClient(robot=robot), finish_timeout_s=1, desk_load_mode="explicit-nonzero"
    )
    clock = iter([10.0, 10.25, 10.75])
    monkeypatch.setattr("franka_twin.robot.client.time", Mock(monotonic=lambda: next(clock)))
    robot.move = Mock(side_effect=lambda *args, **kwargs: setattr(robot, "is_in_control", True))

    def join(timeout):
        assert timeout == 0.75
        if fault == "timeout":
            return False
        robot.is_in_control = False
        robot.state.robot_mode = "Move" if fault == "Idle" else "Idle"
        robot.has_errors = fault == "errors"
        robot.state.dq[6] = -0.031 if fault == "velocity" else 0
        tick(session.recorder.on_step, 0, True)
        return True

    robot.join_motion = join
    wait = Mock(wraps=session.recorder.wait_for_finish)
    monkeypatch.setattr(session.recorder, "wait_for_finish", wait)
    session.__enter__()
    if fault:
        with pytest.raises(RuntimeError, match=fault):
            session.stop()
        assert session._active is True
    else:
        session.stop()
        assert session._active is False
        if fault != "timeout":
            wait.assert_called_once_with(0.25)
        session.stop()
    if fault and fault != "timeout":
        wait.assert_called_once_with(0.25)
    assert robot.move.call_count == 2


@pytest.mark.parametrize("model", ["M0", "M1", "M2", "M3", "M4"])
def test_limit_contact_and_invalid_friction(model):
    plant = ActuatorPlant(PlantConfig(friction_model=model))
    q, v = READY.copy(), ZERO.copy()
    q[0], v[0] = plant.model.jnt_range[0, 1] - 0.0001, 2.0
    plant.reset(q, v)
    plant.step(ZERO)
    assert plant.limit_violated and "limit" in plant.failure_reason
    assert not plant.last_friction_valid
    plant.reset([0.66, 1.72, 0.255, -2.4, -2.64, 3.69, -2.52])
    plant.step(ZERO)
    assert plant.contact_detected and not plant.last_friction_valid
    plant.reset()
    plant.data.qvel[1] = np.nan
    plant.step(ZERO)
    assert "Non-finite" in plant.failure_reason and not plant.last_friction_valid
    plant.reset()
    plant.step(ZERO)
    assert plant.failure_reason is None and plant.last_friction_valid
    if model == "M3":
        strict = ActuatorPlant(replace(plant.config, halt_on_violation=True))
        strict.reset(q, v)
        with pytest.raises(RuntimeError, match="limit"):
            strict.step(ZERO)
        assert strict.limit_violated and not strict.last_friction_valid


def test_history_and_low_pass_response():
    config = PlantConfig(delay_steps=2, friction_model="M0")
    plain = ActuatorPlant(config)
    filtered = ActuatorPlant(replace(config, command_lpf_cutoff_hz=100.0))
    history = np.stack([np.ones(7), -np.ones(7)])
    with pytest.raises(ValueError, match="command_history"):
        plain.reset(command_history=history[:1])
    for p in (plain, filtered):
        p.reset(command_history=history)
        assert_allclose(p.tau_J_d, history[-1])
        p.step(ZERO)
    alpha = 0.2 * np.pi / (1 + 0.2 * np.pi)
    assert_allclose(filtered.dq, alpha * plain.dq, atol=1e-13)
    assert np.linalg.norm(filtered.dq) < 0.4 * np.linalg.norm(plain.dq)
    filtered.reset()
    for u in history:
        filtered.step(u)
    assert_allclose(filtered.dq, ZERO, atol=1e-13)
    filtered.step(ZERO)
    assert_allclose(filtered.dq, alpha * plain.dq, atol=1e-13)
    for fc in [0, -1, np.inf, np.nan]:
        with pytest.raises(ValueError, match="cutoff"):
            ActuatorPlant(replace(config, command_lpf_cutoff_hz=fc))


@pytest.mark.parametrize("model", ["M0", "M1", "M2", "M3", "M4"])
def test_one_step_friction_prediction_does_not_advance_plant(model):
    params = {"coulomb": 0.1, "viscous": 0.25}
    if model == "M0":
        params = None
    if model == "M2":
        params.update(d2=0.2, d3=0.1)
    if model == "M3":
        params = default_m3_friction_params()
    p = ActuatorPlant(
        PlantConfig(
            friction_model=model,
            friction_params=params,
            armature=default_panda_armature(),
            bias_torque_nm=0.01,
            payload=PAYLOAD,
            delay_steps=1,
        )
    )
    u = np.linspace(-0.7, 0.5, 7)
    p.reset(READY, u, command_history=[u])
    prediction = p.predict_step_friction(READY, u, u, p.reg_rb.gravity(READY))
    assert p.data.time == 0
    assert_allclose(p.q_raw, READY)
    assert_allclose(p.dq, u)
    assert_allclose(p.last_friction, ZERO)
    p.step(-u)
    assert_allclose(p.last_friction, prediction, atol=1e-11)


def test_rotation_and_group_pooling():
    assert geodesic_rotation_error_deg(rot_z(170), rot_z(-170)) == pytest.approx(20)
    assert geodesic_rotation_error_deg(rot_z(0), rot_z(180)) == pytest.approx(180)
    values = np.arange(1, 8)
    summary = grouped_joint_summary(values)
    assert summary["per_joint"] == values.tolist()
    assert summary["all_7"] == pytest.approx(np.sqrt(20))
    assert summary["j1_j4"] == pytest.approx(np.sqrt(7.5))
    assert summary["j5_j7"] == pytest.approx(np.sqrt(110 / 3))
    assert grouped_joint_summary(values, rms=False)["all_7"] == 4


@pytest.fixture(scope="module")
def synthetic():
    cfg = PlantConfig(
        friction_model="M3",
        friction_params=default_m3_friction_params(),
        delay_steps=3,
        command_lpf_cutoff_hz=100,
        armature=default_panda_armature(),
        bias_torque_nm=0.01,
        joint_offset_rad=np.linspace(0, 0.001, 7),
    )
    plant = ActuatorPlant(cfg)
    settings = JointImpedanceConfig(80, 6, max_delta_tau=0.2, compensate_coriolis=True)
    ctrl = JointImpedanceController(settings, plant.reg_rb)
    origin = plant.q_raw
    omega = np.linspace(2, 7, 7)
    frames = []
    for k in range(2103):
        phase = omega * (0.001 * k)
        ref = origin + 0.06 * np.sin(phase)
        vel = 0.06 * omega * np.cos(phase)
        ff = 0.2 * np.sin(phase * 2)
        cmd = ctrl.compute_torque(plant.q_raw, plant.dq, ref, vel, ff, tau_J_d=plant.tau_J_d)
        frames.append(plant.step(cmd, q_ref=ref, dq_ref=vel, tau_ff=ff))
    return frames_to_run_data(frames, {"reference_active": True}), cfg, settings


@pytest.mark.integration
def test_truth_and_wrong_model_all_levels(synthetic):
    run, cfg, settings = synthetic
    wrong = replace(cfg, friction_model="M0", friction_params=None)
    scores = evaluate_model_suite(
        run,
        {"truth": cfg, "wrong": wrong},
        controller_config=settings,
        tcp_offset_flange_m=(0.1, 0, 0.2),
    )
    good, bad = scores["truth"], scores["wrong"]
    assert good["l1"].valid_windows == bad["l1"].valid_windows == 206
    assert max(good["l1"].rmse_nm["per_joint"]) < 1e-11
    assert bad["l1"].rmse_nm["all_7"] > 0.1
    l2 = good["l2"]
    assert l2.contiguous_block_count == l2.eligible_block_count == 1
    for ms in (100, 500, 1000):
        result = l2.horizons[ms]
        assert result["completed"] == result["total"] == 2
        assert max(result["endpoint_mae_deg"]["per_joint"]) < 1e-10
        assert not result["failure_reasons"]
    assert l2.window_mae_deg["all_7"] < 1e-10
    assert l2.full_valid_duration_s == pytest.approx(2.099)
    assert l2.full_failure_reason is None
    assert bad["l2"].window_mae_deg["all_7"] > 1
    l3 = good["l3"]
    assert l3.scorable and l3.completion_rate == 1
    assert l3.segment == l2.segment
    for score in [l3.q_rmse_deg, l3.dq_rmse_rad_s, l3.tau_cmd_rmse_nm]:
        assert max(score["per_joint"]) < 1e-10
    assert max(l3.flange_rmse_mm, l3.tcp_rmse_mm, l3.rotation_rms_deg, l3.rotation_peak_deg) < 1e-10
    assert bad["l3"].q_rmse_deg["all_7"] > 0.05
    assert bad["l3"].tcp_rmse_mm > 0.1


@pytest.mark.parametrize("lengths, eligible", [((1300, 1400, 1200), 3), ((1003, 1400, 900), 1)])
def test_l2_independent_blocks(synthetic, lengths, eligible):
    run, cfg, _ = synthetic
    # Each prefix starts with a fresh delay queue and low-pass filter.
    arrays = {
        key: np.concatenate([values[:n] for n in lengths]) for key, values in run.arrays.items()
    }
    cuts = np.cumsum(lengths[:-1])
    arrays["dt"][cuts] = 0.003
    ticks = np.cumsum(np.rint(arrays["dt"] * 1000).astype(int)) - 1
    arrays.update(t_robot_ms=ticks, t_abs=ticks / 1000, t_rel=ticks / 1000)
    # The last command before each gap has no recorded successor. Even a huge
    # impulse there must never enter the next block's filter state.
    arrays["tau_cmd"][cuts - 1] = 1e9
    split = replace(run, arrays=arrays)
    result = evaluate_l2_open_loop(split, cfg)
    assert result.contiguous_block_count == 3
    assert result.eligible_block_count == eligible
    assert result.segment.start == cuts[0] + cfg.delay_steps
    assert result.segment.end == cuts[1]
    assert result.full_valid_duration_s == pytest.approx(1.396)
    assert result.full_failure_reason is None
    for score in result.horizons.values():
        assert score["completed"] == score["total"] == eligible
        assert max(score["endpoint_mae_deg"]["per_joint"]) < 1e-10
    assert max(result.window_mae_deg["per_joint"]) < 1e-10

    if eligible == 3:
        # Recorded contact outside the longest block invalidates only later horizons.
        arrays["q"][cuts[1] + 200] = [0.66, 1.72, 0.255, -2.4, -2.64, 3.69, -2.52]
        failed = evaluate_l2_open_loop(split, cfg)
        assert failed.full_failure_reason is None
        assert failed.horizons[100]["completed"] == 3
        assert failed.horizons[100]["endpoint_mae_deg"] is not None
        late = failed.horizons[1000]
        assert late["completed"] == 2 and late["total"] == 3
        assert "contact" in late["failure_reasons"][0]
        assert late["endpoint_mae_deg"] is None and failed.window_mae_deg is None


def test_no_cross_gap_windows_or_history(synthetic):
    run, cfg, settings = synthetic
    arrays = {key: value[:130].copy() for key, value in run.arrays.items()}
    arrays["t_robot_ms"][60:] += 1
    split = replace(run, arrays=arrays)
    result = evaluate_l1_torque(split, cfg)
    assert result.valid_windows == 2 + 3
    assert result.total_windows == 9
    assert result.excluded_fraction == pytest.approx(4 / 9)
    # A second boundary in the annotations also restricts command history.
    split.segments = [
        dict(start=0, end=60, usable=False),
        dict(start=70, end=130, contiguous_start=69),
    ]
    l2 = evaluate_l2_open_loop(split, cfg)
    assert l2.segment.start == 72 and l2.segment.end == 130
    assert l2.segment.coverage == pytest.approx(58 / 130)
    assert l2.horizons[100]["total"] == 0
    assert l2.horizons[100]["endpoint_mae_deg"] is None
    assert evaluate_l3_closed_loop(split, cfg, settings).segment == l2.segment


def test_l1_window_mean_before_rms_and_discrete_impulse():
    cfg = PlantConfig(friction_model="M0", armature=default_panda_armature())
    p = ActuatorPlant(cfg)
    run = frames_to_run_data([p.step(ZERO) for _ in range(81)], {})
    run.arrays["tau_cmd"][:20, 0] = 2
    run.arrays["tau_cmd"][20:40, 0] = -2
    run.arrays["dq"][-1, 2] = 0.02
    mass = p.true_rb.mass_matrix(READY) + np.diag(cfg.armature)
    expected = abs(mass[:, 2] * 0.02 / 0.04) / np.sqrt(2)
    l1 = evaluate_l1_torque(run, cfg, stride_steps=40)
    assert l1.valid_windows == 2
    assert_allclose(l1.rmse_nm["per_joint"], expected, atol=1e-12)


@pytest.mark.integration
def test_failed_replay_preserves_denominator_and_earlier_horizon(synthetic):
    run, cfg, _ = synthetic
    commands = run.arrays["tau_cmd"].copy()
    commands[220:900, 6] = 12
    faulty = replace(run, arrays=run.arrays | {"tau_cmd": commands})
    result = evaluate_l2_open_loop(faulty, replace(cfg, halt_on_violation=True))
    assert result.horizons[100]["completed"] == 2
    assert result.horizons[100]["endpoint_mae_deg"]["all_7"] < 1e-10
    for ms in (500, 1000):
        score = result.horizons[ms]
        assert score["completed"] == 1 and score["total"] == 2
        assert score["endpoint_mae_deg"] is None
        assert len(score["failure_reasons"]) == 1
        assert "limit" in score["failure_reasons"][0]
    assert result.window_mae_deg is None
    assert 0.2 < result.full_valid_duration_s < 0.5
    assert "limit" in result.full_failure_reason


def test_missing_reference_and_explicit_override(synthetic):
    run, cfg, ctrl = synthetic
    short = replace(run, meta={}, arrays={k: v[:80] for k, v in run.arrays.items()})
    missing = evaluate_l3_closed_loop(short, cfg, ctrl)
    assert not missing.scorable and "reference_active" in missing.reason
    assert not evaluate_l3_closed_loop(run, cfg, None).scorable
    verified = evaluate_l3_closed_loop(short, cfg, ctrl, allow_unverified_reference=True)
    assert verified.scorable and verified.tcp_rmse_mm is None
    del short.arrays["q_ref"]
    missing = evaluate_l3_closed_loop(short, cfg, ctrl, allow_unverified_reference=True)
    assert not missing.scorable and "q_ref" in missing.reason


def test_contiguous_phases_and_recorded_contact(synthetic):
    run, cfg, ctrl = synthetic
    phases = [
        dict(start=0, end=500, contiguous_start=0),
        dict(start=500, end=1050, contiguous_start=0),
    ]
    arrays = {key: value[:1050].copy() for key, value in run.arrays.items()}
    arrays["q"][150] = [0.66, 1.72, 0.255, -2.4, -2.64, 3.69, -2.52]
    faulty = replace(run, arrays=arrays, segments=phases)
    l2 = evaluate_l2_open_loop(faulty, cfg)
    assert l2.segment.start == 3 and l2.segment.end == 1050
    assert l2.horizons[100]["completed"] == 1
    assert l2.horizons[500]["completed"] == 0
    assert l2.horizons[500]["endpoint_mae_deg"] is None
    assert "contact" in l2.full_failure_reason
    assert l2.full_valid_duration_s == pytest.approx(0.146)
    l3 = evaluate_l3_closed_loop(faulty, cfg, ctrl)
    assert not l3.scorable and "contact" in l3.reason
    assert 0 < l3.completion_rate < 1


def test_preflight_start_position_recheck(robot, monkeypatch):
    client = FrankaClient(robot=robot)
    snap = client.read_snapshot()
    monkeypatch.setattr(
        client, "read_snapshot", Mock(side_effect=[snap, replace(snap, q=READY + 0.01)])
    )
    with pytest.raises(RuntimeError, match="changed since trajectory preflight"):
        client.move_joints_torque(READY, duration_s=0.01)
    assert not robot.moves
