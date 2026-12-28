"""Offline deployment and fault injection using the installed torque bindings."""

import json
from dataclasses import replace
from unittest.mock import Mock

import franky
import numpy as np
import pytest

from franka_twin.robot import (
    CalibratedFrankaRuntime,
    CalibratedParameters,
    FrankaClient,
    TorqueRunRecorder,
    TorqueTrackingSession,
)
from franka_twin.robot.safety import ALLOWED_TORQUE_MOTIONS, get_kinematic_limits
from franka_twin.sim import RigidBodyModel
from test_m1_core_and_robot import PAYLOAD, READY, OfflineRobot, tick


@pytest.fixture(autouse=True)
def robot(monkeypatch):
    fake = OfflineRobot()
    monkeypatch.setattr(franky, "Robot", Mock(return_value=fake))
    return fake


@pytest.fixture
def client(robot):
    return FrankaClient(robot=robot)


@pytest.fixture
def params():
    return CalibratedParameters(
        2,
        PAYLOAD,
        np.arange(1, 8) * 0.001,
        "M5",
        {},
        observable_mask=np.array([False, True, True, True, True, True, False]),
        armature=np.arange(7) * 0.01,
        franky_friction_approx={
            "coulomb": np.linspace(0.1, 0.7, 7),
            "viscous": np.full(7, 0.2),
            "max_torque": np.full(7, 0.6),
            "velocity_epsilon": 0.03,
            "rmse_per_joint": np.zeros(7),
        },
        approved=True,
        source_report="calibration_report.json",
    )


def test_model_limits_and_motion_whitelist():
    assert ALLOWED_TORQUE_MOTIONS == {
        "JointImpedanceTracker",
        "JointImpedanceTrackingMotion",
        "CartesianImpedanceTracker",
        "CRISPTracker",
        "SimpleTorqueMotion",
        "TorqueStopMotion",
    }
    velocity, acceleration = get_kinematic_limits()
    np.testing.assert_array_equal(velocity, [2.175] * 4 + [2.61] * 3)
    np.testing.assert_array_equal(acceleration, [15, 7.5, 10, 12.5, 15, 20, 20])
    velocity[:] = 0
    assert get_kinematic_limits()[0][0] == 2.175
    velocity, acceleration = get_kinematic_limits("fr3")
    np.testing.assert_array_equal(velocity, [2.62] * 4 + [5.26, 4.18, 5.26])
    np.testing.assert_array_equal(acceleration, [10] * 7)
    with pytest.raises(ValueError):
        get_kinematic_limits("unknown")


@pytest.mark.parametrize(("duration", "reason"), [(0.01, "velocity"), (0.2, "acceleration")])
def test_quintic_kinematic_peaks(client, robot, monkeypatch, duration, reason):
    check = RigidBodyModel.check_trajectory_safety

    def inspect_path(model, q, dq, ddq, *, stride, max_vel, max_acc):
        assert q.shape == dq.shape == ddq.shape and len(q) >= 100 and stride == 1
        assert np.max(dq[:, 0]) == pytest.approx(0.1 * 1.875 / duration)
        assert np.max(abs(ddq[:, 0])) == pytest.approx(0.1 * 10 / np.sqrt(3) / duration**2)
        vel, acc = get_kinematic_limits()
        np.testing.assert_allclose(max_vel, 0.5 * vel)
        np.testing.assert_allclose(max_acc, 0.5 * acc)
        return check(model, q, dq, ddq, stride=stride, max_vel=max_vel, max_acc=max_acc)

    monkeypatch.setattr(RigidBodyModel, "check_trajectory_safety", inspect_path)
    with pytest.raises(RuntimeError, match=reason):
        client.move_joints_torque(READY + [0.1, 0, 0, 0, 0, 0, 0], duration_s=duration)
    assert not robot.moves


def test_live_gates_cannot_be_disabled(robot, client):
    assert client._injected_robot and not client._is_live_hardware
    live = FrankaClient(allow_collision_behavior_write=True, check_wheel_compat=False)
    assert live.robot is robot and live._is_live_hardware and not live._injected_robot
    assert franky.Robot.call_args.kwargs["realtime_config"] == franky.RealtimeConfig.Enforce
    with pytest.raises(PermissionError, match="preflight"):
        live.move_joints_torque(READY, preflight_check=False, bare_flange=True)
    with pytest.raises(ValueError, match="tool_collision_box_m"):
        live.move_joints_torque(READY)
    for key in ("velocity_scale", "accel_scale"):
        for value in (0.0, 1.01, np.inf, np.nan):
            with pytest.raises(ValueError, match=key):
                live.move_joints_torque(READY, bare_flange=True, **{key: value})
    for key in ("require_idle", "verify_post_stop"):
        with pytest.raises(PermissionError, match=key):
            TorqueTrackingSession(live, **{key: False})
    with pytest.raises(RuntimeError, match="velocity"):
        live.move_joints_torque(READY + 0.1, duration_s=0.01, bare_flange=True)
    assert not robot.moves


@pytest.mark.parametrize(
    ("registration", "ee", "load", "total", "error"),
    [
        ("none", 0.7, 0.7, 1.4, "Double load"),
        ("fci", 0.7, 0.0, 0.7, "m_ee"),
        ("desk", 0.0, 0.7, 0.7, "m_load"),
        ("fci", 0.0, 0.7, 0.6, "m_total"),
        ("none", -0.1, 0.1, 0.0, "Corrupt"),
        ("desk", np.nan, 0.0, 0.0, "Corrupt"),
    ],
)
def test_runtime_start_mass_interlocks(client, robot, registration, ee, load, total, error):
    robot.state.m_ee, robot.state.m_load, robot.state.m_total = ee, load, total
    session = TorqueTrackingSession(
        client, desk_load_mode="runtime", load_registration=registration
    )
    with pytest.raises((RuntimeError, ValueError), match=error):
        session.__enter__()
    assert session.session_state == "idle" and not robot.moves


def test_session_requires_matching_expected_payload(client, robot):
    client.set_load_safe(PAYLOAD)
    robot.state.F_x_Cload[0] += 0.002
    with pytest.raises(RuntimeError, match="COM"):
        with TorqueTrackingSession(
            client, desk_load_mode="runtime", load_registration="fci", expected_payload=PAYLOAD
        ):
            pytest.fail("Mismatched registration reached tracking")
    assert not robot.moves


@pytest.fixture
def session(client, robot):
    session = TorqueTrackingSession(client, finish_timeout_s=0.1)
    robot.move = Mock(side_effect=lambda *a, **kw: setattr(robot, "is_in_control", True))

    def join(*, timeout):
        assert 0 <= timeout <= 0.1
        assert session.session_state == "stopping" and session._active
        with pytest.raises(RuntimeError, match="Inactive"):
            session.set_target(READY)
        with pytest.raises(RuntimeError, match="in progress"):
            session.stop()
        robot.is_in_control = False
        tick(session.recorder.on_step, 0, True)
        return True

    robot.join_motion = Mock(side_effect=join)
    return session


def test_target_step_tracks_only_successful_publications(session, robot):
    session.stop()
    assert session.session_state == "idle"
    with session:
        assert session.session_state == "running"
        with pytest.raises(ValueError, match="step"):
            session.set_target(READY + 0.06)
        latest = READY + 0.04
        session.set_target(latest)
        latest[:] = 0
        session.set_target(READY + 0.08)
        with pytest.raises(ValueError, match="step"):
            session.set_target(READY + 0.02)
        np.testing.assert_array_equal(session.motion.get_reference().q, READY + 0.08)
        session.set_target((READY + 0.08) + 0.05)
    assert session.session_state == "stopped" and not session._active
    session.stop()
    assert robot.move.call_count == 2
    robot.join_motion.assert_called_once()


@pytest.mark.parametrize("stage", ["submit", "join", "drain", "post"])
def test_stop_failure_is_terminal(session, robot, stage):
    session.__enter__()
    if stage == "submit":
        robot.move.side_effect = RuntimeError("submit failed")
    elif stage == "join":
        robot.join_motion.side_effect = RuntimeError("join failed")
    elif stage == "drain":
        session.recorder.wait_for_finish = Mock(return_value=False)
    else:
        robot.state.dq[2] = 0.1
    with pytest.raises(RuntimeError) as failure:
        session.stop()
    assert session.session_state == "stop_failed" and session._active
    assert str(failure.value) in session._stop_error
    with pytest.raises(RuntimeError, match="Previous stop failed") as repeated:
        session.stop()
    assert str(failure.value) in str(repeated.value)
    with pytest.raises(RuntimeError, match="Inactive"):
        session.set_target(READY)
    assert robot.move.call_count == 2 and robot.join_motion.call_count == int(stage != "submit")


def test_recorder_sync_requires_all_updates_and_resets():
    recorder = TorqueRunRecorder()
    for updates, expected in [
        ([], False),
        ([True, True], True),
        ([True, False, True], False),
        ([False, True], False),
    ]:
        recorder.reset()
        recorder.set_reference(sync_verified=True)
        for verified in updates:
            if verified:
                recorder.set_reference(READY, sync_verified=True)
            else:
                recorder.set_reference(dq_ref=np.zeros(7))
        tick(recorder.on_step, 0, True)
        run = recorder.to_run_data({"reference_sync_verified": not expected})
        assert run.meta["reference_sync_verified"] is expected
        assert run.meta["reference_updates"] == len(updates)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("delay_steps", -1),
        ("delay_steps", True),
        ("delay_steps", 1.0),
        ("joint_offset_rad", np.zeros(6)),
        ("joint_offset_rad", [np.nan] * 7),
        ("observable_mask", [1] * 7),
        ("observable_mask", [True] * 6),
        ("armature", [-1] * 7),
        ("armature", [np.inf] * 7),
        ("armature", np.zeros(6)),
        ("approved", "false"),
        ("robot_model", "unknown"),
        ("payload", replace(PAYLOAD, inertia_col_major=tuple(np.diag([1, 1, 3]).flatten()))),
    ],
)
def test_invalid_bundle(params, field, bad):
    with pytest.raises(ValueError):
        replace(params, **{field: bad})


def test_json_mask_and_coordinate_roundtrip(params, tmp_path):
    path = tmp_path / "params.json"
    params = replace(params, friction_params={"metrics": np.array([np.inf, 1.0])})
    params.to_json(path)
    assert "Infinity" not in path.read_text()
    data = json.loads(path.read_text())
    assert data["friction_params"]["metrics"] == [None, 1]
    loaded = CalibratedParameters.from_json(path)
    assert loaded.payload == PAYLOAD and loaded.source_report == params.source_report
    assert loaded.observable_mask.dtype == np.bool_
    np.testing.assert_array_equal(loaded.armature, params.armature)
    rt = CalibratedFrankaRuntime(loaded)
    q = np.stack([READY, READY + 0.1])
    corrected = rt.correct_q(q)
    np.testing.assert_array_equal(corrected[:, [0, 6]], q[:, [0, 6]])
    np.testing.assert_allclose(corrected[:, 1:6], q[:, 1:6] + params.joint_offset_rad[1:6])
    np.testing.assert_allclose(rt.raw_target_q(corrected), q, atol=1e-15)
    assert isinstance(
        rt.build_franky_friction_params(enabled=True), franky.FrictionCompensationParams
    )
    for invalid in ({"observable_mask": [1] * 7}, {"payload": None}, {"delay_steps": np.inf}):
        path.write_text(json.dumps(data | invalid))
        with pytest.raises(ValueError):
            CalibratedParameters.from_json(path)


def test_offline_pipeline_fields_and_optional_nulls(params, tmp_path):
    path = tmp_path / "calibrated_params.json"
    replace(params, observable_mask=None, armature=None, franky_friction_approx=None).to_json(path)
    data = json.loads(path.read_text())
    data.pop("approved")
    data["command_lpf_cutoff_hz"] = 100
    data["armature_source"] = "explicit_prior"
    data["payload"]["inertia_source"] = "full_dynamic"
    path.write_text(json.dumps(data))
    loaded = CalibratedParameters.from_json(path)
    assert not loaded.approved and loaded.armature is None and loaded.observable_mask is None
    rt = CalibratedFrankaRuntime(loaded)
    np.testing.assert_allclose(rt.correct_q(READY), READY + params.joint_offset_rad)


def test_fci_deployment_denied_before_write(client, robot, params):
    for invalid, error in [
        (replace(params, approved=False), PermissionError),
        (replace(params, robot_model="fr3"), ValueError),
    ]:
        with pytest.raises(error):
            CalibratedFrankaRuntime(invalid).apply_payload(client)
    runtime = CalibratedFrankaRuntime(params)
    robot.state.m_ee = robot.state.m_total = 0.7
    with pytest.raises(RuntimeError, match="m_ee"):
        runtime.apply_payload(client)
    robot.state.m_load = 0.7
    robot.state.m_total = 1.4
    with pytest.raises(RuntimeError, match="m_load"):
        runtime.apply_payload(client, load_registration="desk")
    robot.set_load.assert_not_called()
    assert not robot.moves


@pytest.mark.parametrize("fault", ["Desk", "moving", "mode"])
def test_fci_rechecks_immediately_before_write(client, robot, params, monkeypatch, fault):
    before = client.read_snapshot()
    if fault == "Desk":
        changed = replace(before, m_ee=0.7, m_total=0.7)
    elif fault == "moving":
        changed = replace(before, dq=np.full(7, 0.03))
    else:
        changed = replace(before, robot_mode="Move")
    monkeypatch.setattr(client, "read_snapshot", Mock(side_effect=[before, changed]))
    with pytest.raises(RuntimeError, match="m_ee|stationary"):
        CalibratedFrankaRuntime(params).apply_payload(client)
    robot.set_load.assert_not_called()


def test_desk_readback_never_writes(client, robot, params):
    runtime = CalibratedFrankaRuntime(params)
    state = robot.state
    state.m_ee = state.m_total = PAYLOAD.mass_kg
    state.F_x_Cee = np.array(PAYLOAD.com_m)
    state.I_ee = np.array(PAYLOAD.inertia_col_major).reshape(3, 3, order="F")
    snap = runtime.apply_payload(client, load_registration="desk")
    assert snap.m_ee == PAYLOAD.mass_kg and snap.m_load == 0
    for name, value in (("I_ee", np.eye(3)), ("F_x_Cee", np.zeros(3)), ("I_ee", None)):
        original = getattr(state, name)
        setattr(state, name, value)
        with pytest.raises(RuntimeError, match="readback"):
            runtime.apply_payload(client, load_registration="desk")
        setattr(state, name, original)
    robot.set_load.assert_not_called()
    assert not robot.moves


def test_fci_readback_mismatch_never_moves_or_retries(client, robot, params):
    robot.set_load.side_effect = None
    with pytest.raises(RuntimeError, match="readback"):
        CalibratedFrankaRuntime(params).apply_payload(client)
    robot.set_load.assert_called_once()
    assert not robot.moves


def test_approved_rollback_restores_bundle_and_load(client, robot, params):
    runtime = CalibratedFrankaRuntime(params)
    assert runtime.apply_payload(client).m_load == PAYLOAD.mass_kg
    previous = replace(
        params,
        payload=replace(PAYLOAD, mass_kg=0.4),
        source_report="previous.json",
        joint_offset_rad=np.zeros(7),
        franky_friction_approx=None,
    )
    with pytest.raises(PermissionError):
        runtime.rollback(replace(previous, approved=False), client)
    robot.set_load.assert_called_once()
    restored = runtime.rollback(previous, client)
    assert restored.params is previous and restored is not runtime
    np.testing.assert_array_equal(restored.correct_q(READY), READY)
    assert client.read_snapshot().m_total == 0.4 and robot.set_load.call_count == 2
    assert not robot.moves


def test_friction_opt_in_approval_discount_and_binding(params):
    unapproved = CalibratedFrankaRuntime(replace(params, approved=False))
    assert unapproved.build_franky_friction_params() is None
    with pytest.raises(PermissionError):
        unapproved.build_franky_friction_params(enabled=True)
    friction = unapproved.build_franky_friction_params(
        enabled=True, allow_unapproved=True, discount=0.85, velocity_epsilon=0.02
    )
    assert isinstance(friction, franky.FrictionCompensationParams)
    assert friction.velocity_epsilon == 0.02
    for key in ("coulomb", "viscous", "max_torque"):
        np.testing.assert_allclose(
            getattr(friction, key), params.franky_friction_approx[key] * 0.85
        )
    runtime = CalibratedFrankaRuntime(params)
    for invalid in (
        dict(discount=0),
        dict(discount=0.851),
        dict(discount=np.nan),
        dict(velocity_epsilon=0.019),
        dict(velocity_epsilon=np.inf),
    ):
        with pytest.raises(ValueError):
            runtime.build_franky_friction_params(enabled=True, **invalid)


def test_reject_unconverted_or_unsafe_approximations(params):
    approx = params.franky_friction_approx
    for invalid in (
        None,
        {},
        {"weights": [1]},
        approx | {"weights": [1]},
        approx | {"coulomb": np.zeros(6)},
        approx | {"viscous": [-1] * 7},
        approx | {"max_torque": [np.inf] * 7},
    ):
        rt = CalibratedFrankaRuntime(replace(params, franky_friction_approx=invalid))
        assert rt.build_franky_friction_params() is None
        with pytest.raises(ValueError):
            rt.build_franky_friction_params(enabled=True)
