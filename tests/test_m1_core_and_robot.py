"""Offline M1 tests using the installed bindings and an in-memory robot."""

from dataclasses import replace
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import franky
import h5py
import numpy as np
import pytest
import yaml

from franka_twin.core import (
    DATASET_PATHS,
    DATASET_SPECS,
    META_FILE,
    REQUIRED_KEYS,
    SEGMENTS_FILE,
    TIMESERIES_FILE,
    check_profile_wheel_compatibility,
    check_run_continuity,
    detect_installed_franky_server_version,
    load_profile,
    load_run,
    save_run,
    validate_run,
)
from franka_twin.core import run as storage
from franka_twin.robot import (
    LOOPBACK_HOSTS,
    FrankaClient,
    PayloadSpec,
    TorqueRunRecorder,
    TorqueTrackingSession,
    affine_to_col_major_16,
    assert_bare_desk_load,
    assert_load_readback_matches,
    assert_loopback_host,
    build_chirp_torque_profile,
    build_fourier_trajectory,
    build_safe_step_profile,
    col_major_16_to_matrix,
    extract_active_errors,
    get_joint_limits,
    validate_joint_trajectory,
)

PROFILE = Path(__file__).resolve().parents[1] / "configs" / "bare.yaml"
READY = np.deg2rad([0, -45, 0, -135, 0, 90, 45])
POSE = np.array([[0.0, -1, 0, 0.2], [1, 0, 0, 0.3], [0, 0, 1, 0.4], [0, 0, 0, 1]])
PAYLOAD = PayloadSpec(0.5, (0.0, 0.01, 0.04), tuple((np.eye(3) * 0.002).flatten()))


@pytest.fixture(autouse=True)
def constructor(monkeypatch):
    # Even regressions in preflight must never connect.
    mock = Mock(side_effect=AssertionError("Unexpected connection"))
    monkeypatch.setattr(franky, "Robot", mock)
    return mock


def state(k=0):
    return SimpleNamespace(
        time=franky.Duration(1000 + k),
        q=READY.copy(),
        dq=np.zeros(7),
        tau_J=np.full(7, 1.0),
        dtau_J=np.zeros(7),
        tau_J_d=np.full(7, 2.0),
        tau_ext_hat_filtered=np.zeros(7),
        O_T_EE=franky.Affine(POSE),
        m_ee=0.0,
        m_load=0.0,
        m_total=0.0,
        F_x_Cload=np.zeros(3),
        I_load=np.zeros((3, 3)),
        F_x_Cee=np.zeros(3),
        I_ee=np.eye(3),
        F_x_Ctotal=np.zeros(3),
        I_total=np.eye(3),
        control_command_success_rate=1.0,
        robot_mode=franky.RobotMode.Move,
        current_errors=franky.Errors(),
        last_motion_errors=franky.Errors(),
    )


def tick(callback, k, finished=False, sample=None):
    # Torques has no public constructor. Use the wheel's pickle state protocol.
    command = franky.Torques.__new__(franky.Torques)
    command.__setstate__(([3.0] * 7, finished))
    callback(
        sample if sample is not None else state(k),
        franky.Duration(int(k > 0)),
        franky.Duration(0 if finished else k),
        franky.Duration(k),
        command,
    )


@pytest.fixture
def run():
    rec = TorqueRunRecorder()
    for k in range(5):
        tick(rec.on_step, k, k == 4)
    return rec.to_run_data(
        {}, [{"start": 1, "end": 5, "contiguous_start": 0}], require_finished=True
    )


def test_pose_and_error_bindings():
    vector = POSE.ravel(order="F")
    for pose in (franky.Affine(POSE), POSE, vector):
        np.testing.assert_array_equal(affine_to_col_major_16(pose), vector)
    np.testing.assert_array_equal(col_major_16_to_matrix(vector), POSE)
    for bad in (np.zeros((1, 16)), np.zeros(15), np.full(16, np.nan)):
        with pytest.raises(ValueError):
            affine_to_col_major_16(bad)
        with pytest.raises(ValueError):
            col_major_16_to_matrix(bad)
    assert bool(franky.Errors())
    assert extract_active_errors(franky.Errors()) == []
    flags = list(franky.Errors().__getstate__())
    flags[6] = True
    errors = franky.Errors.__new__(franky.Errors)
    errors.__setstate__(tuple(flags))
    for source in (errors, ["joint_reflex"], ("joint_reflex",), {"joint_reflex"}):
        assert extract_active_errors(source) == ["joint_reflex"]


def test_complete_capture_requires_first_tick():
    rec = TorqueRunRecorder()
    tick(rec.on_step, 2)
    tick(rec.on_step, 3, finished=True)
    with pytest.raises(RuntimeError, match="first tick"):
        rec.to_run_data({}, require_complete=True)


def test_recorder_and_complete_contract(run, tmp_path):
    assert run.meta["first_tick_seen"] and run.meta["motion_finished_seen"]
    assert run.meta["t_robot_ms_source"] == "robot_state"
    assert run.meta["continuity_ok"] and run.meta["contiguous_blocks"] == [(0, 5)]
    assert not run.meta["reference_active"] and run.meta["reference_updates"] == 0
    assert validate_run(run).is_valid
    assert not validate_run(run, check_schema_version=True).is_valid
    assert set(REQUIRED_KEYS) == {"t_abs", "dt", "q", "dq", "tau_J", "tau_cmd"}
    assert len(DATASET_SPECS) == 20 and run.arrays.keys() == DATASET_SPECS.keys()
    assert np.all(run.arrays["tau_cmd"] == 3) and np.all(run.arrays["tau_J_d"] == 2)
    assert np.all(run.arrays["robot_mode"] == int(franky.RobotMode.Move))
    np.testing.assert_array_equal(run.arrays["t_robot_ms"], np.arange(1000, 1005))
    np.testing.assert_array_equal(run.arrays["O_T_EE"][0], POSE.ravel(order="F"))
    run.arrays["q"] = run.arrays["q"].astype("float32")
    run.arrays["robot_mode"] = run.arrays["robot_mode"].astype("int64")
    path = save_run(tmp_path / "data", run)
    loaded = load_run(path)
    assert "schema_version" not in run.meta
    assert loaded.meta["schema_version"] == 2 and loaded.meta["num_samples"] == 5
    assert loaded.segments == run.segments
    assert validate_run(loaded, check_schema_version=True).is_valid
    joints = {
        "q",
        "dq",
        "tau_J",
        "dtau_J",
        "tau_ext",
        "tau_cmd",
        "tau_J_d",
        "q_ref",
        "dq_ref",
        "tau_ff",
    }
    with h5py.File(path / TIMESERIES_FILE) as h5:
        assert h5.attrs["schema_version"] == 2
        for key, spec in DATASET_SPECS.items():
            suffix = (7,) if key in joints else (16,) if key == "O_T_EE" else ()
            dtype = {"robot_mode": "int32", "t_robot_ms": "int64"}.get(key, "float64")
            ds = h5[DATASET_PATHS[key]]
            assert ds.shape == (5, *suffix) and ds.dtype == spec.dtype == np.dtype(dtype)
            assert spec.required == (key in REQUIRED_KEYS)
            np.testing.assert_array_equal(loaded.arrays[key], run.arrays[key])


def test_continuity_splits_all_bad_transitions(run, tmp_path):
    arrays = run.arrays
    arrays["t_abs"][:] = [0, 0.001, 0.003, 0.003, 0.002]
    arrays["t_robot_ms"][:] = [0, 2, 3, 4, 5]
    report = validate_run(run).continuity
    assert not report.is_contiguous_1khz
    assert report.gap_indices == [2, 3, 4]
    assert report.duplicate_indices == [3] and report.clock_regressions == [4]
    assert report.robot_clock_mismatches == [1]
    assert report.contiguous_blocks == [(i, i + 1) for i in range(5)]
    assert check_run_continuity(arrays, check_robot_clock=False).contiguous_blocks[0] == (0, 2)
    run.segments = [{"start": a, "end": b} for a, b in report.contiguous_blocks]
    loaded = load_run(save_run(tmp_path / "diagnostic", run))
    np.testing.assert_array_equal(loaded.arrays["t_abs"], arrays["t_abs"])
    assert not validate_run(loaded).ok and validate_run(loaded, check_continuity=False).ok


def test_first_dt_and_joint_clock_jump(run):
    a = run.arrays
    for initial in (0, 0.001):
        a["dt"][0] = initial
        assert check_run_continuity(a).is_contiguous_1khz
    for initial in (-1e-12, 0.002):
        a["dt"][0] = initial
        assert not check_run_continuity(a).is_contiguous_1khz
    a["dt"][0] = 0
    a["dt"][2] = 0.003
    a["t_abs"][2:] += 0.002
    a["t_robot_ms"][2:] += 2
    report = check_run_continuity(a)
    assert report.contiguous_blocks == [(0, 2), (2, 5)]
    assert report.gap_indices == [2] and not report.robot_clock_mismatches
    assert report.max_dt_error_s == pytest.approx(0.002)


@pytest.mark.parametrize(
    "bad",
    [
        "missing",
        "unknown",
        "empty",
        "shape",
        "length",
        "nan",
        "inf",
        "dtype",
        "range",
        "negative_dt",
    ],
)
def test_refuse_bad_arrays(run, tmp_path, bad):
    arrays = run.arrays
    if bad == "missing":
        del arrays["tau_J"]
    elif bad == "unknown":
        arrays["extra"] = np.zeros(5)
    elif bad == "empty":
        run.arrays = {k: v[:0] for k, v in arrays.items()}
        run.segments = []
    elif bad == "shape":
        arrays["q"] = np.zeros((5, 1, 7))
    elif bad == "length":
        arrays["dq"] = arrays["dq"][:-1]
    elif bad in ("nan", "inf"):
        arrays["tau_cmd"][0, 0] = float(bad)
    elif bad == "dtype":
        arrays["t_robot_ms"] = np.full(5, 1.1)
    elif bad == "range":
        arrays["robot_mode"] = np.full(5, 2**35)
    else:
        arrays["dt"][0] = -0.001
    assert not validate_run(run).is_valid
    with pytest.raises(ValueError):
        save_run(tmp_path / "bad", run)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "segments",
    [
        {},
        [2],
        [{"start": 2}],
        [{"contiguous_start": 0}],
        [{"start": 2, "end": 2}],
        [{"start": -1, "end": 3}],
        [{"start": 0, "end": 6}],
        [{"start": 0, "end": 5, "contiguous_start": 1}],
        [{"start": 0.5, "end": 2}],
    ],
)
def test_refuse_invalid_segments(run, tmp_path, segments):
    run.segments = segments
    with pytest.raises(ValueError, match="segments"):
        save_run(tmp_path / "bad", run)


@pytest.mark.parametrize(
    "fault", ["meta", "count", "h5", "missing", "shape", "nan", "inf", "segments", "truncated"]
)
def test_corrupt_disk_run(run, tmp_path, fault):
    path = save_run(tmp_path / "data", run)
    file = path / TIMESERIES_FILE
    if fault == "meta":
        (path / META_FILE).write_text('{"schema_version": 1}')
        assert load_run(path, strict=False).meta["schema_version"] == 1
    elif fault == "count":
        (path / META_FILE).write_text('{"schema_version": 2, "num_samples": 4}')
    elif fault == "segments":
        (path / SEGMENTS_FILE).write_text('[{"start": 1, "end": 6}]')
    elif fault == "truncated":
        file.write_bytes(file.read_bytes()[:100])
    else:
        with h5py.File(file, "r+") as h5:
            if fault == "h5":
                h5.attrs["schema_version"] = 1
            elif fault in ("missing", "shape"):
                del h5["obs/q"]
                if fault == "shape":
                    h5["obs/q"] = np.zeros((5, 6))
            else:
                h5["obs/q"][0, 0] = float(fault)
    with pytest.raises(ValueError):
        load_run(path)


def test_atomic_replace_and_failed_verification(run, tmp_path, monkeypatch):
    path = save_run(tmp_path / "run", run)
    with pytest.raises(FileExistsError):
        save_run(path, run)
    run.meta["revision"] = 2
    save_run(path, run, overwrite=True)
    assert load_run(path).meta["revision"] == 2
    run.meta["revision"] = 3

    def corrupt_stage(stage):
        assert stage.parent == tmp_path and stage.name.startswith(".staging_")
        assert load_run(path).meta["revision"] == 2
        (stage / TIMESERIES_FILE).write_bytes(b"broken")
        return load_run(stage)

    monkeypatch.setattr(storage, "load_run", corrupt_stage)
    for out in (path, tmp_path / "new"):
        with pytest.raises(ValueError):
            save_run(out, run, overwrite=True)
        assert list(tmp_path.iterdir()) == [path]
        assert load_run(path).meta["revision"] == 2


def test_callback_diagnostics_and_reset():
    rec = TorqueRunRecorder(max_samples=2)
    with pytest.raises(RuntimeError):
        rec.to_run_data({})
    sample = state()
    rec.set_reference(READY)
    tick(rec.on_step, 0, sample=sample)
    sample.q[:] = 0
    sample.O_T_EE = np.zeros(15)
    tick(rec.on_step, 1, True, sample)
    assert rec.has_errors and len(rec.callback_errors) == 1
    assert rec.num_samples == 1 and not rec.wait_for_finish(0)
    with pytest.raises(RuntimeError, match="callback"):
        rec.to_run_data({})
    with pytest.raises(RuntimeError, match="motion_finished"):
        rec.to_run_data({}, allow_errors=True, require_finished=True)
    sample = state(2)
    del sample.time
    rec.set_reference(q_ref=READY + 0.1)
    tick(rec.on_step, 2, sample=sample)
    data = rec.to_run_data({}, allow_errors=True)
    np.testing.assert_array_equal(data.arrays["q"][0], READY)
    np.testing.assert_array_equal(data.arrays["q_ref"][0], READY)
    assert data.meta["callback_error_count"] == 1 and data.meta["reference_updates"] == 2
    assert data.meta["t_robot_ms_source"] == "fallback"
    assert data.meta["reference_active"] and not data.meta["continuity_ok"]
    rec.reset()
    tick(rec.on_step, 0)
    tick(rec.on_step, 1)
    tick(rec.on_step, 2, True)
    assert not rec.wait_for_finish(0) and rec.has_errors and rec.num_samples == 2
    with pytest.raises(RuntimeError, match="overflow"):
        rec.to_run_data({})
    assert rec.to_run_data({}, allow_errors=True).meta["overflowed"]
    rec.reset()
    tick(rec.on_step, 0, True)
    assert rec.wait_for_finish(0) and not rec.has_errors
    assert rec.to_run_data({}, require_finished=True).meta["motion_finished_count"] == 1
    rec.reset()
    assert not rec.wait_for_finish(0) and rec.num_samples == 0


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("model", "other"),
        ("control_mode", "invalid"),
        ("server_version", 4),
        ("server_version", 5.1),
        ("desk_load_mode", "unknown"),
        ("nominal_mass_kg", -1),
        ("nominal_mass_kg", float("inf")),
        ("ready_deg", [0] * 7),
        ("ready_deg", [0] * 6),
        ("ready_deg", [float("nan")] * 7),
    ],
)
def test_yaml_guards(tmp_path, key, bad):
    cfg = yaml.safe_load(PROFILE.read_text())
    section = cfg["robot"] if key in cfg["robot"] else cfg
    section[key] = bad
    path = tmp_path / "profile.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        load_profile(path)


@pytest.mark.parametrize(
    ("lib", "server"),
    [
        ("0.9.2", 5),
        ("0.12.1", 6),
        ("0.13.3", 7),
        ("0.14.2", 8),
        ("0.17.0", 9),
        ("0.21.3", 10),
        ("0.9.20", None),
    ],
)
def test_wheel_mapping(lib, server, monkeypatch):
    wheel = "2.1.0+libfranka." + lib
    monkeypatch.setattr(metadata, "version", lambda name: wheel)
    assert detect_installed_franky_server_version() == (wheel, server)
    bare = load_profile(PROFILE)
    assert check_profile_wheel_compatibility(bare)[0] == (server == 5)
    if server:
        fr3 = replace(bare, robot_model="fr3", server_version=server)
        assert check_profile_wheel_compatibility(fr3)[0] == (server >= 6)
        if server >= 6:
            assert not check_profile_wheel_compatibility(replace(bare, server_version=server))[0]


def test_wheel_missing(monkeypatch):
    monkeypatch.setattr(metadata, "version", Mock(side_effect=metadata.PackageNotFoundError))
    assert detect_installed_franky_server_version() == (None, None)
    assert not check_profile_wheel_compatibility(load_profile(PROFILE))[0]
    with pytest.raises(RuntimeError, match="wheel"):
        FrankaClient(allow_collision_behavior_write=True)


def test_connection_guards_and_realtime_policy(constructor, monkeypatch):
    monkeypatch.setattr(metadata, "version", lambda name: "2.1.0+libfranka.0.9.2")
    with pytest.raises(ValueError):
        FrankaClient(model="unknown")
    with pytest.raises(PermissionError, match="collision"):
        FrankaClient()
    with pytest.raises(RuntimeError, match="wheel"):
        FrankaClient(model="fr3", allow_collision_behavior_write=True)
    for host in ("localhost.example", "172.16.1.2", "0.0.0.0", "127.0.0.2"):
        with pytest.raises(ValueError, match="loopback"):
            FrankaClient(host, sim=True)
        with pytest.raises(ValueError):
            FrankaClient(host, sim=True, robot=object())
    constructor.assert_not_called()
    constructor.side_effect = None
    FrankaClient(
        allow_collision_behavior_write=True, default_torque_threshold=12, default_force_threshold=15
    )
    constructor.assert_called_once_with(
        "172.16.1.2",
        realtime_config=franky.RealtimeConfig.Enforce,
        default_torque_threshold=12,
        default_force_threshold=15,
    )
    assert LOOPBACK_HOSTS == {"127.0.0.1", "localhost", "::1"}
    for host in LOOPBACK_HOSTS:
        assert_loopback_host(host)
        FrankaClient(host, sim=True)
        assert constructor.call_args.kwargs["realtime_config"] == franky.RealtimeConfig.Ignore


def test_physical_payload_and_mass_guards():
    PAYLOAD.validate()
    for last in (2.0, 3.0):
        inertia = tuple(np.diag([1.0, 1.0, last]).flatten())
        with pytest.raises(ValueError, match="triangle"):
            replace(PAYLOAD, inertia_col_major=inertia).validate()
    for bad in (np.inf, np.nan, -1.0):
        with pytest.raises(ValueError):
            assert_bare_desk_load(bad, 0.0, 0.0, allow_nonzero=True)
    with pytest.raises(RuntimeError, match="m_total"):
        assert_bare_desk_load(0.1, 0.2, 0.4, allow_nonzero=True)
    args = dict(
        expected=PAYLOAD,
        m_load=0.5,
        m_ee=0.0,
        m_total=0.5,
        com_load=PAYLOAD.com_m,
        inertia_load=PAYLOAD.inertia_col_major,
    )
    assert_load_readback_matches(**args)
    for change in (
        dict(m_load=0.51, m_total=0.51),
        dict(m_total=0.49),
        dict(com_load=np.zeros(3)),
        dict(inertia_load=np.eye(3)),
        dict(inertia_load=np.full(9, np.nan)),
    ):
        with pytest.raises(RuntimeError):
            assert_load_readback_matches(**(args | change))


class OfflineRobot:
    def __init__(self):
        self.state = state()
        self.state.robot_mode = franky.RobotMode.Idle
        self.is_in_control = False
        self.has_errors = False
        self.recover_from_errors = Mock(return_value=True)
        self.set_load = Mock(side_effect=self._write_load)
        self.callbacks = {}
        self.moves = []
        self.joined = False

    def _write_load(self, mass, com, inertia):
        self.state.m_load = self.state.m_total = mass
        self.state.F_x_Cload = np.array(com)
        self.state.I_load = np.array(inertia).reshape((3, 3), order="F")

    def move(self, motion, *, asynchronous):
        assert asynchronous and motion in self.callbacks
        self.state.robot_mode = franky.RobotMode.Move
        self.is_in_control = True
        self.moves.append(motion)
        if isinstance(motion, franky.JointImpedanceTrackingMotion):
            np.testing.assert_array_equal(motion.get_reference().q, READY)
            tick(self.callbacks[motion], 0)
        else:
            assert isinstance(motion, franky.TorqueStopMotion)
            tick(self.callbacks[motion], 1)

    def join_motion(self, timeout=None):
        assert isinstance(self.moves[-1], franky.TorqueStopMotion)
        self.state.robot_mode = franky.RobotMode.Idle
        self.is_in_control = False
        self.joined = True
        return True


def test_snapshot_recovery_and_load_safety():
    robot = OfflineRobot()
    client = FrankaClient(robot=robot)
    robot.state.last_motion_errors = ["joint_reflex"]
    snap = client.read_snapshot()
    assert snap.last_motion_errors == ["joint_reflex"] and not snap.has_errors
    np.testing.assert_array_equal(snap.ee_pos_m, POSE[:3, 3])
    np.testing.assert_array_equal(snap.O_T_EE, POSE.ravel(order="F"))
    for key in ("F_x_Cload", "I_load", "F_x_Cee", "I_ee", "F_x_Ctotal", "I_total"):
        np.testing.assert_array_equal(getattr(snap, key), getattr(robot.state, key))
    robot.has_errors = True
    assert client.read_snapshot().has_errors
    with pytest.raises(RuntimeError):
        client.move_joints_torque(READY)
    robot.recover_from_errors.assert_not_called()
    assert not client.recover_from_errors()
    robot.recover_from_errors.assert_called_once()
    robot.has_errors = False
    robot.state.current_errors = ["joint_reflex"]
    with pytest.raises(RuntimeError):
        client.move_joints_torque(READY)
    robot.state.current_errors = franky.Errors()
    assert client.recover_from_errors()
    for bad in (np.zeros(7), np.full(7, np.nan)):
        with pytest.raises(ValueError):
            client.move_joints_torque(bad)
    robot.state.m_ee = robot.state.m_total = 0.1
    with pytest.raises(RuntimeError):
        client.set_load_safe(PAYLOAD)
    with pytest.raises(RuntimeError):
        client.set_load_safe(PayloadSpec(0, (0, 0, 0), (0,) * 9))
    robot.state.m_ee = 0.0
    with pytest.raises(RuntimeError):
        client.set_load_safe(PAYLOAD)
    robot.set_load.assert_not_called()
    robot.state.m_total = 0.0
    robot.set_load.side_effect = None
    with pytest.raises(RuntimeError, match="readback") as exc_info:
        client.set_load_safe(PAYLOAD, readback_timeout_s=0.03, readback_poll_s=0.01)
    msg = str(exc_info.value)
    assert "expected=0.500000" in msg
    assert "m_ee=0.000000" in msg and "m_load=0.000000" in msg and "m_total=0.000000" in msg
    assert robot.moves == []
    robot.set_load.side_effect = robot._write_load
    client.set_load_safe(PAYLOAD)
    np.testing.assert_array_equal(client.read_snapshot().F_x_Cload, PAYLOAD.com_m)


def test_set_load_safe_polls_stale_udp_readback_and_reports_details(monkeypatch):
    robot = OfflineRobot()
    client = FrankaClient(robot=robot)
    now = [0.0]
    sleeps: list[float] = []

    def fake_mono() -> float:
        return now[0]

    def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    monkeypatch.setattr("franka_twin.robot.client.time.monotonic", fake_mono)
    monkeypatch.setattr("franka_twin.robot.client.time.sleep", fake_sleep)

    # Simulate 2 stale pre-write UDP datagrams (m_load=0) before state refreshes on poll #3.
    reads_after_write = [0]

    def delayed_write(mass, com, inertia):
        reads_after_write[0] = 0
        pending = (mass, np.array(com), np.array(inertia).reshape((3, 3), order="F"))

        orig_read = client.read_snapshot

        def patched_read():
            reads_after_write[0] += 1
            if reads_after_write[0] >= 3:
                robot.state.m_load = robot.state.m_total = pending[0]
                robot.state.F_x_Cload = pending[1]
                robot.state.I_load = pending[2]
            return orig_read()

        monkeypatch.setattr(client, "read_snapshot", patched_read)

    robot.set_load.side_effect = delayed_write
    snap = client.set_load_safe(PAYLOAD, readback_timeout_s=0.25, readback_poll_s=0.015)
    assert snap.m_load == pytest.approx(PAYLOAD.mass_kg)
    assert reads_after_write[0] == 3
    assert len(sleeps) == 2

    # Anti-double-load during readback fails fast without sleeping.
    robot2 = OfflineRobot()
    client2 = FrankaClient(robot=robot2)
    sleeps.clear()
    now[0] = 0.0

    def corrupt_desk_write(mass, com, inertia):
        robot2.state.m_ee = 0.2
        robot2.state.m_load = mass
        robot2.state.m_total = 0.2 + mass

    robot2.set_load.side_effect = corrupt_desk_write
    with pytest.raises(RuntimeError, match="zero Desk m_ee"):
        client2.set_load_safe(PAYLOAD, readback_timeout_s=0.25, readback_poll_s=0.015)
    assert sleeps == []

    # COM / inertia mismatch errors include diagnostics and expected/got details.
    with pytest.raises(RuntimeError, match="max\\|diff\\|"):
        assert_load_readback_matches(
            PAYLOAD,
            PAYLOAD.mass_kg,
            np.zeros(3),
            PAYLOAD.inertia_col_major,
            0.0,
            PAYLOAD.mass_kg,
        )
    with pytest.raises(RuntimeError, match="max\\|diff\\|"):
        assert_load_readback_matches(
            PAYLOAD,
            PAYLOAD.mass_kg,
            PAYLOAD.com_m,
            np.eye(3),
            0.0,
            PAYLOAD.mass_kg,
        )


@pytest.fixture
def session_robot(monkeypatch):
    robot = OfflineRobot()
    register = franky.TorqueStopMotion.register_callback

    def capture(motion, callback):
        register(motion, callback)
        robot.callbacks[motion] = callback

    for cls in (franky.JointImpedanceTrackingMotion, franky.TorqueStopMotion):
        monkeypatch.setattr(cls, "register_callback", capture)
    return robot


@pytest.mark.parametrize("via_client", [False, True])
def test_tracking_and_delayed_stop(session_robot, monkeypatch, via_client):
    robot = session_robot
    client = FrankaClient(robot=robot)
    recorder = TorqueRunRecorder()
    wait = recorder.wait_for_finish

    def drain(timeout_s):
        assert robot.joined and not wait(0)
        tick(robot.callbacks[robot.moves[-1]], 2, True)
        return wait(timeout_s)

    monkeypatch.setattr(recorder, "wait_for_finish", drain)
    goal = READY + 0.001
    if via_client:
        client.move_joints_torque(goal, duration_s=0.05, settle_s=0.0, recorder=recorder)
    else:
        with TorqueTrackingSession(client, recorder) as session:
            session.set_target(goal, np.zeros(7), np.ones(7))
            np.testing.assert_array_equal(session.motion.get_reference().tau_ff, np.ones(7))
        session.stop()
        with pytest.raises(RuntimeError):
            session.set_target(goal)
    assert len(robot.moves) == 2
    np.testing.assert_allclose(robot.moves[0].get_reference().q, goal)
    robot.recover_from_errors.assert_not_called()
    data = recorder.to_run_data({}, require_finished=True)
    assert data.num_samples == 3 and data.meta["continuity_ok"]
    assert data.meta["motion_finished_count"] == 1


def test_stop_requires_final_row_even_after_join(session_robot):
    client = FrankaClient(robot=session_robot)
    with pytest.raises(RuntimeError, match="motion_finished"):
        with TorqueTrackingSession(client, finish_timeout_s=0) as session:
            session.set_target(READY)
    assert session_robot.joined
    with pytest.raises(RuntimeError, match="motion_finished"):
        session.recorder.to_run_data({}, require_finished=True)


@pytest.mark.parametrize("step", [2.0, -2.0])
def test_safe_step(step):
    t, tau = build_safe_step_profile(3, step)
    np.testing.assert_allclose(np.diff(t), 0.001)
    assert tau.shape == (900, 7) and not np.delete(tau, 3, axis=1).any()
    assert not tau[:500].any() and np.all(tau[500:650, 3] == step)
    assert np.all(np.diff(abs(tau[649:750, 3])) <= 0)
    assert not tau[750:].any()
    with pytest.raises(ValueError):
        build_safe_step_profile(7, step)
    with pytest.raises(ValueError):
        build_safe_step_profile(0, step, ramp_down_s=0.0)


def test_fourier_analytic_derivatives_and_limits():
    lower, upper = get_joint_limits()
    t, q, dq, ddq = build_fourier_trajectory(READY, lower_limits=lower, upper_limits=upper)
    assert t[0] == 0 and t[-1] == 8 and q.shape == dq.shape == ddq.shape == (8001, 7)
    np.testing.assert_array_equal(q[[0, -1]], np.stack([READY] * 2))
    assert not dq[[0, -1]].any() and not ddq[[0, -1]].any()
    assert np.all(np.ptp(q, axis=0) > 0.01)
    np.testing.assert_allclose(np.gradient(q, 0.001, axis=0)[1:-1], dq[1:-1], atol=3e-6)
    np.testing.assert_allclose(np.gradient(dq, 0.001, axis=0)[1:-1], ddq[1:-1], atol=1e-5)
    np.testing.assert_array_equal(build_fourier_trajectory(READY)[1], q)
    assert validate_joint_trajectory(q, dq, max_vel_rad_s=1.0) == (True, [])
    assert not validate_joint_trajectory(q, dq, max_vel_rad_s=0.001)[0]
    assert not validate_joint_trajectory(q, dq[:-1])[0]
    assert not validate_joint_trajectory(q[:0])[0]
    q[100, 1] = upper[1] - 0.01
    ok, issues = validate_joint_trajectory(q)
    assert not ok and "J2" in issues[0]
    q[100, 1] = np.nan
    assert not validate_joint_trajectory(q)[0]
    tight = build_fourier_trajectory(
        READY, amplitude=1, lower_limits=READY - 0.01, upper_limits=READY + 0.01
    )[1]
    assert np.all(abs(tight - READY) < 0.01)
    with pytest.raises(ValueError):
        build_fourier_trajectory(READY, lower_limits=READY + 0.1)


def test_chirp_taper_and_frequency():
    t, tau = build_chirp_torque_profile(1)
    assert tau.shape == (len(t), 7) and not np.delete(tau, 1, axis=1).any()
    assert not tau[:501].any() and not tau[-1].any()
    signal = tau[500:, 1]
    assert np.max(abs(signal)) <= 2
    assert np.max(abs(signal[-25:])) < 0.05
    crossings = np.flatnonzero(np.diff(np.signbit(signal)))
    assert np.sum(crossings < 2000) < np.sum(crossings > 6000)
    for bad in (dict(f_start_hz=0), dict(f_end_hz=510), dict(taper_s=5), dict(dt=0)):
        with pytest.raises(ValueError):
            build_chirp_torque_profile(0, **bad)


def test_control_fault_joins_without_restarting(session_robot):
    robot = session_robot
    robot.join_motion = Mock(side_effect=RuntimeError("injected control fault"))
    client = FrankaClient(robot=robot)
    with pytest.raises(RuntimeError, match="injected control fault"):
        with TorqueTrackingSession(client) as session:
            with pytest.raises(RuntimeError, match="active control"):
                client.set_load_safe(PAYLOAD)
            robot.is_in_control = False
            session.set_target(READY)
    robot.join_motion.assert_called_once()
    robot.set_load.assert_not_called()
    assert len(robot.moves) == 1
    robot.recover_from_errors.assert_not_called()


def test_disk_checksum_and_unknown_dataset(run, tmp_path):
    path = save_run(tmp_path / "checked", run)
    file = path / TIMESERIES_FILE
    with h5py.File(file, "r+") as h5:
        h5["obs/unknown"] = np.arange(5)
    with pytest.raises(ValueError, match="Unknown"):
        load_run(path)
    with h5py.File(file, "r+") as h5:
        del h5["obs/unknown"]
        offset = h5["obs/q"].id.get_chunk_info(0).byte_offset
    with file.open("r+b") as stream:
        stream.seek(offset)
        byte = stream.read(1)[0]
        stream.seek(offset)
        stream.write(bytes([byte ^ 1]))
    with pytest.raises(ValueError):
        load_run(path)


def test_failed_publish_keeps_previous_directory(run, tmp_path, monkeypatch):
    target = save_run(tmp_path / "existing", run)
    run.meta["new"] = True
    monkeypatch.setattr(storage, "_publish", Mock(side_effect=OSError("exchange failed")))
    with pytest.raises(OSError, match="exchange failed"):
        save_run(target, run, overwrite=True)
    assert list(tmp_path.iterdir()) == [target]
    assert "new" not in load_run(target).meta


def test_strict_rejects_nonfinite_json(run, tmp_path):
    path = save_run(tmp_path / "json", run)
    (path / SEGMENTS_FILE).write_text('[{"stats": [NaN]}]')
    with pytest.raises(ValueError, match="Non-finite"):
        load_run(path)


def test_normal_stop_on_invalid_reference(session_robot, monkeypatch):
    robot = session_robot
    join = robot.join_motion

    def finish(timeout):
        join(timeout=timeout)
        tick(robot.callbacks[robot.moves[-1]], 2, True)
        return True

    monkeypatch.setattr(robot, "join_motion", finish)
    with pytest.raises(ValueError, match="limits"):
        with TorqueTrackingSession(FrankaClient(robot=robot)) as session:
            session.set_target(np.zeros(7))
    assert robot.joined and session.recorder.wait_for_finish(0)
    assert len(robot.moves) == 2
    np.testing.assert_array_equal(robot.moves[0].get_reference().q, READY)
