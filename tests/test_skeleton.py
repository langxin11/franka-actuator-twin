"""Skeleton tests verifying imports, safety invariants, v2 HDF5 schema, latency ID, and CLI."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from franka_twin.cli import build_parser
from franka_twin.core import SCHEMA_VERSION, is_run_dir, load_profile, load_run, save_run
from franka_twin.ident import FRICTION_MODELS, estimate_step_latency
from franka_twin.robot import (
    CalibratedFrankaRuntime,
    CalibratedParameters,
    PayloadSpec,
    TorqueRunRecorder,
    assert_bare_desk_load,
    assert_no_double_load,
    build_resting_torque_step_profile,
    get_joint_limits,
)
from franka_twin.robot.safety import FORBIDDEN_NATIVE_MOTIONS

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_franky_is_importable_from_environment() -> None:
    import franky

    assert hasattr(franky, "Robot")
    assert hasattr(franky, "JointImpedanceTracker")
    assert hasattr(franky, "CartesianImpedanceTracker")
    assert hasattr(franky, "CRISPTracker")


def test_no_forbidden_native_position_motions_imported_in_robot_package() -> None:
    robot_dir = REPO_ROOT / "src" / "franka_twin" / "robot"
    for py_file in robot_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "franky":
                imported = {alias.name for alias in node.names}
                overlap = imported & FORBIDDEN_NATIVE_MOTIONS
                assert not overlap, f"{py_file.name} imports forbidden native motions: {overlap}"


def test_profiles_load_and_enforce_torque_only() -> None:
    bare = load_profile(REPO_ROOT / "configs" / "bare.yaml")
    gripper = load_profile(REPO_ROOT / "configs" / "dm4310_d435i.yaml")
    assert bare.control_mode == "torque_only"
    assert gripper.control_mode == "torque_only"
    assert gripper.flange_yaw_deg == pytest.approx(45.0)
    assert gripper.attachment_to_flange_z_deg == pytest.approx(135.0)
    assert bare.ready_rad.shape == (7,)


def test_anti_double_load_and_bare_load_guards() -> None:
    assert_bare_desk_load(0.0, 0.0, 0.0)
    with pytest.raises(RuntimeError):
        assert_bare_desk_load(0.7575, 0.0, 0.7575)
    assert_bare_desk_load(0.7575, 0.0, 0.7575, allow_nonzero=True)

    assert_no_double_load(0.0, 0.7575)
    with pytest.raises(RuntimeError):
        assert_no_double_load(0.7575, 0.7575)


def test_payload_and_calibrated_runtime_roundtrip() -> None:
    payload = PayloadSpec(
        mass_kg=0.757501,
        com_m=(0.003673, -0.003648, 0.048509),
        inertia_col_major=(
            0.001665, -0.000127, 0.000193,
            -0.000127, 0.001737, -0.000150,
            0.000193, -0.000150, 0.001282,
        ),
    )
    offset = np.array([0.0, 0.002, -0.001, 0.003, 0.0, -0.002, 0.0])
    rt = CalibratedFrankaRuntime(
        CalibratedParameters(
            delay_steps=2,
            payload=payload,
            joint_offset_rad=offset,
            friction_model="M5",
            friction_params={},
        )
    )
    q_raw = np.zeros(7)
    assert np.allclose(rt.raw_target_q(rt.correct_q(q_raw)), q_raw)


def test_run_h5_v2_roundtrip_and_recorder(tmp_path: Path) -> None:
    class _FakeDuration:
        def __init__(self, sec: float) -> None:
            self._sec = sec

        def to_sec(self) -> float:
            return self._sec

        def to_msec(self) -> int:
            return int(round(self._sec * 1000.0))

    class _FakeState:
        def __init__(self, t_s: float) -> None:
            self.time = _FakeDuration(t_s)
            self.q = np.zeros(7)
            self.dq = np.zeros(7)
            self.tau_J = np.zeros(7)
            self.dtau_J = np.zeros(7)
            self.tau_ext_hat_filtered = np.zeros(7)
            self.O_T_EE = np.eye(4).ravel(order="F")
            self.m_ee = 0.0
            self.m_load = 0.0
            self.m_total = 0.0
            self.control_command_success_rate = 1.0
            self.robot_mode = 2
            self.tau_J_d = np.zeros(7)

    class _FakeTorques:
        def __init__(self, val: float) -> None:
            self.tau_J = np.full(7, val)

    rec = TorqueRunRecorder()
    for k in range(25):
        t_s = k * 0.001
        rec.set_reference(q_ref=np.full(7, 0.1 * k), dq_ref=np.zeros(7), tau_ff=np.zeros(7))
        rec.on_step(_FakeState(t_s), _FakeDuration(0.001), _FakeDuration(t_s), _FakeDuration(t_s), _FakeTorques(0.5))

    run = rec.to_run_data(meta={"profile": "bare", "backend": "franky"})
    out = save_run(tmp_path / "run_01", run)
    assert is_run_dir(out)
    loaded = load_run(out)
    assert loaded.meta["schema_version"] == SCHEMA_VERSION
    assert loaded.num_samples == 25
    assert np.allclose(loaded.arrays["tau_cmd"], 0.5)


def test_step_latency_estimator() -> None:
    _, tau_cmd = build_resting_torque_step_profile(joint_index=3, step_torque_nm=3.0, baseline_s=0.1, step_duration_s=0.05)
    dq = np.zeros_like(tau_cmd)
    # Simulate exact L = 2 sample delay: edge is at k=100, motion starts at k=103
    dq[103:, 3] = np.linspace(0.01, 0.2, len(dq) - 103)
    delay, joint = estimate_step_latency(tau_cmd, dq, noisy=True)
    assert delay == 2
    assert joint == 3


def test_cli_and_catalogs() -> None:
    assert set(FRICTION_MODELS) == {"M0", "M1", "M2", "M3", "M4", "M5"}
    lo, hi = get_joint_limits("panda")
    assert np.all(lo < hi)
    parser = build_parser()
    ns = parser.parse_args(["doctor", "--host", "172.16.1.2"])
    assert ns.command == "doctor"
    assert ns.host == "172.16.1.2"
