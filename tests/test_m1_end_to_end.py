"""End-to-end M1 + M2-foundation offline tests, AST safety checks, and CLI gates."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from franka_twin.cli import main
from franka_twin.core import load_profile, load_run, save_run
from franka_twin.ident import (
    estimate_chirp_frf_latency,
    estimate_momentum_latency,
    estimate_step_latency_detailed,
)
from franka_twin.robot.safety import FORBIDDEN_NATIVE_MOTIONS
from franka_twin.sim import (
    RigidBodyModel,
    generate_chirp_run,
    generate_fourier_run,
    generate_step_run,
    run_m1_offline_experiment,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_no_forbidden_native_motions_anywhere_in_package() -> None:
    src_root = REPO_ROOT / "src" / "franka_twin"
    for py_file in src_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("franky"):
                imported = {alias.name for alias in node.names}
                overlap = imported & FORBIDDEN_NATIVE_MOTIONS
                assert not overlap, f"{py_file} imports forbidden native motions: {overlap}"
            elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_NATIVE_MOTIONS:
                raise AssertionError(f"{py_file} accesses forbidden attribute {node.attr}")
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value in FORBIDDEN_NATIVE_MOTIONS
            ):
                raise AssertionError(
                    f"{py_file} dynamically accesses forbidden motion {node.args[1].value!r}"
                )


def test_synthetic_step_fourier_chirp_roundtrip(tmp_path: Path) -> None:
    bare = load_profile(REPO_ROOT / "configs" / "bare.yaml")
    rb = RigidBodyModel("panda")

    # Step save -> strict reload -> exact recovery
    step_run = generate_step_run(
        bare,
        joint_index=3,
        step_torque_nm=3.0,
        delay_steps=3,
        friction_model="M0",
        max_delta_tau=10.0,
        noise_std_dq=3e-4,
        seed=1,
    )
    step_dir = save_run(tmp_path / "step_run", step_run)
    loaded_step = load_run(step_dir, strict=True)
    step_res = estimate_step_latency_detailed(
        loaded_step.arrays["tau_cmd"],
        loaded_step.arrays["dq"],
        t_abs=loaded_step.arrays["t_abs"],
        dt=loaded_step.arrays["dt"],
        t_robot_ms=loaded_step.arrays["t_robot_ms"],
        expected_joint=3,
    )
    assert step_res.delay_steps == 3
    assert step_res.joint_index == 3

    # Momentum balance on 7-DOF Fourier run from ActuatorPlant
    fourier_run = generate_fourier_run(bare, delay_steps=2, duration_s=6.0, friction_model="M1", seed=11)
    mom_res = estimate_momentum_latency(fourier_run, rb, max_lag=8)
    assert mom_res.best_lag == 2
    assert not mom_res.is_ambiguous

    # Chirp FRF on single-axis J4 log-chirp run from ActuatorPlant
    chirp_run = generate_chirp_run(
        bare, joint_index=3, delay_steps=2, duration_s=10.0, amplitude_nm=4.0, seed=5
    )
    chirp_res = estimate_chirp_frf_latency(
        chirp_run.arrays["tau_cmd"],
        chirp_run.arrays["dq"],
        joint_index=3,
        f_min_hz=2.0,
        f_max_hz=22.0,
        nperseg=2048,
    )
    assert chirp_res.delay_steps == 2


def test_cli_offline_safety_gates(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "franky-control" in out

    # Non-loopback host in --sim mode must be rejected
    assert main(["doctor", "--sim", "--host", "172.16.1.2"]) == 2
    assert main(["collect", "--sim", "--host", "172.16.1.2"]) == 2

    # Real hardware doctor without explicit collision approval must be refused
    assert main(["doctor", "--host", "172.16.1.2"]) == 2

    # Offline dry-run collect succeeds cleanly without contacting any robot
    assert main(["collect", "--profile", str(REPO_ROOT / "configs" / "bare.yaml")]) == 0
    assert main(["collect", "--profile", str(REPO_ROOT / "configs" / "dm4310_d435i.yaml")]) == 0


def test_offline_experiment_runner_and_cli(tmp_path: Path) -> None:
    exp_dir = tmp_path / "exp"
    summary = run_m1_offline_experiment(exp_dir, delay_steps=2, seed=42, save_runs=True, generate_plots=False)
    assert summary["step_7axis"]["consensus_delay_steps"] == 2
    assert summary["step_7axis"]["valid_count"] == 14
    assert summary["step_lag_sweep"]["exact_matches"] == 11
    assert summary["momentum_clean"]["best_lag"] == 2
    assert not summary["momentum_clean"]["is_ambiguous"]
    # Single-step (1 ms) momentum balance amplifies 5e-4 rad/s velocity noise by 1/dt and
    # must explicitly flag the resulting flat curve as ambiguous rather than guessing confidently.
    assert summary["momentum_noisy"]["is_ambiguous"] is True
    assert summary["chirp_clean"]["delay_steps"] == 2
    assert summary["chirp_noisy"]["delay_steps"] == 2
    assert all(summary["fault_rejections"].values())
    assert (exp_dir / "summary.json").is_file()

    cli_dir = tmp_path / "cli_exp"
    assert main(["sim2sim", "--output", str(cli_dir), "--delay", "2", "--no-plot", "--no-save-runs"]) == 0
    assert (cli_dir / "summary.json").is_file()


def test_audit_regressions_segments_complete_capture_and_tempdir(tmp_path: Path) -> None:
    import franky

    from franka_twin.core import RunData
    from franka_twin.robot import TorqueRunRecorder

    # 1. Momentum balance must respect segment usable=False flags
    bare = load_profile(REPO_ROOT / "configs" / "bare.yaml")
    rb = RigidBodyModel("panda")
    fourier_run = generate_fourier_run(bare, delay_steps=2, duration_s=4.0, friction_model="M1", seed=3)
    unusable_run = RunData(
        meta=dict(fourier_run.meta),
        segments=[{"id": 1, "role": "fourier", "start": 0, "end": fourier_run.num_samples, "usable": False}],
        arrays=fourier_run.arrays,
    )
    mom_res = estimate_momentum_latency(unusable_run, rb, max_lag=6)
    assert mom_res.best_lag is None
    assert mom_res.is_ambiguous is True

    # 2. require_complete=True must reject missing initial first tick
    class _St:
        def __init__(self, k: int) -> None:
            self.time = franky.Duration(k)
            self.q = [0.0] * 7
            self.dq = [0.0] * 7
            self.tau_J = [0.0] * 7
            self.dtau_J = [0.0] * 7
            self.tau_ext_hat_filtered = [0.0] * 7
            self.O_T_EE = franky.Affine()
            self.m_ee = self.m_load = self.m_total = 0.0
            self.control_command_success_rate = 1.0
            self.robot_mode = franky.RobotMode.Move
            self.tau_J_d = [0.0] * 7

    class _Cmd:
        def __init__(self, finished: bool) -> None:
            self.tau_J = [0.0] * 7
            self.motion_finished = finished

    rec = TorqueRunRecorder()
    rec.on_step(_St(2), franky.Duration(1), franky.Duration(2), franky.Duration(2), _Cmd(False))
    rec.on_step(_St(3), franky.Duration(1), franky.Duration(3), franky.Duration(3), _Cmd(True))
    with pytest.raises(RuntimeError, match="first tick"):
        rec.to_run_data({}, require_complete=True)

    # 3. Pre-existing _fault_tmp directory inside output_dir must never be deleted
    out_dir = tmp_path / "safe_out"
    sentinel_dir = out_dir / "_fault_tmp"
    sentinel_dir.mkdir(parents=True)
    sentinel_file = sentinel_dir / "keep_me.txt"
    sentinel_file.write_text("do not delete", encoding="utf-8")
    run_m1_offline_experiment(out_dir, delay_steps=2, seed=42, save_runs=False, generate_plots=False)
    assert sentinel_file.read_text(encoding="utf-8") == "do not delete"
