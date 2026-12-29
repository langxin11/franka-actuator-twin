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
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("directory", ["src/franka_twin", "examples", "experiments"])
def test_no_forbidden_native_motions(directory: str) -> None:
    src_root = REPO_ROOT / directory
    for py_file in src_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("franky")
            ):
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


@pytest.mark.integration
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
    fourier_run = generate_fourier_run(
        bare, delay_steps=2, duration_s=6.0, friction_model="M1", seed=11
    )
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


def test_cli_rejects_non_loopback_sim_hosts() -> None:
    assert main(["doctor", "--sim", "--host", "172.16.1.2"]) == 2
    assert main(["collect", "--sim", "--host", "172.16.1.2"]) == 2


@pytest.mark.integration
def test_tool_trajectory_preflight() -> None:
    assert main(["collect", "--profile", str(REPO_ROOT / "configs" / "dm4310_d435i.yaml")]) == 0
