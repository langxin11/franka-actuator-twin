"""One offline run per suite, checking the reports actually written by the CLI."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from franka_twin.sim.synthetic import generate_m2_calibration_session

pytestmark = pytest.mark.slow


def run_cli(*args: str, without: tuple[str, ...] = ()) -> None:
    # Isolate optional imports from doctor, camera tests and pytest plugins.
    code = """
import sys
from franka_twin.cli import main

result = main(sys.argv[2:])
unexpected = set(sys.argv[1].split()) & sys.modules.keys()
if unexpected:
    raise RuntimeError(f"Unexpected optional imports: {unexpected}")
raise SystemExit(result)
"""
    subprocess.run([sys.executable, "-c", code, " ".join(without), *args], check=True)


def test_latency_experiment(tmp_path: Path) -> None:
    sentinel = tmp_path / "_fault_tmp" / "keep_me.txt"
    sentinel.parent.mkdir()
    sentinel.write_text("do not delete", encoding="utf-8")
    run_cli("sim2sim", "--suite", "m1", "--output", str(tmp_path), "--delay", "2", "--no-plot")
    assert sentinel.read_text(encoding="utf-8") == "do not delete"
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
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


def test_calibration(tmp_path: Path) -> None:
    session_dir = tmp_path / "session"
    out_dir = tmp_path / "cal_out"
    generate_m2_calibration_session(session_dir, delay_steps=2, true_friction_model="M3", seed=42)
    run_cli(
        "calibrate",
        "--session",
        str(session_dir),
        "--output",
        str(out_dir),
        "--models",
        "M0",
        "M1",
        "M2",
        "M3",
        "M4",
        "--no-neural",
        "--full-inertia",
        "--no-plot",
        without=("torch",),
    )
    report = json.loads((out_dir / "calibration_report.json").read_text(encoding="utf-8"))
    assert report["delay_steps"] == 2
    assert report["latency"]["momentum_20tick"]["best_lag"] == 2
    assert report["payload"]["inertia_source"] == "full_dynamic"
    assert report["payload"]["dynamic_inertia_accepted"] is True
    assert abs(report["payload"]["mass_kg"] - 0.757501) < 0.005
    assert report["payload"]["heldout_gravity_rms_nm"] < 0.05
    assert report["inertia_excitability"]["sigma_min_gain"] > 2.0

    winner = report["selected_model"]
    assert winner in ("M3", "M4")
    l1_m0 = report["test_final"]["M0"]["l1"]["rmse_nm"]["all_7"]
    l1_win = report["test_final"][winner]["l1"]["rmse_nm"]["all_7"]
    assert l1_win < 0.08 * l1_m0
    assert l1_win < 0.02
    assert report["test_final"][winner]["l3"]["scorable"] is True

    params_path = out_dir / "calibrated_params.json"
    assert params_path.is_file()
    params = json.loads(params_path.read_text(encoding="utf-8"))
    assert params["delay_steps"] == 2
    assert params["friction_model"] == winner
    assert params["payload"]["inertia_source"] == "full_dynamic"
    assert len(params["armature"]) == 7
    assert report["armature_source"] == "synthetic_ground_truth_prior"


def test_handeye_experiment(tmp_path: Path) -> None:
    run_cli(
        "sim2sim",
        "--suite",
        "m3",
        "--output",
        str(tmp_path),
        "--no-plot",
        without=("cv2", "pyrealsense2"),
    )
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["observability"]["rank"] == 5
    assert summary["observability"]["observable_mask"] == [
        False,
        True,
        True,
        True,
        True,
        True,
        False,
    ]
    assert summary["clean_ba"]["max_j2_j6_error_rad"] < 1e-8
    assert (
        summary["modes"]["fusion"]["reprojection_rms_px"]
        < summary["modes"]["none"]["reprojection_rms_px"]
    )
    assert summary["modes"]["fusion"]["gravity_rms_nm"] < summary["modes"]["none"]["gravity_rms_nm"]
