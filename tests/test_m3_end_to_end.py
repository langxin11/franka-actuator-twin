"""End-to-end M3 offline hand-eye & joint-offset CLI tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from franka_twin.cli import main
from franka_twin.sim import run_m3_offline_experiment


def test_m3_offline_experiment_and_cli(tmp_path: Path) -> None:
    out_dir = tmp_path / "m3_out"
    summary = run_m3_offline_experiment(out_dir, seed=42, generate_plots=False)
    assert "cv2" not in sys.modules
    assert "pyrealsense2" not in sys.modules
    assert summary["observability"]["rank"] == 5
    assert summary["observability"]["observable_mask"] == [False, True, True, True, True, True, False]
    assert summary["clean_ba"]["max_j2_j6_error_rad"] < 1e-8
    assert summary["modes"]["fusion"]["reprojection_rms_px"] < summary["modes"]["none"]["reprojection_rms_px"]
    assert summary["modes"]["fusion"]["gravity_rms_nm"] < summary["modes"]["none"]["gravity_rms_nm"]

    cli_dir = tmp_path / "m3_cli"
    assert main(["sim2sim", "--suite", "m3", "--output", str(cli_dir), "--no-plot"]) == 0
    data = json.loads((cli_dir / "summary.json").read_text(encoding="utf-8"))
    assert data["observability"]["rank"] == 5
