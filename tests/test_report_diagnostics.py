"""Offline Run v2 evaluation diagnostics."""

import json

import pytest

from franka_twin.core import load_profile, save_run
from franka_twin.core.run import RunData
from franka_twin.sim import generate_fourier_run
from franka_twin.sim.report import (
    _controller_from_run_meta,
    evaluate_run_against_params,
    render_eval_report_md,
)


def test_report_multi_block_coverage_and_joint_scores(tmp_path):
    run = generate_fourier_run(load_profile("configs/bare.yaml"), duration_s=1.2, amplitude=0.01)
    a = run.arrays
    a["dt"][150] += 0.002
    a["t_abs"][150:] += 0.002
    a["t_robot_ms"][150:] += 2
    params = tmp_path / "params.json"
    params.write_text(
        json.dumps(
            {
                "delay_steps": 2,
                "payload": None,
                "joint_offset_rad": [0.0] * 7,
                "friction_model": "M0",
                "friction_params": {},
            }
        )
    )
    evaluate_run_against_params(save_run(tmp_path / "run", run), params, tmp_path)
    report = json.loads((tmp_path / "eval_report.json").read_text())
    assert report["coverage"]["gap_count"] == 1
    assert report["coverage"]["longest_block_s"] == pytest.approx(1.05)
    md = (tmp_path / "report.md").read_text()
    assert "gaps 1 · longest block 1.05 s" in md
    assert "Per-joint L1 RMSE (N·m)" in md
    assert "| J1 | J2 | J3 | J4 | J5 | J6 | J7 |" in md
    for name in ("Nominal", "Calibrated"):
        scores = report["models"][name]
        assert scores["l2"]["contiguous_block_count"] == 2
        assert scores["l2"]["eligible_block_count"] == 1
        assert f"{name} L2 · 1 of 2 blocks eligible" in md
        joints = scores["l1"]["rmse_nm"]["per_joint"]
        assert f"| {name} | " + " | ".join(f"{x:.5g}" for x in joints) + " |" in md

    report["models"]["Nominal"]["l1"]["rmse_nm"] = None
    assert "| Nominal |" + " — |" * 7 in render_eval_report_md(report)


def test_replay_uses_recorded_limit_and_preserves_default():
    run = RunData(meta={"reference_active": True, "stiffness": [1.0] * 7, "damping": [1.0] * 7})
    assert _controller_from_run_meta(run, "panda").max_delta_tau == 10.0
    run.meta["max_delta_tau"] = 0.75
    assert _controller_from_run_meta(run, "panda").max_delta_tau == 0.75


def test_calibration_markdown_formats_steps_multi_summary():
    from franka_twin.sim.report import render_calibration_report_md

    md = render_calibration_report_md(
        {
            "session_dir": "outputs/demo",
            "robot_model": "panda",
            "selected_model": "M2",
            "delay_steps": 3,
            "latency": {
                "steps_multi": {
                    "recommended_delay_steps": 3,
                    "valid_count": 14,
                    "total_count": 14,
                },
                "step": {"delay_steps": 3, "valid_count": 14, "total_count": 14},
            },
            "val_select": {},
            "test_final": {},
            "warnings": [],
            "figures": [],
        }
    )
    assert "`steps_multi` · 3 ticks (14/14 valid)" in md
    assert "— ticks" not in md
