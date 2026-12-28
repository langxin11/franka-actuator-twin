"""End-to-end M2 offline calibration pipeline tests (`sim2sim --suite m2` & `calibrate`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from franka_twin.cli import main
from franka_twin.ident.pipeline import run_offline_calibration
from franka_twin.sim.synthetic import generate_m2_calibration_session


def test_m2_end_to_end_calibration_and_no_torch(tmp_path: Path) -> None:
    session_dir = tmp_path / "session"
    out_dir = tmp_path / "cal_out"
    generate_m2_calibration_session(session_dir, delay_steps=2, true_friction_model="M3", seed=42)

    report = run_offline_calibration(
        session_dir,
        out_dir,
        models=("M0", "M1", "M2", "M3", "M4"),
        no_neural=True,
        full_inertia=True,
        generate_plots=False,
    )
    assert "torch" not in sys.modules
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

    assert (out_dir / "calibration_report.json").is_file()
    params_path = out_dir / "calibrated_params.json"
    assert params_path.is_file()
    params = json.loads(params_path.read_text(encoding="utf-8"))
    assert params["delay_steps"] == 2
    assert params["friction_model"] == winner
    assert params["payload"]["inertia_source"] == "full_dynamic"
    assert len(params["armature"]) == 7
    assert report["armature_source"] == "synthetic_ground_truth_prior"

    # CLI calibrate invocation on the same session
    cli_out = tmp_path / "cli_cal"
    assert (
        main(
            [
                "calibrate",
                "--session",
                str(session_dir),
                "--output",
                str(cli_out),
                "--no-neural",
                "--full-inertia",
                "--no-plot",
            ]
        )
        == 0
    )
    assert (cli_out / "calibrated_params.json").is_file()


def test_phase2_audit_regressions() -> None:
    import numpy as np

    from franka_twin.core import RunData, load_profile
    from franka_twin.ident import estimate_momentum_latency
    from franka_twin.sim import (
        ActuatorPlant,
        JointImpedanceConfig,
        PlantConfig,
        RigidBodyModel,
        evaluate_l3_closed_loop,
        generate_fourier_run,
    )

    repo_root = Path(__file__).resolve().parents[1]
    bare = load_profile(repo_root / "configs" / "bare.yaml")
    rb = RigidBodyModel("panda")

    # 1. String "false" for reference_active must NOT pass L3 gate
    fourier = generate_fourier_run(bare, delay_steps=2, duration_s=1.0, seed=9)
    bad_ref = RunData(meta={**fourier.meta, "reference_active": "false"}, segments=fourier.segments, arrays=fourier.arrays)
    l3 = evaluate_l3_closed_loop(bad_ref, PlantConfig(delay_steps=2), JointImpedanceConfig(10.0, 1.0))
    assert not l3.scorable

    # 2. Overlapping usable=False sub-interval must exclude samples inside a wider usable=True segment
    wide_with_hole = RunData(
        meta=dict(fourier.meta),
        segments=[
            {"id": 1, "role": "fourier", "start": 0, "end": fourier.num_samples, "usable": True},
            {"id": 2, "role": "bad", "start": 50, "end": fourier.num_samples - 50, "usable": False},
        ],
        arrays=fourier.arrays,
    )
    mom = estimate_momentum_latency(wide_with_hole, rb, max_lag=5, window_steps=10)
    assert mom.best_lag is None and mom.is_ambiguous is True

    # 3. Shallow non-excluded contact penetration (<= 0.0 m) triggers contact_detected
    p = ActuatorPlant(PlantConfig(friction_model="M3"))
    q0 = p.q_raw
    q1 = np.array([0.66, 1.72, 0.255, -2.4, -2.64, 3.69, -2.52])
    for _ in range(48):
        q = 0.5 * (q0 + q1)
        _, pairs = p.true_rb.check_self_collision(q)
        if any(d < -0.00005 for _, _, d in pairs):
            q1 = q
        else:
            q0 = q
    p.reset(q)
    assert p.contact_detected is True
    assert p.last_friction_valid is False
