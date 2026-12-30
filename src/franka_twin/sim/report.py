"""Offline evaluation and Markdown summaries of Run v2 calibration results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from franka_twin.core.run import RunData, check_run_continuity, load_run
from franka_twin.robot.safety import get_joint_limits
from franka_twin.sim.controllers import JointImpedanceConfig
from franka_twin.sim.eval import evaluate_model_suite
from franka_twin.sim.plant import PlantConfig, plant_config_from_params


def _controller_from_run_meta(run: RunData, robot_model: str) -> JointImpedanceConfig | None:
    if run.meta.get("reference_active") is not True:
        return None
    if "stiffness" not in run.meta or "damping" not in run.meta:
        return None
    kp = np.asarray(run.meta["stiffness"], dtype=np.float64)
    kd = np.asarray(run.meta["damping"], dtype=np.float64)
    lower, upper = get_joint_limits(robot_model)  # type: ignore[arg-type]
    raw_delta = run.meta.get("max_delta_tau")
    max_delta_tau = 10.0 if raw_delta is None else float(raw_delta)
    fric = run.meta.get("friction")
    return JointImpedanceConfig(
        stiffness=kp,
        damping=kd,
        lower_joint_limits=lower,
        upper_joint_limits=upper,
        compensate_coriolis=bool(run.meta.get("compensate_coriolis", False)),
        max_delta_tau=max_delta_tau,
        friction_comp=fric if isinstance(fric, dict) else None,
    )


def _serialize_eval_entry(entry: dict[str, Any]) -> dict[str, Any]:
    l1 = entry["l1"]
    l2 = entry["l2"]
    l3 = entry["l3"]
    return {
        "l1": {
            "rmse_nm": l1.rmse_nm,
            "valid_windows": l1.valid_windows,
            "total_windows": l1.total_windows,
            "excluded_fraction": l1.excluded_fraction,
        },
        "l2": {
            "horizons": l2.horizons,
            "contiguous_block_count": getattr(l2, "contiguous_block_count", 0),
            "eligible_block_count": getattr(l2, "eligible_block_count", 0),
            "window_mae_deg": l2.window_mae_deg,
            "full_valid_duration_s": l2.full_valid_duration_s,
            "full_failure_reason": l2.full_failure_reason,
        },
        "l3": {
            "scorable": l3.scorable,
            "reason": l3.reason,
            "completion_rate": l3.completion_rate,
            "q_rmse_deg": l3.q_rmse_deg,
            "dq_rmse_rad_s": l3.dq_rmse_rad_s,
            "tau_cmd_rmse_nm": l3.tau_cmd_rmse_nm,
            "flange_rmse_mm": l3.flange_rmse_mm,
            "tcp_rmse_mm": l3.tcp_rmse_mm,
            "rotation_rms_deg": l3.rotation_rms_deg,
            "rotation_peak_deg": l3.rotation_peak_deg,
        },
    }


def evaluate_run_against_params(
    run_dir: str | Path,
    params_path: str | Path,
    output_dir: str | Path,
    *,
    generate_plots: bool = False,
    verify_reference: bool = False,
) -> dict[str, Any]:
    """Replay a Run against zero-delay bare-arm M0 and a saved calibration."""
    from franka_twin.robot.ref_sync import align_and_verify_reference

    run = load_run(run_dir, strict=True)
    params = json.loads(Path(params_path).read_text(encoding="utf-8"))
    if not isinstance(params, dict):
        raise ValueError("Expected a calibrated_params.json object")
    calibrated = plant_config_from_params(params)
    robot = calibrated.robot_model
    if run.meta.get("robot_model", robot) != robot:
        raise ValueError("Run and calibration robot_model mismatch")

    sync_info: dict[str, Any] | None = None
    if verify_reference and not run.meta.get("reference_sync_verified", False):
        run, sync_report = align_and_verify_reference(run, default_max_delta_tau=1.0)
        sync_info = sync_report.to_dict()
    elif isinstance(run.meta.get("reference_sync"), dict):
        sync_info = dict(run.meta["reference_sync"])

    configs = {
        "Nominal": PlantConfig(robot_model=robot, friction_model="M0", delay_steps=0),
        "Calibrated": calibrated,
    }
    overlays: dict[str, np.ndarray] = {}
    suite = evaluate_model_suite(
        run,
        configs,
        controller_config=_controller_from_run_meta(run, robot),
        l3_overlays=overlays if generate_plots else None,
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    figures = []
    if generate_plots:
        from franka_twin.sim.plotting import plot_m2_friction_and_l1_l2_l3

        figures = plot_m2_friction_and_l1_l2_l3(
            run, suite, "Calibrated", overlays, out_base=out / "figures" / "evaluation"
        )

    clock = check_run_continuity(run.arrays)
    t = run.arrays["t_abs"]
    coverage = {
        "num_samples": run.num_samples,
        "duration_s": float(t[-1] - t[0]),
        "continuity_ok": clock.is_contiguous_1khz,
        "gap_count": max(0, len(clock.contiguous_blocks) - 1),
        "longest_block_s": max(
            (float(t[end - 1] - t[start]) for start, end in clock.contiguous_blocks),
            default=0.0,
        ),
        "q_min_rad": run.arrays["q"].min(axis=0).tolist(),
        "q_max_rad": run.arrays["q"].max(axis=0).tolist(),
        "dq_min_rad_s": run.arrays["dq"].min(axis=0).tolist(),
        "dq_max_rad_s": run.arrays["dq"].max(axis=0).tolist(),
    }
    warnings = [*params.get("warnings", []), *clock.issues]
    if sync_info is not None and not sync_info.get("verified", False):
        warnings.append(f"Reference sync failed: {sync_info.get('reason', 'unverified')}")
    if run.meta.get("split") == "training":
        warnings.append(
            "Run is labeled training. Verify independence before treating it as held out."
        )
    models = {name: _serialize_eval_entry(entry) for name, entry in suite.items()}
    for name, scores in models.items():
        l2 = scores["l2"]
        l2["horizons"] = {str(k): v for k, v in l2["horizons"].items()}
        if scores["l1"]["rmse_nm"] is None:
            warnings.append(f"{name} has no valid L1 windows.")
        if l2["horizons"]["1000"]["endpoint_mae_deg"] is None:
            warnings.append(f"{name} lacks a complete set of one-second L2 windows.")
        if l2["full_failure_reason"]:
            warnings.append(f"{name} L2 rollout — {l2['full_failure_reason']}")
        if not scores["l3"]["scorable"]:
            warnings.append(f"{name} L3 unavailable — {scores['l3']['reason']}")
    report: dict[str, Any] = {
        "run_dir": str(run_dir),
        "params_path": str(params_path),
        "robot_model": robot,
        "friction_model": calibrated.friction_model,
        "delay_steps": calibrated.delay_steps,
        "command_lpf_cutoff_hz": calibrated.command_lpf_cutoff_hz,
        "payload_mass_kg": calibrated.payload.mass_kg if calibrated.payload else 0.0,
        "reference_sync_verified": bool(run.meta.get("reference_sync_verified", False)),
        "coverage": coverage,
        "models": models,
        "warnings": warnings,
        "figures": figures,
    }
    if sync_info is not None:
        report["reference_sync"] = sync_info
    (out / "eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    (out / "report.md").write_text(render_eval_report_md(report), encoding="utf-8")
    return report


def _number(value: float | None) -> str:
    return "—" if value is None or not np.isfinite(value) else f"{value:.5g}"


def score_cells(scores: dict[str, Any], group: str = "all_7") -> list[str]:
    """L1 torque RMSE, three L2 endpoint MAEs and L3 position RMSE for one group."""
    horizons = scores.get("l2", {}).get("horizons", {})
    metrics = [scores.get("l1", {}).get("rmse_nm")]
    for ms in (100, 500, 1000):
        horizon = horizons.get(ms, horizons.get(str(ms), {}))
        metrics.append(horizon.get("endpoint_mae_deg"))
    metrics.append(scores.get("l3", {}).get("q_rmse_deg"))
    return [_number((metric or {}).get(group)) for metric in metrics]


def _score_table(models: dict[str, Any], *, grouped: bool) -> list[str]:
    groups = {"j1_j4": "J1–J4", "j5_j7": "J5–J7", "all_7": "All-7"}
    if not grouped:
        groups = {"all_7": "All-7"}
    lines = [
        "| Model | Joints | L1 RMSE (N·m) | L2 100 ms (°) | L2 500 ms (°) | L2 1 s (°) | L3 RMSE (°) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in groups.items():
        for name, scores in models.items():
            cells = [name, label, *score_cells(scores, key)]
            lines.append("| " + " | ".join(cells) + " |")
    return lines


def _joint_l1_table(models: dict[str, Any]) -> list[str]:
    lines = [
        "| Model | J1 | J2 | J3 | J4 | J5 | J6 | J7 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("Nominal", "Calibrated"):
        rmse = models.get(name, {}).get("l1", {}).get("rmse_nm") or {}
        values = rmse.get("per_joint") or [None] * 7
        lines.append(f"| {name} | " + " | ".join(map(_number, values)) + " |")
    return lines


def _footer(warnings: list[str], figures: list[str]) -> list[str]:
    lines = ["", "## Warnings", ""]
    lines.extend([f"- {msg}" for msg in warnings] or ["No warnings."])
    lines.extend(["", "## Figures", ""])
    lines.extend([f"- `{path}`" for path in figures] or ["No figures generated."])
    return lines


_SCORE_NOTE = "L1 measures torque, L2 reports endpoint MAE and L3 measures joint position. A dash means unavailable."


def render_eval_report_md(eval_report: dict[str, Any]) -> str:
    """Summarize grouped replay scores and measured joint ranges."""
    r = eval_report
    c = r["coverage"]
    lines = [
        "# Evaluation report",
        "",
        f"- Run `{r['run_dir']}` ({r['robot_model']})",
        f"- Parameters `{r['params_path']}`",
        "- Nominal · bare-arm M0, zero delay",
        f"- Calibrated · {r['friction_model']}, {r['delay_steps']} ticks, "
        f"{_number(r['payload_mass_kg'])} kg payload",
        "",
        "## Model comparison",
        "",
        _SCORE_NOTE,
        "",
        *_score_table(r["models"], grouped=True),
        "",
        "### Per-joint L1 RMSE (N·m)",
        "",
        *_joint_l1_table(r["models"]),
        "",
        "## Excitation coverage",
        "",
        f"{c['num_samples']} samples over {_number(c['duration_s'])} s · "
        f"1 kHz continuity {'OK' if c['continuity_ok'] else 'failed'} · "
        f"gaps {c.get('gap_count', '—')} · longest block {_number(c.get('longest_block_s'))} s",
        "",
    ]
    for name, scores in r["models"].items():
        l2 = scores.get("l2", {})
        if "eligible_block_count" in l2:
            lines.append(
                f"- {name} L2 · {l2['eligible_block_count']} of {l2['contiguous_block_count']} "
                "blocks eligible for 1 s windows"
            )
    lines.extend(
        [
            "",
            "| Joint | q min (rad) | q max (rad) | dq min (rad/s) | dq max (rad/s) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for j in range(7):
        cells = [
            _number(c[k][j]) for k in ("q_min_rad", "q_max_rad", "dq_min_rad_s", "dq_max_rad_s")
        ]
        lines.append(f"| J{j + 1} | " + " | ".join(cells) + " |")
    if isinstance(r.get("reference_sync"), dict):
        rs = r["reference_sync"]
        lines.extend(
            [
                "",
                "## Reference sync",
                "",
                f"- Status · {'verified' if rs.get('verified') else 'unverified'} "
                f"({rs.get('reason', '—')})",
            ]
        )
    lines.extend(_footer(r.get("warnings", []), r.get("figures", [])))
    return "\n".join(lines) + "\n"


def render_calibration_report_md(cal_report: dict[str, Any]) -> str:
    """Render either an in-memory calibration report or its saved JSON representation."""
    r = cal_report
    warnings = list(r.get("warnings", []))
    lines = [
        "# Calibration report",
        "",
        f"- Session `{r.get('session_dir', '—')}` ({r.get('robot_model', '—')})",
        f"- Selected model **{r.get('selected_model', '—')}** on `val_select`",
        f"- Applied delay {_number(r.get('delay_steps'))} ticks at 1 kHz",
        "",
        "## Latency",
        "",
    ]
    for method, result in r.get("latency", {}).items():
        lag = result.get(
            "delay_steps",
            result.get("best_lag", result.get("recommended_delay_steps")),
        )
        detail = f"{_number(lag)} ticks"
        if "valid_count" in result and "total_count" in result:
            detail += f" ({result['valid_count']}/{result['total_count']} valid)"
        if result.get("is_ambiguous"):
            detail += " (ambiguous)"
        if result.get("error"):
            detail = result["error"]
        lines.append(f"- `{method}` · {detail}")
        warnings.extend(result.get("warnings", []))
    lines.extend(["", "## Payload", ""])
    payload = r.get("payload")
    if payload:
        com = ", ".join(_number(x) for x in payload.get("com_flange_m", []))
        lines.extend(
            [
                f"- Mass {_number(payload.get('mass_kg'))} kg · flange COM ({com}) m",
                f"- Inertia source `{payload.get('inertia_source', 'unknown')}`",
                f"- Held-out gravity RMS {_number(payload.get('heldout_gravity_rms_nm'))} N·m",
            ]
        )
        if payload.get("static_accepted") is False:
            lines.append("- Static fit rejected. Replay uses the bare arm.")
        if payload.get("dynamic_inertia_reason"):
            lines.append(f"- Dynamic fit · {payload['dynamic_inertia_reason']}")
        inertia = r.get("inertia_excitability", {})
        if inertia.get("dynamic_heldout_rmse_nm") is not None:
            lines.append(
                f"- Held-out dynamic RMSE {_number(inertia['dynamic_heldout_rmse_nm'])} N·m "
                f"(prior {_number(inertia.get('prior_heldout_rmse_nm'))} N·m)"
            )
        warnings.extend(payload.get("warnings", []))
    else:
        lines.append("Bare-arm model. No payload fit available.")

    lines.extend(["", "## Model comparison", "", _SCORE_NOTE])
    for split in ("val_select", "test_final"):
        scores = r.get(split, {})
        lines.extend(["", f"### {split}", "", *_score_table(scores, grouped=False)])
    if "M5" in r.get("friction_train_rmse_nm", {}) and "M5" not in r.get("test_final", {}):
        lines.extend(["", "M5 was fitted, but this report has no `test_final` scores for M5."])
    lines.extend(_footer(warnings, r.get("figures", [])))
    return "\n".join(lines) + "\n"
