"""End-to-end offline M2 calibration pipeline (`franka-twin calibrate`)."""

from __future__ import annotations

import json
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from franka_twin.core.run import RunData, is_run_dir, load_run
from franka_twin.ident.friction import (
    FrictionModelName,
    assert_disjoint_splits,
    build_friction_windows,
    fit_franky_symmetric_approximation,
    fit_friction_suite,
)
from franka_twin.ident.latency import (
    aggregate_step_latencies,
    estimate_chirp_frf_latency,
    estimate_momentum_latency,
    estimate_step_latency_detailed,
)
from franka_twin.ident.payload import (
    PayloadIdentificationResult,
    compute_inertia_regressor_metrics,
    identify_dynamic_inertia,
    identify_static_payload,
)
from franka_twin.sim.dynamics import RigidBodyModel
from franka_twin.sim.eval import evaluate_model_suite
from franka_twin.sim.plant import PlantConfig
from franka_twin.sim.report import (
    _controller_from_run_meta,
    _serialize_eval_entry,
    render_calibration_report_md,
)
from franka_twin.sim.synthetic import default_panda_armature


def _load_optional_run(path: Path) -> RunData | None:
    if is_run_dir(path):
        return load_run(path, strict=True)
    return None


def _load_run_group(root: Path, names: Sequence[str]) -> list[RunData]:
    runs = []
    for name in names:
        run = _load_optional_run(root / name)
        if run is not None:
            runs.append(run)
    return runs


def _command_cutoff(run: RunData) -> float | None:
    value = run.meta.get("command_lpf_cutoff_hz")
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError("Invalid command_lpf_cutoff_hz")
    cutoff = float(value)
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("command_lpf_cutoff_hz must be finite and positive")
    return cutoff


def _select_best_model(val_eval: dict[str, dict[str, Any]]) -> str:
    """Select the best model strictly on `val_select` (never peeking at `test_final`)."""

    def _key(name: str) -> tuple[int, float, float]:
        entry = val_eval[name]
        l1 = entry["l1"]
        l1_rms = float(l1["rmse_nm"]["all_7"]) if l1.get("rmse_nm") is not None else float("inf")
        h1000 = entry["l2"]["horizons"].get(1000, {})
        l2_complete = 0 if h1000.get("completed") == h1000.get("total") and h1000.get("total", 0) > 0 else 1
        l2_mae = float(h1000["endpoint_mae_deg"]["all_7"]) if h1000.get("endpoint_mae_deg") is not None else float("inf")
        return (l2_complete, l1_rms, l2_mae)

    return min(val_eval, key=_key)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _eval_dict_for_select(raw_suite: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        name: {
            "l1": {
                "rmse_nm": res["l1"].rmse_nm,
            },
            "l2": {
                "horizons": res["l2"].horizons,
            },
        }
        for name, res in raw_suite.items()
    }


def _detect_loaded_evidence(
    session: Path,
    train_runs: Sequence[RunData],
    loaded_dwells: RunData | None,
) -> list[str]:
    """Return concrete evidence that a calibration session was collected with a tool mounted."""
    reasons: list[str] = []
    if loaded_dwells is not None:
        reasons.append("loaded_dwells present")
    manifest_path = session / "campaign_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(manifest, dict) and manifest.get("load_state") == "loaded":
                reasons.append("campaign_manifest.json load_state='loaded'")
        except (OSError, ValueError):
            pass
    non_bare_profiles = sorted(
        {
            str(run.meta["profile"]).strip()
            for run in train_runs
            if isinstance(run.meta.get("profile"), str)
            and run.meta["profile"].strip().lower() not in ("", "bare", "panda", "fr3")
        }
    )
    if non_bare_profiles:
        reasons.append(f"non-bare profile={non_bare_profiles}")
    return reasons


def run_offline_calibration(
    session_dir: str | Path,
    output_dir: str | Path,
    *,
    models: Sequence[FrictionModelName] = ("M0", "M1", "M2", "M3", "M4", "M5"),
    no_neural: bool = True,
    full_inertia: bool = False,
    generate_plots: bool = True,
    delay_override: int | None = None,
    armature: np.ndarray | None = None,
    armature_mode: Literal["default", "zero", "iv"] = "default",
    estimate_bias: bool = False,
    robot_model: str = "panda",
) -> dict[str, Any]:
    """Run full offline M2 calibration: latency, payload (+6D inertia), M0-M5 friction & L1-L3."""
    session = Path(session_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Load required dynamic runs strictly and enforce split isolation
    train_runs = _load_run_group(session, ["03_fourier_train_slow", "04_fourier_train_fast"])
    if not train_runs:
        raise FileNotFoundError(f"No training Fourier runs found under {session}")
    val_run = _load_optional_run(session / "05_fourier_val_select")
    test_run = _load_optional_run(session / "06_fourier_test_final")
    if val_run is None or test_run is None:
        raise FileNotFoundError(f"Session {session} requires 05_fourier_val_select and 06_fourier_test_final")

    assert_disjoint_splits(train_runs, [val_run], [test_run])
    bare_rb = RigidBodyModel(robot_model)  # type: ignore[arg-type]

    # 2. Latency identification (multi-axis steps or single step_j4 + momentum + optional Chirp FRF)
    steps_dir = session / "steps"
    step_runs: dict[str, RunData] = {}
    if steps_dir.is_dir():
        for child in sorted(steps_dir.iterdir()):
            if is_run_dir(child):
                step_runs[child.name] = load_run(child, strict=True)
    step_run = _load_optional_run(session / "step_j4")
    chirp_run = _load_optional_run(session / "chirp_j4")
    cutoff = _command_cutoff(train_runs[0])

    def check_cutoffs(runs):
        for run in runs:
            if run is not None and _command_cutoff(run) != cutoff:
                raise ValueError("Inconsistent command_lpf_cutoff_hz across dynamic Runs")

    check_cutoffs([*train_runs[1:], val_run, test_run, *step_runs.values(), step_run, chirp_run])
    latency_info: dict[str, Any] = {}
    delay_steps = delay_override

    if step_runs:
        agg = aggregate_step_latencies(
            step_runs,
            allow_packet_drops=True,
            cutoff_hz=float(cutoff) if cutoff is not None else 100.0,
        )
        latency_info["steps_multi"] = agg
        if agg["recommended_delay_steps"] is not None:
            latency_info["step"] = {
                "delay_steps": agg["recommended_delay_steps"],
                "source": "multi_step_aggregate",
                "valid_count": agg["valid_count"],
                "total_count": agg["total_count"],
                "valid_delays": agg["valid_delays"],
            }
            if delay_steps is None:
                delay_steps = agg["recommended_delay_steps"]
    elif step_run is not None:
        step_res = estimate_step_latency_detailed(
            step_run.arrays["tau_cmd"],
            step_run.arrays["dq"],
            t_abs=step_run.arrays["t_abs"],
            dt=step_run.arrays["dt"],
            t_robot_ms=step_run.arrays.get("t_robot_ms"),
            expected_joint=step_run.meta.get("joint_index", 3),
            allow_packet_drops=True,
        )
        latency_info["step"] = {
            "delay_steps": step_res.delay_steps,
            "joint_index": step_res.joint_index,
            "edge_index": step_res.edge_index,
            "onset_index": step_res.onset_index,
            "warnings": list(step_res.warnings),
        }
        if delay_steps is None:
            delay_steps = step_res.delay_steps

    if chirp_run is not None:
        from franka_twin.core.run import check_run_continuity

        chirp_rep = check_run_continuity(chirp_run.arrays)
        if chirp_rep.is_contiguous_1khz:
            chirp_nperseg = 2048
        else:
            # Choose the largest power-of-2 window that yields >= 4 pooled Welch segments.
            chirp_nperseg = 512
            for cand in (2048, 1024, 512):
                hop = cand - (3 * cand // 4)
                segs = sum(
                    1 + (b - a - cand) // hop
                    for a, b in chirp_rep.contiguous_blocks
                    if b - a >= cand
                )
                if segs >= 4:
                    chirp_nperseg = cand
                    break
        try:
            chirp_res = estimate_chirp_frf_latency(
                chirp_run.arrays["tau_cmd"],
                chirp_run.arrays["dq"],
                joint_index=int(chirp_run.meta.get("joint_index", 3)),
                t_abs=chirp_run.arrays["t_abs"],
                dt_array=chirp_run.arrays["dt"],
                t_robot_ms=chirp_run.arrays.get("t_robot_ms"),
                f_min_hz=2.0,
                f_max_hz=22.0,
                nperseg=chirp_nperseg,
                allow_packet_drops=True,
            )
            latency_info["chirp_frf"] = {
                "delay_steps": chirp_res.delay_steps,
                "effective_delay_ms": chirp_res.effective_delay_s * 1000.0,
                "zoh_corrected_delay_ms": chirp_res.zoh_corrected_delay_s * 1000.0,
                "m_eff": chirp_res.m_eff,
                "b_eff": chirp_res.b_eff,
                "nperseg": chirp_nperseg,
                "warnings": list(chirp_res.warnings),
            }
            if delay_steps is None:
                delay_steps = chirp_res.delay_steps
        except ValueError as exc:
            if "Clock discontinuity" in str(exc) or delay_steps is None:
                raise
            latency_info["chirp_frf"] = {"error": str(exc), "nperseg": chirp_nperseg}

    # 3. Paired static payload (+ optional --full-inertia dynamic 6D inertia)
    bare_dwells = _load_optional_run(session / "bare_dwells")
    loaded_dwells = _load_optional_run(session / "loaded_dwells")
    payload_result: PayloadIdentificationResult | None = None
    inertia_metrics_compare: dict[str, Any] = {}
    if bare_dwells is not None and loaded_dwells is not None:
        payload_result = identify_static_payload(
            bare_dwells, loaded_dwells, bare_rb, train_count=8, allow_packet_drops=True
        )
        if full_inertia and payload_result.static_accepted:
            wrist_train = _load_optional_run(session / "inertia_wrist_train")
            wrist_val = _load_optional_run(session / "inertia_wrist_val")
            check_cutoffs([wrist_train, wrist_val])
            if wrist_train is not None and wrist_val is not None:
                prior_inertia_saved = payload_result.inertia_flange_3x3.copy()
                dyn_res = identify_dynamic_inertia(
                    [wrist_train],
                    [wrist_val],
                    payload_result,
                    robot_model=robot_model,  # type: ignore[arg-type]
                )
                payload_result = dyn_res.payload
                fourier_m = compute_inertia_regressor_metrics(train_runs, robot_model=robot_model)  # type: ignore[arg-type]
                wrist_m = compute_inertia_regressor_metrics([wrist_train], robot_model=robot_model)  # type: ignore[arg-type]
                inertia_metrics_compare = {
                    "fourier_sigma_min": fourier_m.sigma_min,
                    "fourier_cond": fourier_m.cond,
                    "wrist_sigma_min": wrist_m.sigma_min,
                    "wrist_cond": wrist_m.cond,
                    "sigma_min_gain": (
                        wrist_m.sigma_min / fourier_m.sigma_min
                        if fourier_m.sigma_min > 0
                        else None
                    ),
                    "dynamic_accepted": dyn_res.accepted,
                    "dynamic_reason": dyn_res.reason,
                    "dynamic_heldout_rmse_nm": dyn_res.heldout_rmse_nm,
                    "prior_heldout_rmse_nm": dyn_res.prior_heldout_rmse_nm,
                    "raw_principal_moments": dyn_res.raw_principal_moments,
                    "projected_floor_count": dyn_res.projected_floor_count,
                    "prior_inertia_3x3": prior_inertia_saved.tolist(),
                }

    phys_payload = (
        payload_result.to_payload_spec()
        if payload_result is not None and payload_result.static_accepted
        else None
    )
    pipeline_warnings: list[str] = []
    if phys_payload is None:
        loaded_reasons = _detect_loaded_evidence(session, train_runs, loaded_dwells)
        if payload_result is not None and not payload_result.static_accepted:
            pipeline_warnings.append(
                "UNMODELED PAYLOAD WARNING: Static payload fit was rejected "
                "(static_accepted=False); falling back to bare-arm model (payload=None). "
                "Gravity of any mounted tool will leak into J2/J4/J6 friction parameters."
            )
        elif loaded_reasons:
            missing_desc = (
                "bare_dwells missing"
                if (bare_dwells is None and loaded_dwells is not None)
                else "paired bare_dwells and loaded_dwells missing"
            )
            pipeline_warnings.append(
                f"UNMODELED PAYLOAD WARNING: Session appears loaded ({', '.join(loaded_reasons)}) "
                f"but no offline payload model is active ({missing_desc} -> payload=None). "
                "Unmodeled tool gravity will contaminate J2/J4/J6 friction (spurious asymmetric "
                "Coulomb bias) and inertia estimates. Collect bare_dwells for paired payload ID "
                "or calibrate on a bare-arm session."
            )
        if full_inertia and payload_result is None:
            pipeline_warnings.append(
                "Requested --full-inertia was skipped because paired bare_dwells and "
                "loaded_dwells are not both present."
            )
    for msg in pipeline_warnings:
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    phys_rb = RigidBodyModel(robot_model, payload=phys_payload)  # type: ignore[arg-type]

    # Cross-check latency with multi-step integral momentum balance (window_steps=20)
    mom_res = estimate_momentum_latency(
        train_runs[0],
        phys_rb,
        reg_rb_model=bare_rb,
        max_lag=10,
        window_steps=20,
        command_lpf_cutoff_hz=cutoff,
    )
    latency_info["momentum_20tick"] = {
        "best_lag": mom_res.best_lag,
        "is_ambiguous": mom_res.is_ambiguous,
        "valid_joints": mom_res.valid_joints,
        "warnings": mom_res.warnings,
    }
    if delay_steps is None:
        if mom_res.best_lag is None or mom_res.is_ambiguous:
            raise ValueError(
                "No unambiguous latency estimate available; supply step/chirp or delay_override"
            )
        delay_steps = mom_res.best_lag

    # 4. Fit friction models (M0..M4, optional M5) strictly on training runs
    selected_models = tuple(m for m in models if not (no_neural and m == "M5"))
    if not selected_models:
        raise ValueError("No friction models selected after applying --no-neural")

    armature_input: np.ndarray | Literal["iv"]
    if armature is not None:
        armature_input = np.asarray(armature, dtype=np.float64)
        armature_source = "explicit_prior"
    elif train_runs[0].meta.get("ground_truth", {}).get("armature") is not None:
        armature_input = np.asarray(train_runs[0].meta["ground_truth"]["armature"], dtype=np.float64)
        armature_source = "synthetic_ground_truth_prior"
    elif armature_mode == "zero" or (armature_mode == "default" and robot_model == "fr3"):
        armature_input = np.zeros(7)
        armature_source = "zero_default"
    elif armature_mode == "iv":
        armature_input = "iv"
        armature_source = "iv_estimated"
    elif armature_mode == "default":
        armature_input = default_panda_armature()
        armature_source = "default_panda_armature"
    else:
        raise ValueError(f"Unknown armature_mode: {armature_mode}")
    dataset = build_friction_windows(
        train_runs,
        phys_rb,
        reg_rb_model=bare_rb,
        delay_steps=delay_steps,
        command_lpf_cutoff_hz=cutoff,
        armature=armature_input,
        estimate_bias=estimate_bias,
        window_steps=40,
        stride_steps=10,
        smooth_velocity=True,
    )
    fixed_arm = dataset.armature.copy()
    fitted = fit_friction_suite(dataset, models=selected_models)

    friction_dir = out / "friction_models"
    friction_dir.mkdir(parents=True, exist_ok=True)
    for name, fit_res in fitted.items():
        fit_res.save(friction_dir / f"{name}.json")

    # 5. Evaluate all fitted models on val_select and independent test_final.
    plant_models = list(selected_models)
    model_configs = {
        name: PlantConfig(
            robot_model=robot_model,  # type: ignore[arg-type]
            dt=0.001,
            delay_steps=delay_steps,
            command_lpf_cutoff_hz=cutoff,
            friction_model=name,
            armature=fitted[name].armature,
            bias_torque_nm=fitted[name].bias_torque,
            friction_params=fitted[name].to_plant_friction_params(),
            payload=phys_payload,
            registered_payload=None,
        )
        for name in plant_models
    }

    val_ctrl = _controller_from_run_meta(val_run, robot_model)
    test_ctrl = _controller_from_run_meta(test_run, robot_model)
    val_suite = evaluate_model_suite(val_run, model_configs, controller_config=val_ctrl)
    winner_name = _select_best_model(_eval_dict_for_select(val_suite))
    overlays: dict[str, np.ndarray] = {}
    test_suite = evaluate_model_suite(
        test_run, model_configs, controller_config=test_ctrl,
        l3_overlays=overlays if generate_plots else None,
    )
    winner_fit = fitted[winner_name]  # type: ignore[index]
    franky_approx = fit_franky_symmetric_approximation(winner_fit, discount=0.5)

    # 6. Optional publication-quality M2 figures
    figures: list[str] = []
    if generate_plots:
        from franka_twin.sim.plotting import (
            plot_m2_friction_and_l1_l2_l3,
            plot_m2_payload_and_inertia,
        )

        fig_dir = out / "figures"
        if payload_result is not None:
            true_inertia_meta = loaded_dwells.meta.get("ground_truth", {}).get("inertia_flange_3x3") if loaded_dwells else None
            prior_inertia_meta = inertia_metrics_compare.get("prior_inertia_3x3")
            figures.extend(
                plot_m2_payload_and_inertia(
                    payload_result,
                    inertia_metrics_compare,
                    true_inertia_3x3=(
                        np.asarray(true_inertia_meta, dtype=np.float64)
                        if true_inertia_meta is not None
                        else None
                    ),
                    prior_inertia_3x3=(
                        np.asarray(prior_inertia_meta, dtype=np.float64)
                        if prior_inertia_meta is not None
                        else None
                    ),
                    out_base=fig_dir / "fig4_m2_payload_and_inertia",
                )
            )
        figures.extend(
            plot_m2_friction_and_l1_l2_l3(
                test_run,
                test_suite,
                winner_name,
                overlays,
                joint_index=3,
                out_base=fig_dir / "fig5_m2_friction_and_l1_l2_l3",
            )
        )

    report: dict[str, Any] = {
        "session_dir": str(session),
        "output_dir": str(out),
        "robot_model": robot_model,
        "delay_steps": int(delay_steps),
        "command_lpf_cutoff_hz": cutoff,
        "latency": latency_info,
        "payload": (
            {
                "mass_kg": payload_result.mass_kg,
                "com_flange_m": payload_result.com_flange_m.tolist(),
                "inertia_flange_3x3": payload_result.inertia_flange_3x3.tolist(),
                "inertia_source": payload_result.inertia_source,
                "static_accepted": payload_result.static_accepted,
                "heldout_gravity_rms_nm": payload_result.heldout_gravity_rms_nm,
                "heldout_zero_rms_nm": payload_result.heldout_zero_rms_nm,
                "heldout_origin_com_rms_nm": payload_result.heldout_origin_com_rms_nm,
                "per_joint_heldout_rms_nm": (
                    payload_result.per_joint_heldout_rms_nm.tolist()
                    if payload_result.per_joint_heldout_rms_nm is not None
                    else None
                ),
                "condition_number": payload_result.condition_number,
                "bidir_half_diff_rms_nm": payload_result.bidir_half_diff_rms_nm,
                "dynamic_inertia_accepted": payload_result.dynamic_inertia_accepted,
                "dynamic_inertia_reason": payload_result.dynamic_inertia_reason,
                "warnings": payload_result.warnings,
            }
            if payload_result is not None
            else None
        ),
        "inertia_excitability": inertia_metrics_compare,
        "selected_model": winner_name,
        "selection_split": "val_select",
        "armature_source": armature_source,
        "armature": fixed_arm.tolist(),
        "bias_torque_nm": winner_fit.bias_torque.tolist(),
        "bias_source": dataset.metadata.get("bias_source", "zero"),
        "friction_train_rmse_nm": {
            name: fitted[name].train_rmse_per_joint.tolist() for name in selected_models
        },
        "friction_degraded_joints": {
            name: fitted[name].degraded_joints for name in selected_models
        },
        "val_select": {name: _serialize_eval_entry(val_suite[name]) for name in plant_models},
        "test_final": {name: _serialize_eval_entry(test_suite[name]) for name in plant_models},
        "franky_friction_approx": franky_approx,
        "warnings": pipeline_warnings,
        "figures": figures,
    }
    calibrated_params = {
        "robot_model": robot_model,
        "delay_steps": int(delay_steps),
        "command_lpf_cutoff_hz": cutoff,
        "payload": (
            {
                "mass_kg": payload_result.mass_kg,
                "com_m": payload_result.com_flange_m.tolist(),
                "inertia_col_major": payload_result.inertia_flange_3x3.ravel(order="F").tolist(),
                "inertia_source": payload_result.inertia_source,
            }
            if payload_result is not None and payload_result.static_accepted
            else None
        ),
        "joint_offset_rad": [0.0] * 7,
        "armature": winner_fit.armature.tolist(),
        "armature_source": armature_source,
        "bias_torque_nm": winner_fit.bias_torque.tolist(),
        "friction_model": winner_name,
        "friction_params": model_configs[winner_name].friction_params,
        "franky_friction_approx": franky_approx,
        "warnings": pipeline_warnings,
    }
    (out / "calibration_report.json").write_text(
        json.dumps(_json_safe(report), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out / "calibrated_params.json").write_text(
        json.dumps(_json_safe(calibrated_params), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out / "report.md").write_text(render_calibration_report_md(report), encoding="utf-8")
    return report
