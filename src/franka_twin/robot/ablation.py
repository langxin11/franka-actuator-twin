"""Closed-loop torque tracking comparisons on a shared kinematic reference."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from franka_twin.core.profile import RobotProfile
from franka_twin.core.run import RunData, check_run_continuity, load_run
from franka_twin.robot.campaign import (
    _preflight_trajectory,
    _stream_trajectory_run,
    _write_manifest_atomic,
    _write_text_atomic,
    default_interactive_confirm,
    resolve_tool_geometry,
)
from franka_twin.robot.client import FrankaClient
from franka_twin.robot.excite import build_fourier_trajectory
from franka_twin.robot.runtime import CalibratedFrankaRuntime, CalibratedParameters
from franka_twin.robot.safety import DEFAULT_JOINT_DAMPING, DEFAULT_JOINT_STIFFNESS

if TYPE_CHECKING:
    from franka_twin.sim.dynamics import RigidBodyModel

ABLATION_CONDITIONS = ("baseline", "payload", "payload_offset", "payload_offset_friction")
_OFFSET_CONDITIONS = ABLATION_CONDITIONS[2:]


@dataclass(frozen=True)
class AblationMetrics:
    condition: str
    joint_rmse_deg_j14: float
    joint_rmse_deg_j57: float
    joint_rmse_deg_all7: float
    per_joint_rmse_deg: tuple[float, ...]
    ee_rmse_mm: float
    ee_peak_mm: float
    reversal_peak_deg: float
    standstill_jitter_deg: float
    bidir_stop_error_deg: float | None
    torque_saturation_pct: float
    num_samples: int
    continuity_ok: bool


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def _reversal_peak(error_deg: np.ndarray, dq_ref: np.ndarray) -> float:
    peak = 0.0
    for j, velocity in enumerate(dq_ref.T):
        # A stop or a departure alone is not a reversal. Bridge exact zero crossings.
        moving = np.flatnonzero(velocity)
        signs = np.sign(velocity[moving])
        for i in moving[1:][signs[1:] != signs[:-1]]:
            peak = max(peak, float(np.max(np.abs(error_deg[max(0, i - 25) : i + 26, j]))))
    return peak


def _quiet_residuals(q: np.ndarray, dq_ref: np.ndarray) -> list[np.ndarray]:
    quiet = np.max(np.abs(dq_ref), axis=1) < 1e-3
    edges = np.flatnonzero(np.diff(quiet, prepend=False, append=False))
    residuals = []
    for start, end in edges.reshape(-1, 2):
        if end - start >= 20:
            window = q[start:end]
            residuals.append(window - window.mean(axis=0))
    return residuals


def _stop_error(run: RunData) -> float | None:
    pairs: dict[Any, dict[int, np.ndarray]] = {}
    for seg in run.segments:
        direction = seg.get("approach_dir")
        if (
            seg.get("role") != "dwell"
            or not seg.get("usable", True)
            or seg.get("pair_id") is None
            or direction not in (1, -1)
        ):
            continue
        pair = pairs.setdefault(seg["pair_id"], {})
        if direction in pair:
            raise ValueError(f"Duplicate dwell direction for pair {seg['pair_id']!r}")
        pair[direction] = run.arrays["q"][seg["start"] : seg["end"]].mean(axis=0)
    differences = [pair[1] - pair[-1] for pair in pairs.values() if len(pair) == 2]
    return _rms(np.rad2deg(differences)) if differences else None


def score_ablation_run(
    run: RunData,
    rb: RigidBodyModel,
    *,
    condition: str,
    joint_offset_rad: np.ndarray | None = None,
    observable_mask: np.ndarray | None = None,
) -> AblationMetrics:
    """Score tracking at full rate, excluding marked campaign lead-in and stop ticks."""
    from franka_twin.sim.dynamics import PANDA_TORQUE_LIMITS

    arrays = run.arrays
    if "q_ref" not in arrays or "dq_ref" not in arrays:
        raise ValueError("Ablation scoring requires q_ref and dq_ref")
    n = run.num_samples
    for key in ("q", "q_ref", "dq_ref", "tau_cmd"):
        if key not in arrays or arrays[key].shape != (n, 7) or not np.isfinite(arrays[key]).all():
            raise ValueError(f"Expected finite {key} with shape (N, 7)")
    clock = check_run_continuity(arrays)
    start, end = 0, n
    for seg in run.segments:
        if seg.get("role") == "ablation" and seg.get("usable", True):
            start, end = seg["start"], seg["end"]
            break
    if not 0 <= start < end <= n:
        raise ValueError("Empty or invalid ablation tracking interval")
    q = arrays["q"][start:end]
    q_ref = arrays["q_ref"][start:end]
    dq_ref = arrays["dq_ref"][start:end]
    if joint_offset_rad is not None:
        offset = np.asarray(joint_offset_rad, dtype=float)
        if offset.shape != (7,) or not np.isfinite(offset).all():
            raise ValueError("joint_offset_rad must contain seven finite values")
        if observable_mask is not None:
            mask = np.asarray(observable_mask)
            if mask.shape != (7,) or mask.dtype != np.bool_:
                raise ValueError("observable_mask must contain seven booleans")
            offset = np.where(mask, offset, 0.0)
        q = q + offset
    error = np.rad2deg(q - q_ref)
    peak = 0.0
    residuals = []
    for left, right in clock.contiguous_blocks:
        if left >= end or right <= start:
            continue
        block = slice(max(left - start, 0), right - start)
        peak = max(peak, _reversal_peak(error[block], dq_ref[block]))
        residuals.extend(_quiet_residuals(q[block], dq_ref[block]))
    stride = len(q) // 1000 if len(q) > 2000 else 1
    ee_mm = 1000 * np.array(
        [
            np.linalg.norm(rb.flange_pose(actual)[:3, 3] - rb.flange_pose(target)[:3, 3])
            for actual, target in zip(q[::stride], q_ref[::stride])
        ]
    )
    saturated = np.any(np.abs(arrays["tau_cmd"][start:end]) >= 0.95 * PANDA_TORQUE_LIMITS, axis=1)
    return AblationMetrics(
        condition=condition,
        joint_rmse_deg_j14=_rms(error[:, :4]),
        joint_rmse_deg_j57=_rms(error[:, 4:]),
        joint_rmse_deg_all7=_rms(error),
        per_joint_rmse_deg=tuple(np.sqrt(np.mean(error**2, axis=0)).tolist()),
        ee_rmse_mm=_rms(ee_mm),
        ee_peak_mm=float(ee_mm.max()),
        reversal_peak_deg=peak,
        standstill_jitter_deg=_rms(np.rad2deg(np.vstack(residuals))) if residuals else 0.0,
        bidir_stop_error_deg=_stop_error(run),
        torque_saturation_pct=float(100 * saturated.mean()),
        num_samples=len(q),
        continuity_ok=clock.is_contiguous_1khz and bool(run.meta.get("continuity_ok", True)),
    )


def compare_ablation_runs(
    runs: Mapping[str, RunData],
    rb: RigidBodyModel,
    *,
    params: CalibratedParameters | None = None,
    verify_reference: bool = False,
) -> dict[str, Any]:
    """Return JSON-ready metrics and percentage reductions in canonical condition order."""
    from franka_twin.robot.ref_sync import align_and_verify_reference

    if set(runs).difference(ABLATION_CONDITIONS):
        raise ValueError("Unknown ablation condition")
    if params is not None and params.robot_model != rb.robot_model:
        raise ValueError("Robot model mismatch between calibration and scoring model")
    metrics = {}
    warnings = []
    reference_sync: dict[str, Any] = {}
    effective_runs: dict[str, RunData] = {}
    for name in ABLATION_CONDITIONS:
        if name not in runs:
            continue
        run = runs[name]
        if run.meta.get("robot_model", rb.robot_model) != rb.robot_model:
            raise ValueError(f"Robot model mismatch for {name}")
        if run.meta.get("condition", name) != name:
            raise ValueError(f"Recorded condition does not match {name}")
        if verify_reference and not run.meta.get("reference_sync_verified", False):
            run, sync_report = align_and_verify_reference(run, default_max_delta_tau=1.0)
            reference_sync[name] = sync_report.to_dict()
            if not sync_report.verified:
                warnings.append(f"{name} reference sync failed: {sync_report.reason}")
        elif isinstance(run.meta.get("reference_sync"), dict):
            reference_sync[name] = dict(run.meta["reference_sync"])
        effective_runs[name] = run
        offset = mask = None
        if name in _OFFSET_CONDITIONS:
            if params is not None:
                offset, mask = params.joint_offset_rad, params.observable_mask
            else:
                offset = run.meta.get("applied_offset_rad")
                if offset is None:
                    warnings.append(f"{name} has no calibration offset. Scoring raw encoders.")
        result = score_ablation_run(
            run, rb, condition=name, joint_offset_rad=offset, observable_mask=mask
        )
        metrics[name] = asdict(result)
        metrics[name]["per_joint_rmse_deg"] = list(result.per_joint_rmse_deg)
        if not result.continuity_ok:
            warnings.append(f"{name} has gaps in the 1 kHz recording.")
        if result.torque_saturation_pct:
            warnings.append(f"{name} reached at least 95% of a joint torque limit.")
    if any(not run.meta.get("reference_sync_verified", False) for run in effective_runs.values()):
        warnings.append("Reference timing is unverified. Treat tracking scores as diagnostic.")
    if any(row["num_samples"] > 2000 for row in metrics.values()):
        warnings.append("EE scores use subsampled flange poses for runs longer than 2,000 samples.")
    if metrics and all(row["bidir_stop_error_deg"] is None for row in metrics.values()):
        warnings.append("No paired dwell segments were available for bidirectional stop scoring.")
    deltas = {}
    if "baseline" in metrics:
        base = metrics["baseline"]
        for name, row in metrics.items():
            if name == "baseline":
                continue
            deltas[name] = {}
            for key, label in (
                ("joint_rmse_deg_all7", "joint_rmse_reduction_pct"),
                ("ee_rmse_mm", "ee_rmse_reduction_pct"),
            ):
                deltas[name][label] = 100 * (1 - row[key] / base[key]) if base[key] else None
    else:
        warnings.append("No baseline recorded. Relative improvements are unavailable.")
    report_out: dict[str, Any] = {
        "conditions": list(metrics),
        "metrics": metrics,
        "deltas_vs_baseline": deltas,
        "warnings": warnings,
    }
    if reference_sync:
        report_out["reference_sync"] = reference_sync
    return report_out


def format_reduction(value: float | None) -> str:
    return "—" if value is None else f"{value:+.1f}%"


def render_ablation_report_md(report: dict[str, Any]) -> str:
    """Summarize tracking and diagnostics in separate, compact tables."""
    tracking = [
        "# Closed-loop ablation",
        "",
        "Positive percentages indicate lower RMSE than baseline. EE measures flange translation.",
        "",
        "| Condition | J1–J4 (°) | J5–J7 (°) | All 7 (°) | Joint reduction | EE (mm) | EE reduction | EE peak (mm) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    diagnostics = [
        "",
        "| Condition | Samples | Continuous | Reversal peak (°) | Jitter (°) | Paired stop (°) | Saturation |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for name, row in report["metrics"].items():
        delta = report["deltas_vs_baseline"].get(name, {})
        tracking.append(
            f"| {name} | {row['joint_rmse_deg_j14']:.4f} | {row['joint_rmse_deg_j57']:.4f} "
            f"| {row['joint_rmse_deg_all7']:.4f} | {format_reduction(delta.get('joint_rmse_reduction_pct'))} "
            f"| {row['ee_rmse_mm']:.3f} | {format_reduction(delta.get('ee_rmse_reduction_pct'))} "
            f"| {row['ee_peak_mm']:.3f} |"
        )
        stop = row["bidir_stop_error_deg"]
        stop_text = "—" if stop is None else f"{stop:.4f}"
        diagnostics.append(
            f"| {name} | {row['num_samples']} | {'yes' if row['continuity_ok'] else 'no'} "
            f"| {row['reversal_peak_deg']:.4f} | {row['standstill_jitter_deg']:.4f} "
            f"| {stop_text} | {row['torque_saturation_pct']:.2f}% |"
        )
    lines = tracking + diagnostics
    ref_sync = report.get("reference_sync")
    if isinstance(ref_sync, dict) and ref_sync:
        lines.extend(
            [
                "",
                "## Control-law reference sync",
                "",
                "| Condition | Verified | Aligned ticks | Aligned p99 (N·m) | Aligned max (N·m) |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for name in report["conditions"]:
            rs = ref_sync.get(name)
            if not isinstance(rs, dict):
                continue
            p99 = "—" if rs.get("aligned_p99_err_nm") is None else f"{rs['aligned_p99_err_nm']:.5f}"
            mx = "—" if rs.get("aligned_max_err_nm") is None else f"{rs['aligned_max_err_nm']:.5f}"
            lines.append(
                f"| {name} | {'yes' if rs.get('verified') else 'no'} "
                f"| {rs.get('aligned_ticks', 0)}/{rs.get('num_checked', 0)} | {p99} | {mx} |"
            )
    if report["warnings"]:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in report["warnings"])
    return "\n".join(lines) + "\n"


def write_ablation_report(output_dir: Path, report: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    markdown = render_ablation_report_md(report)
    _write_manifest_atomic(output_dir / "ablation_report.json", report)
    _write_text_atomic(output_dir / "ablation_report.md", markdown)


def run_ablation_campaign(
    client: FrankaClient,
    profile: RobotProfile,
    params: CalibratedParameters,
    output_dir: Path,
    *,
    conditions: Sequence[str] = ABLATION_CONDITIONS,
    friction_discount: float = 0.5,
    fourier_amplitude_rad: float = 0.25,
    duration_s: float = 6.0,
    hold_s: float = 0.5,
    velocity_scale: float = 0.35,
    accel_scale: float = 0.35,
    load_registration: Literal["fci", "desk"] = "fci",
    overwrite: bool = False,
    confirm_fn: Callable[[str], bool] = default_interactive_confirm,
) -> dict[str, Any]:
    """Preflight both frames before the first prompt and deploy only confirmed conditions."""
    from franka_twin.sim.dynamics import RigidBodyModel

    selected = [name for name in ABLATION_CONDITIONS if name in conditions]
    if not selected or len(selected) != len(conditions):
        raise ValueError("Expected a nonempty selection of unique ablation conditions")
    if selected != ["baseline"] and not params.approved:
        raise PermissionError("Non-baseline conditions require an approved calibration")
    if not client.model == profile.robot_model == params.robot_model:
        raise ValueError("Robot model mismatch between client, profile and calibration")
    if load_registration not in ("fci", "desk"):
        raise ValueError("Expected fci or desk load registration")
    if not (0 < velocity_scale <= 1 and 0 < accel_scale <= 1):
        raise ValueError("velocity_scale and accel_scale must lie in (0, 1]")
    if not np.isfinite(hold_s) or hold_s < 0.001:
        raise ValueError("hold_s must be at least one sample")
    if not np.isfinite(fourier_amplitude_rad) or fourier_amplitude_rad <= 0:
        raise ValueError("fourier_amplitude_rad must be finite and positive")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in selected:
        path = output_dir / name
        if path.is_symlink() or (
            path.exists() and (not path.is_dir() or (not overwrite and any(path.iterdir())))
        ):
            raise FileExistsError(f"Cannot save ablation run at {path}")
    runtime = CalibratedFrankaRuntime(params)
    friction = None
    friction_meta = None
    if "payload_offset_friction" in selected:
        friction = runtime.build_franky_friction_params(enabled=True, discount=friction_discount)
        friction_meta = {
            "coulomb": np.asarray(friction.coulomb).tolist(),
            "viscous": np.asarray(friction.viscous).tolist(),
            "max_torque": np.asarray(friction.max_torque).tolist(),
            "velocity_epsilon": float(friction.velocity_epsilon),
        }
    tool_box, _ = resolve_tool_geometry(profile)
    rb = RigidBodyModel(client.model, tool_collision_box_m=tool_box)
    _, q, dq, ddq = build_fourier_trajectory(
        profile.ready_rad,
        duration_s=duration_s,
        amplitude=fourier_amplitude_rad,
        lower_limits=client.lower_limits + 0.05,
        upper_limits=client.upper_limits - 0.05,
    )
    pad = round(hold_s * 1000)
    q_ref, dq_ref, ddq_ref = (
        np.pad(grid, ((pad, pad), (0, 0)), mode="edge") for grid in (q, dq, ddq)
    )
    t_grid = np.arange(len(q_ref)) * 0.001
    targets = {False: q_ref}
    if any(name in _OFFSET_CONDITIONS for name in selected):
        targets[True] = runtime.raw_target_q(q_ref)
    for target in targets.values():
        _preflight_trajectory(
            rb,
            q_traj=target,
            dq_traj=dq_ref,
            ddq_traj=ddq_ref,
            velocity_scale=velocity_scale,
            accel_scale=accel_scale,
        )

    runs = {}
    skipped = []
    for name in selected:
        loaded = name != "baseline"
        corrected = name in _OFFSET_CONDITIONS
        compensation = friction if name == "payload_offset_friction" else None
        offset = runtime.correct_q(np.zeros(7)) if corrected else np.zeros(7)
        registration = load_registration if loaded else "none"
        discount = friction_discount if compensation is not None else 0.0
        run_dir = output_dir / name
        captured = _stream_trajectory_run(
            client,
            rb=rb,
            run_dir=run_dir,
            t_grid=t_grid,
            q_traj=targets[corrected],
            dq_traj=dq_ref,
            ddq_traj=ddq_ref,
            tau_ff_traj=None,
            stiffness=DEFAULT_JOINT_STIFFNESS,
            damping=DEFAULT_JOINT_DAMPING,
            compensate_coriolis=True,
            desk_load_mode="runtime" if loaded else "bare-only",
            velocity_scale=velocity_scale,
            accel_scale=accel_scale,
            period_s=0.005,
            runtime=runtime if loaded else None,
            load_registration=load_registration,
            correct_offset=corrected,
            friction=compensation,
            meta={
                "experiment_id": name,
                "condition": name,
                "role": "ablation",
                "profile": profile.name,
                "source_report": params.source_report,
                "load_registration": registration,
                "payload": asdict(params.payload) if loaded else None,
                "applied_offset_rad": offset.tolist(),
                "friction": friction_meta if compensation is not None else None,
                "friction_discount": discount,
                "fourier_amplitude_rad": fourier_amplitude_rad,
                "duration_s": duration_s,
                "hold_s": hold_s,
            },
            overwrite=overwrite,
            stage_label=f"ablation ({name})",
            confirm_fn=confirm_fn,
            extra_summary=[
                f"Load registration: {registration}, mass={params.payload.mass_kg if loaded else 0:g} kg",
                f"Offset (rad): {offset.tolist()}",
                f"Friction discount: {discount:g}",
            ],
        )
        if captured:
            runs[name] = load_run(run_dir)
        else:
            skipped.append(name)
    report = compare_ablation_runs(runs, rb, params=params)
    report["skipped_conditions"] = skipped
    if skipped:
        report["warnings"].append(f"Skipped by operator: {', '.join(skipped)}.")
    write_ablation_report(output_dir, report)
    return report
