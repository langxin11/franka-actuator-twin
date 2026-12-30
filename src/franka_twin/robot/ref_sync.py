"""Control-law inversion verifier and causal monotonic aligner for 1 kHz references.

In ``franky``, ``motion.register_callback`` delivers ``(robot_state, dt, rel_time,
abs_time, next_command)`` from the exact same 1 kHz C++ control tick, while
``TorqueRunRecorder.on_step`` runs asynchronously on ``SequentialExecutor`` and
copies the latest Python reference snapshot. Near outer-loop ``set_target``
updates, roughly 2–3% of ticks can capture the next published reference one update
early.

Because ``JointImpedanceTrackingMotion`` evaluates a deterministic torque law from
the same-tick ``(q, dq, tau_J_d)`` and the triple-buffered reference
``(q_ref, dq_ref, tau_ff)``, reconstructing ``tau_cmd`` offline provides
independent, mathematical proof of which monotonic reference was active at each
tick — without modifying ``franky`` C++ sources.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from franka_twin.core.run import RunData
from franka_twin.robot.safety import PayloadSpec, get_joint_limits
from franka_twin.sim.controllers import JointImpedanceConfig, JointImpedanceController

if TYPE_CHECKING:
    from franka_twin.sim.dynamics import RigidBodyModel

# Strict certification gates (N·m) on max-axis |tau_hat - tau_cmd|.
TOL_NO_CORIOLIS_P99_NM = 1e-3
TOL_NO_CORIOLIS_MAX_NM = 5e-3
TOL_CORIOLIS_P99_NM = 0.03
TOL_CORIOLIS_MAX_NM = 0.08


@dataclass(frozen=True)
class ReferenceSyncReport:
    """Audit summary of per-tick control-law reference alignment."""

    verified: bool
    reason: str
    num_checked: int
    aligned_ticks: int
    aligned_fraction: float
    raw_max_err_nm: float | None
    raw_p99_err_nm: float | None
    aligned_max_err_nm: float | None
    aligned_p99_err_nm: float | None
    aligned_rms_err_nm: float | None
    shifted_rms_nm: float | None
    tolerance_p99_nm: float
    tolerance_max_nm: float
    compensate_coriolis: bool
    max_delta_tau: float | None
    assumed_max_delta_tau: bool
    segments_checked: tuple[tuple[int, int], ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["segments_checked"] = [list(span) for span in self.segments_checked]
        return data


def _usable_spans(run: RunData) -> list[tuple[int, int]]:
    """Select active tracking segments, excluding lead-in and TorqueStopMotion tails."""
    n = run.num_samples
    spans: list[tuple[int, int]] = []
    for seg in run.segments:
        if not seg.get("usable", True):
            continue
        if seg.get("role") in ("leadin", "stop"):
            continue
        start = int(seg.get("start", 0))
        end = int(seg.get("end", n))
        if 0 <= start < end <= n:
            spans.append((start, end))
    if spans:
        return spans
    return [(0, n)] if n > 0 else []


def _payload_from_meta(meta: dict[str, Any]) -> PayloadSpec | None:
    raw = meta.get("payload")
    if not isinstance(raw, dict):
        return None
    com = raw.get("com_m", raw.get("com_flange_m", raw.get("com_flange")))
    if com is None:
        return None
    try:
        return PayloadSpec(
            mass_kg=float(raw["mass_kg"]),
            com_m=tuple(float(x) for x in com),
            inertia_col_major=tuple(float(x) for x in raw["inertia_col_major"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _failed_report(
    reason: str,
    *,
    compensate_coriolis: bool = False,
    max_delta_tau: float | None = None,
    assumed_max_delta_tau: bool = False,
    segments: Sequence[tuple[int, int]] = (),
) -> ReferenceSyncReport:
    tol_p99 = TOL_CORIOLIS_P99_NM if compensate_coriolis else TOL_NO_CORIOLIS_P99_NM
    tol_max = TOL_CORIOLIS_MAX_NM if compensate_coriolis else TOL_NO_CORIOLIS_MAX_NM
    return ReferenceSyncReport(
        verified=False,
        reason=reason,
        num_checked=0,
        aligned_ticks=0,
        aligned_fraction=0.0,
        raw_max_err_nm=None,
        raw_p99_err_nm=None,
        aligned_max_err_nm=None,
        aligned_p99_err_nm=None,
        aligned_rms_err_nm=None,
        shifted_rms_nm=None,
        tolerance_p99_nm=tol_p99,
        tolerance_max_nm=tol_max,
        compensate_coriolis=compensate_coriolis,
        max_delta_tau=max_delta_tau,
        assumed_max_delta_tau=assumed_max_delta_tau,
        segments_checked=tuple(segments),
    )


def align_and_verify_reference(
    run: RunData,
    *,
    rb_model: RigidBodyModel | None = None,
    reference_history: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    row_reference_indices: Sequence[int] | None = None,
    max_backtrack: int = 8,
    default_max_delta_tau: float | None = None,
) -> tuple[RunData, ReferenceSyncReport]:
    """Causally align asynchronous reference snapshots via control-law inversion.

    Returns a copy of ``run`` (never mutates the input in place) and a
    :class:`ReferenceSyncReport`. Only when all residual and timing-sensitivity
    gates pass does the returned Run carry aligned ``q_ref``/``dq_ref``/``tau_ff``
    and ``meta["reference_sync_verified"] = True``.
    """
    from franka_twin.sim.dynamics import RigidBodyModel

    meta = run.meta
    arrays = run.arrays
    compensate_coriolis = bool(meta.get("compensate_coriolis", False))
    raw_delta = meta.get("max_delta_tau")
    assumed_delta = False
    if raw_delta is None:
        if default_max_delta_tau is None:
            rep = _failed_report(
                "Missing max_delta_tau in run metadata",
                compensate_coriolis=compensate_coriolis,
            )
            return _with_sync_meta(run, rep), rep
        max_delta_tau = float(default_max_delta_tau)
        assumed_delta = True
    else:
        max_delta_tau = float(raw_delta)

    if not np.isfinite(max_delta_tau) or max_delta_tau <= 0:
        rep = _failed_report(
            f"Invalid max_delta_tau={max_delta_tau!r}",
            compensate_coriolis=compensate_coriolis,
            max_delta_tau=max_delta_tau,
            assumed_max_delta_tau=assumed_delta,
        )
        return _with_sync_meta(run, rep), rep

    if "stiffness" not in meta or "damping" not in meta:
        rep = _failed_report(
            "Missing stiffness or damping in run metadata",
            compensate_coriolis=compensate_coriolis,
            max_delta_tau=max_delta_tau,
            assumed_max_delta_tau=assumed_delta,
        )
        return _with_sync_meta(run, rep), rep

    required = ("q", "dq", "tau_cmd", "tau_J_d", "q_ref", "dq_ref", "tau_ff")
    for key in required:
        if key not in arrays or arrays[key].shape != (run.num_samples, 7):
            rep = _failed_report(
                f"Missing or malformed {key} channel required for control-law sync",
                compensate_coriolis=compensate_coriolis,
                max_delta_tau=max_delta_tau,
                assumed_max_delta_tau=assumed_delta,
            )
            return _with_sync_meta(run, rep), rep
        if not np.isfinite(arrays[key]).all():
            rep = _failed_report(
                f"Non-finite values in {key}",
                compensate_coriolis=compensate_coriolis,
                max_delta_tau=max_delta_tau,
                assumed_max_delta_tau=assumed_delta,
            )
            return _with_sync_meta(run, rep), rep

    spans = _usable_spans(run)
    total_checked = sum(end - start for start, end in spans)
    if total_checked < 20:
        rep = _failed_report(
            f"Insufficient usable samples ({total_checked} < 20)",
            compensate_coriolis=compensate_coriolis,
            max_delta_tau=max_delta_tau,
            assumed_max_delta_tau=assumed_delta,
            segments=spans,
        )
        return _with_sync_meta(run, rep), rep

    robot_model = str(meta.get("robot_model", "panda"))
    if robot_model not in ("panda", "fr3"):
        rep = _failed_report(
            f"Unsupported robot_model={robot_model!r}",
            compensate_coriolis=compensate_coriolis,
            max_delta_tau=max_delta_tau,
            assumed_max_delta_tau=assumed_delta,
            segments=spans,
        )
        return _with_sync_meta(run, rep), rep

    kp = np.asarray(meta["stiffness"], dtype=np.float64)
    kd = np.asarray(meta["damping"], dtype=np.float64)
    offset = np.asarray(meta.get("applied_offset_rad") or np.zeros(7), dtype=np.float64)
    if kp.shape != (7,) or kd.shape != (7,) or offset.shape != (7,):
        rep = _failed_report(
            "Invalid stiffness, damping, or applied_offset_rad shape",
            compensate_coriolis=compensate_coriolis,
            max_delta_tau=max_delta_tau,
            assumed_max_delta_tau=assumed_delta,
            segments=spans,
        )
        return _with_sync_meta(run, rep), rep

    fric_meta = meta.get("friction")
    friction_comp = fric_meta if isinstance(fric_meta, dict) else None
    lower, upper = get_joint_limits(robot_model)  # type: ignore[arg-type]

    rb = rb_model
    if compensate_coriolis and rb is None:
        rb = RigidBodyModel(robot_model, payload=_payload_from_meta(meta))  # type: ignore[arg-type]

    cfg = JointImpedanceConfig(
        stiffness=kp,
        damping=kd,
        lower_joint_limits=lower,
        upper_joint_limits=upper,
        compensate_coriolis=compensate_coriolis,
        max_delta_tau=max_delta_tau,
        friction_comp=friction_comp,
    )
    ctrl = JointImpedanceController(cfg, rb_model=rb)

    q = arrays["q"]
    dq = arrays["dq"]
    u = arrays["tau_cmd"]
    td = arrays["tau_J_d"]
    qr_kin = arrays["q_ref"]
    dqr = arrays["dq_ref"]
    ff = arrays["tau_ff"]

    use_history = (
        reference_history is not None
        and row_reference_indices is not None
        and len(reference_history) > 0
        and len(row_reference_indices) == run.num_samples
    )
    if use_history:
        assert reference_history is not None and row_reference_indices is not None
        # History stores raw encoder targets published to motion.set_reference;
        # kinematic targets add back applied_offset_rad.
        hist_q_raw = np.asarray([entry[0] for entry in reference_history], dtype=np.float64)
        hist_q_kin = hist_q_raw + offset
        hist_dq = np.asarray([entry[1] for entry in reference_history], dtype=np.float64)
        hist_ff = np.asarray([entry[2] for entry in reference_history], dtype=np.float64)
        row_idx = np.asarray(row_reference_indices, dtype=np.int64)
    else:
        hist_q_kin = qr_kin
        hist_q_raw = qr_kin - offset
        hist_dq = dqr
        hist_ff = ff
        row_idx = np.arange(run.num_samples, dtype=np.int64)

    aligned_q_kin = qr_kin.copy()
    aligned_dq = dqr.copy()
    aligned_ff = ff.copy()

    raw_errs: list[float] = []
    aligned_errs: list[float] = []
    aligned_sq_errs: list[np.ndarray] = []
    aligned_ticks = 0
    tie_margin = 1e-6 if compensate_coriolis else 1e-9

    for start, end in spans:
        prev_src = int(row_idx[start])
        for k in range(start, end):
            cur = int(row_idx[k])
            if cur < 0:
                rep = _failed_report(
                    f"Reference unset at tick {k}",
                    compensate_coriolis=compensate_coriolis,
                    max_delta_tau=max_delta_tau,
                    assumed_max_delta_tau=assumed_delta,
                    segments=spans,
                )
                return _with_sync_meta(run, rep), rep
            if cur < prev_src:
                prev_src = cur

            pred_cur = ctrl.compute_torque(
                q[k], dq[k], hist_q_raw[cur], hist_dq[cur], hist_ff[cur], tau_J_d=td[k]
            )
            diff_cur = pred_cur - u[k]
            err_cur = float(np.max(np.abs(diff_cur)))
            raw_errs.append(err_cur)

            best_err = err_cur
            best_diff = diff_cur
            best_src = cur
            lo_src = max(prev_src, cur - max_backtrack)
            # Scan newest -> oldest so ties always stay with the unshifted snapshot.
            for src in range(cur - 1, lo_src - 1, -1):
                pred = ctrl.compute_torque(
                    q[k], dq[k], hist_q_raw[src], hist_dq[src], hist_ff[src], tau_J_d=td[k]
                )
                diff = pred - u[k]
                err = float(np.max(np.abs(diff)))
                if err + tie_margin < best_err:
                    best_err = err
                    best_diff = diff
                    best_src = src

            prev_src = best_src
            aligned_errs.append(best_err)
            aligned_sq_errs.append(best_diff**2)
            if best_src != cur:
                aligned_ticks += 1
            aligned_q_kin[k] = hist_q_kin[best_src]
            aligned_dq[k] = hist_dq[best_src]
            aligned_ff[k] = hist_ff[best_src]

    raw_arr = np.asarray(raw_errs, dtype=np.float64)
    al_arr = np.asarray(aligned_errs, dtype=np.float64)
    al_rms = float(np.sqrt(np.mean(aligned_sq_errs)))
    al_p99 = float(np.percentile(al_arr, 99))
    al_max = float(np.max(al_arr))
    raw_p99 = float(np.percentile(raw_arr, 99))
    raw_max = float(np.max(raw_arr))

    tol_p99 = TOL_CORIOLIS_P99_NM if compensate_coriolis else TOL_NO_CORIOLIS_P99_NM
    tol_max = TOL_CORIOLIS_MAX_NM if compensate_coriolis else TOL_NO_CORIOLIS_MAX_NM

    # Timing-sensitivity sanity check: shifting dynamic references by +/-2 ticks
    # must noticeably degrade reconstruction (prevents passing on Kp=Kd=0 or dead refs).
    al_q_raw = aligned_q_kin - offset
    ref_span = max(float(np.max(np.ptp(aligned_q_kin[s:e], axis=0))) for s, e in spans)
    shifted_rms: float | None = None
    sensitivity_ok = True
    if ref_span > 1e-3:
        shift_rms_vals = []
        for shift in (-2, 2):
            sq = []
            for start, end in spans:
                lo_k = max(start, start - shift)
                hi_k = min(end, end - shift)
                if hi_k <= lo_k:
                    continue
                for k in range(lo_k, hi_k, max(1, (hi_k - lo_k) // 400)):
                    pred = ctrl.compute_torque(
                        q[k],
                        dq[k],
                        al_q_raw[k + shift],
                        aligned_dq[k + shift],
                        aligned_ff[k + shift],
                        tau_J_d=td[k],
                    )
                    sq.append((pred - u[k]) ** 2)
            if sq:
                shift_rms_vals.append(float(np.sqrt(np.mean(sq))))
        if shift_rms_vals:
            shifted_rms = min(shift_rms_vals)
            sensitivity_ok = shifted_rms > max(2.0 * al_rms, al_rms + 0.02)

    if al_p99 > tol_p99 or al_max > tol_max:
        verified = False
        reason = (
            f"Control-law residual exceeds tolerance "
            f"(p99={al_p99:.5f} > {tol_p99:g} or max={al_max:.5f} > {tol_max:g} N·m)"
        )
    elif not sensitivity_ok:
        verified = False
        reason = (
            f"Reference timing is not identifiable from torque law "
            f"(aligned_rms={al_rms:.5f}, +/-2-tick shifted_rms={shifted_rms:.5f} N·m)"
        )
    else:
        verified = True
        delta_note = " (assumed max_delta_tau=1.0)" if assumed_delta else ""
        reason = (
            f"Verified via control-law inversion across {total_checked} ticks "
            f"(p99={al_p99:.5f}, max={al_max:.5f} N·m, aligned {aligned_ticks} race ticks)"
            f"{delta_note}"
        )

    report = ReferenceSyncReport(
        verified=verified,
        reason=reason,
        num_checked=total_checked,
        aligned_ticks=aligned_ticks,
        aligned_fraction=aligned_ticks / total_checked,
        raw_max_err_nm=raw_max,
        raw_p99_err_nm=raw_p99,
        aligned_max_err_nm=al_max,
        aligned_p99_err_nm=al_p99,
        aligned_rms_err_nm=al_rms,
        shifted_rms_nm=shifted_rms,
        tolerance_p99_nm=tol_p99,
        tolerance_max_nm=tol_max,
        compensate_coriolis=compensate_coriolis,
        max_delta_tau=max_delta_tau,
        assumed_max_delta_tau=assumed_delta,
        segments_checked=tuple(spans),
    )

    if not verified:
        return _with_sync_meta(run, report), report

    new_arrays = dict(arrays)
    new_arrays["q_ref"] = aligned_q_kin
    new_arrays["dq_ref"] = aligned_dq
    new_arrays["tau_ff"] = aligned_ff
    new_meta = dict(meta)
    new_meta["reference_sync_verified"] = True
    new_meta["reference_sync"] = report.to_dict()
    if assumed_delta:
        new_meta["max_delta_tau"] = max_delta_tau
    return RunData(new_meta, [dict(seg) for seg in run.segments], new_arrays), report


def _with_sync_meta(run: RunData, report: ReferenceSyncReport) -> RunData:
    new_meta = dict(run.meta)
    new_meta["reference_sync_verified"] = False
    new_meta["reference_sync"] = report.to_dict()
    return RunData(new_meta, [dict(seg) for seg in run.segments], dict(run.arrays))
