"""Offline delay estimates from synchronous state and torque command samples."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol
from warnings import warn

import numpy as np
from scipy import signal
from scipy.optimize import least_squares

from franka_twin.core.run import RunData, check_run_continuity


def _array(name: str, values, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return array


def _signals(tau_cmd, response, response_name="dq") -> tuple[np.ndarray, np.ndarray]:
    u = np.asarray(tau_cmd, dtype=float)
    if u.ndim != 2 or u.shape[1] != 7 or len(u) < 2:
        raise ValueError("Expected shape (N, 7) with at least two samples")
    return _array("tau_cmd", u, u.shape), _array(response_name, response, u.shape)


def _integer(name: str, value: int, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _check_joint(joint: int) -> None:
    _integer("joint_index", joint)
    if joint >= 7:
        raise ValueError("joint_index must be in 0..6")


def _clock_breaks(n: int, t_abs, dt, t_robot_ms, h: float, tol: float) -> np.ndarray:
    """Return the right endpoints of bad intervals, allowing independent clock origins."""
    if not np.isfinite([h, tol]).all() or not 0 <= tol < h:
        raise ValueError("Require 0 <= dt_tol < dt_nominal")
    shortest = np.full(n - 1, h, dtype=float)
    longest = shortest.copy()

    def include(intervals):
        np.minimum(shortest, intervals, out=shortest)
        np.maximum(longest, intervals, out=longest)

    if t_abs is not None:
        include(np.diff(_array("t_abs", t_abs, (n,))))
    if dt is not None:
        periods = _array("dt", dt, (n,))
        if periods[0] != 0 and abs(periods[0] - h) > tol:
            raise ValueError("dt[0] must be zero or the nominal period")
        include(periods[1:])
    if t_robot_ms is not None:
        ms = _array("t_robot_ms", t_robot_ms, (n,))
        if np.any(ms != np.rint(ms)):
            raise ValueError("t_robot_ms must contain integer milliseconds")
        include(np.diff(ms) * 0.001)
    return np.flatnonzero(longest - shortest > tol) + 1


def _consistent_clock_blocks(
    n: int, t_abs, dt, t_robot_ms, h: float, tol: float
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Split on mutually consistent positive packet drops; reject backwards or mismatched clocks."""
    if not np.isfinite([h, tol]).all() or not 0 <= tol < h:
        raise ValueError("Require 0 <= dt_tol < dt_nominal")
    clocks: list[np.ndarray] = []
    if t_abs is not None:
        clocks.append(np.diff(_array("t_abs", t_abs, (n,))))
    if dt is not None:
        periods = _array("dt", dt, (n,))
        if periods[0] != 0 and abs(periods[0] - h) > tol:
            raise ValueError("dt[0] must be zero or the nominal period")
        clocks.append(periods[1:])
    if t_robot_ms is not None:
        ms = _array("t_robot_ms", t_robot_ms, (n,))
        if np.any(ms != np.rint(ms)):
            raise ValueError("t_robot_ms must contain integer milliseconds")
        clocks.append(np.diff(ms) * 0.001)
    if not clocks:
        return [(0, n)], np.empty(0, dtype=int)

    shortest = clocks[0].copy()
    longest = clocks[0].copy()
    for intervals in clocks[1:]:
        np.minimum(shortest, intervals, out=shortest)
        np.maximum(longest, intervals, out=longest)

    # Any backwards/duplicate/sub-period jump or disagreement between clocks is corruption.
    corrupt = np.flatnonzero((shortest < h - tol) | ((longest - shortest) > tol)) + 1
    if corrupt.size:
        raise ValueError(f"Clock discontinuity at sample {int(corrupt[0])}")

    drops = np.flatnonzero(longest > h + tol) + 1
    cuts = np.r_[0, drops, n]
    blocks = [(int(a), int(b)) for a, b in zip(cuts, cuts[1:]) if b > a]
    return blocks, drops


def _command_alpha(cutoff_hz, dt):
    if cutoff_hz is None:
        return 1.0
    if not np.isfinite(cutoff_hz) or cutoff_hz <= 0:
        raise ValueError("command_lpf_cutoff_hz must be finite and positive")
    ratio = 2 * np.pi * cutoff_hz * dt
    return ratio / (1 + ratio)


def _filter_commands(commands, alpha):
    """Undelayed actuator LPF outputs from zero state at the history boundary."""
    if alpha == 1:
        return commands
    return signal.lfilter([alpha], [1.0, alpha - 1], commands, axis=0)


def check_desired_torque_lpf(
    tau_cmd: np.ndarray,
    tau_J_d: np.ndarray,
    *,
    cutoff_hz: float = 100.0,
    dt: float = 0.001,
    t_robot_ms: np.ndarray | None = None,
    tol_nm: float = 1e-6,
) -> dict[str, Any]:
    """Check the one-tick desired torque recurrence on synchronized (N, 7) samples.

    A transition matches when all seven residuals are within tolerance. If the
    robot clock leaves no contiguous pairs, both fraction and maximum are zero.
    """
    u, desired = _signals(tau_cmd, tau_J_d, "tau_J_d")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    if not np.isfinite(tol_nm) or tol_nm < 0:
        raise ValueError("tol_nm must be finite and nonnegative")
    alpha = float(_command_alpha(cutoff_hz, dt))
    residual = np.diff(desired, axis=0) - alpha * (u[:-1] - desired[:-1])
    if t_robot_ms is not None:
        ms = _array("t_robot_ms", t_robot_ms, (len(u),))
        residual = residual[np.diff(ms) == 1]
    errors = np.max(np.abs(residual), axis=1)
    count = len(errors)
    inconsistent = int(np.count_nonzero(errors > tol_nm))
    return {
        "expected_alpha": alpha,
        "match_fraction": (count - inconsistent) / count if count else 0.0,
        "max_residual_nm": float(errors.max(initial=0.0)),
        "contiguous_transitions": count,
        "inconsistent_transitions": inconsistent,
    }


@dataclass(frozen=True)
class StepLatencyResult:
    """Indices are zero-based. The torque increment is signed."""

    delay_steps: int
    delay_s: float
    joint_index: int
    edge_index: int
    onset_index: int
    step_torque_nm: float
    step_sign: int
    baseline_median_rad_s: float
    baseline_mad_rad_s: float
    threshold_rad_s: float
    warnings: list[str] = field(default_factory=list)


def _resting_edge(u, v, expected_joint, min_step_nm, noisy):
    increments = np.diff(u, axis=0)
    magnitude = np.abs(increments)
    peak = magnitude.max()
    significant = magnitude > max(min_step_nm, 0.4 * peak)
    if expected_joint is None:
        significant &= magnitude >= 0.5 * peak
    else:
        _check_joint(expected_joint)
        significant[:, np.arange(7) != expected_joint] = False

    # Visit candidates in time order so a larger release cannot displace the first step.
    for row, col in np.argwhere(significant):
        i, j = int(row), int(col)
        while (
            i + 1 < len(magnitude)
            and magnitude[i + 1, j] > magnitude[i, j]
            and np.sign(increments[i + 1, j]) == np.sign(increments[i, j])
        ):
            i += 1
        step_mag = magnitude[i, j]
        start = i
        while start > 0 and magnitude[start - 1, j] > 0.1 * step_mag:
            start -= 1
        edge = start + 1
        if edge < 20:
            continue
        baseline = v[max(0, edge - 100) : edge + 1, j]
        median = float(np.median(baseline))
        if abs(median) > 0.003 or (not noisy and np.max(np.abs(baseline)) > 0.003):
            continue
        nearby = magnitude[max(0, start - 5) : i + 6, np.arange(7) != j]
        if np.any(nearby > 0.5 * step_mag):
            raise ValueError("Simultaneous torque jumps on multiple joints")
        return edge, j, float(increments[i, j]), baseline, median
    raise ValueError(
        "No significant torque step on the requested axis with a resting baseline >= 20 ticks"
    )


def _estimate_step_contiguous(
    u: np.ndarray,
    v: np.ndarray,
    *,
    noisy: bool,
    expected_joint: int | None,
    min_step_nm: float,
    max_delay_steps: int,
    check_sign: bool,
    dt_nominal: float,
    index_offset: int = 0,
    extra_warnings: Sequence[str] = (),
) -> StepLatencyResult:
    edge, j, step, baseline, median = _resting_edge(u, v, expected_joint, min_step_nm, noisy)
    mad = float(np.median(np.abs(baseline - median)))
    # Include the edge state to catch an onset that precedes any causal response.
    delta = v[edge:, j] - median
    if noisy:
        threshold = max(5e-4, 3 * 1.4826 * mad)
        if len(delta) < 3:
            raise ValueError("Post-step signal too short")
        windows = np.lib.stride_tricks.sliding_window_view(delta, 3)
        hits = np.flatnonzero((windows > threshold).all(1) | (windows < -threshold).all(1))
    else:
        threshold = max(5e-4, 7 * float(baseline.std()))
        hits = np.flatnonzero(np.abs(delta) > threshold)
    if not hits.size:
        raise ValueError("Torque step produced no measurable velocity onset")

    onset = edge + int(hits[0])
    delay = onset - edge - 1
    if not 0 <= delay <= max_delay_steps:
        raise ValueError(f"Step delay {delay} outside [0, {max_delay_steps}]")
    sign = int(np.sign(step))
    warnings = list(extra_warnings)
    if np.sign(delta[hits[0]]) != sign:
        if check_sign:
            raise ValueError("Velocity response sign contradicts torque step")
        warnings.append("Velocity response sign contradicts torque step")
    return StepLatencyResult(
        delay_steps=delay,
        delay_s=delay * dt_nominal,
        joint_index=j,
        edge_index=index_offset + edge,
        onset_index=index_offset + onset,
        step_torque_nm=step,
        step_sign=sign,
        baseline_median_rad_s=median,
        baseline_mad_rad_s=mad,
        threshold_rad_s=threshold,
        warnings=warnings,
    )


def estimate_step_latency_detailed(
    tau_cmd: np.ndarray,
    dq: np.ndarray,
    *,
    noisy: bool = True,
    t_abs: np.ndarray | None = None,
    dt: np.ndarray | None = None,
    t_robot_ms: np.ndarray | None = None,
    expected_joint: int | None = None,
    min_step_nm: float = 0.05,
    max_delay_steps: int = 20,
    check_sign: bool = True,
    dt_nominal: float = 0.001,
    dt_tol: float = 1e-7,
    allow_packet_drops: bool = False,
) -> StepLatencyResult:
    """Measure the first resting step.

    With `allow_packet_drops=False` (default), reject the entire window on any clock break.
    With `allow_packet_drops=True`, reject backwards/mismatched clocks but allow mutually
    consistent positive FCI packet drops and evaluate on the contiguous block containing the step.
    """
    u, v = _signals(tau_cmd, dq)
    _integer("max_delay_steps", max_delay_steps)
    if not np.isfinite(min_step_nm) or min_step_nm < 0:
        raise ValueError("min_step_nm must be finite and nonnegative")
    if not allow_packet_drops:
        breaks = _clock_breaks(len(u), t_abs, dt, t_robot_ms, dt_nominal, dt_tol)
        if breaks.size:
            raise ValueError(f"Clock discontinuity at sample {breaks[0]}")
        return _estimate_step_contiguous(
            u,
            v,
            noisy=noisy,
            expected_joint=expected_joint,
            min_step_nm=min_step_nm,
            max_delay_steps=max_delay_steps,
            check_sign=check_sign,
            dt_nominal=dt_nominal,
        )

    blocks, drops = _consistent_clock_blocks(len(u), t_abs, dt, t_robot_ms, dt_nominal, dt_tol)
    if not drops.size:
        return _estimate_step_contiguous(
            u,
            v,
            noisy=noisy,
            expected_joint=expected_joint,
            min_step_nm=min_step_nm,
            max_delay_steps=max_delay_steps,
            check_sign=check_sign,
            dt_nominal=dt_nominal,
        )

    last_err: ValueError | None = None
    for a, b in blocks:
        if b - a < 25:
            continue
        try:
            return _estimate_step_contiguous(
                u[a:b],
                v[a:b],
                noisy=noisy,
                expected_joint=expected_joint,
                min_step_nm=min_step_nm,
                max_delay_steps=max_delay_steps,
                check_sign=check_sign,
                dt_nominal=dt_nominal,
                index_offset=a,
                extra_warnings=(
                    f"Skipped {len(drops)} consistent packet drop(s); "
                    f"estimated on contiguous block [{a}, {b})",
                ),
            )
        except ValueError as exc:
            last_err = exc
    raise last_err or ValueError(
        f"No contiguous 1 kHz block contains a valid resting torque step ({len(drops)} packet drops)"
    )


def estimate_step_latency(
    tau_cmd: np.ndarray,
    dq: np.ndarray,
    *,
    noisy: bool = True,
) -> tuple[int, int]:
    """Return (delay in ticks, joint index) for a prevalidated synchronous window."""
    result = estimate_step_latency_detailed(tau_cmd, dq, noisy=noisy)
    return result.delay_steps, result.joint_index


def _desired_torque_diagnostics(
    run: RunData, step: StepLatencyResult, cutoff_hz: float
) -> tuple[int | None, int]:
    """Return onset ticks and LPF mismatch count in the block containing the edge."""
    a = run.arrays
    if "tau_J_d" not in a:
        return None, 0
    edge, j = step.edge_index, step.joint_index
    blocks = check_run_continuity(a).contiguous_blocks
    start, end = next((lo, hi) for lo, hi in blocks if lo <= edge < hi)
    desired = a["tau_J_d"]
    check = check_desired_torque_lpf(
        a["tau_cmd"][start:end], desired[start:end], cutoff_hz=cutoff_hz
    )
    baseline = np.median(desired[max(start, edge - 100) : edge, j])
    delta = step.step_sign * (desired[edge + 1 : end, j] - baseline)
    hits = np.flatnonzero(delta >= 0.05)
    onset = 1 + int(hits[0]) if hits.size else None
    return onset, check["inconsistent_transitions"]


def aggregate_step_latencies(
    step_runs: Mapping[str, RunData],
    *,
    allow_packet_drops: bool = True,
    cutoff_hz: float = 100.0,
) -> dict[str, Any]:
    """Estimate transport delay from directional steps across joints.

    Low-friction axes and steps aligned with preload respond close to the true
    transport delay. Heavy axes and steps opposing static friction can show
    additional breakaway lag. Prefer the shortest delay seen at least twice
    to suppress isolated early triggers, falling back to the minimum when all
    delays are distinct. Desired torque onset counts ticks from the command
    edge, so a response in the next state is one tick.
    """
    per_run: dict[str, dict[str, Any]] = {}
    delays: list[int] = []
    for name, run in sorted(step_runs.items()):
        a = run.arrays
        try:
            step = estimate_step_latency_detailed(
                a["tau_cmd"],
                a["dq"],
                t_abs=a["t_abs"],
                dt=a["dt"],
                t_robot_ms=a.get("t_robot_ms"),
                expected_joint=run.meta.get("joint_index"),
                allow_packet_drops=allow_packet_drops,
            )
            onset, mismatches = _desired_torque_diagnostics(run, step, cutoff_hz)
        except ValueError as exc:
            per_run[name] = {"valid": False, "error": str(exc)}
            continue
        delays.append(step.delay_steps)
        warnings = list(step.warnings)
        if mismatches:
            warnings.append(f"{cutoff_hz:g} Hz LPF mismatch on {mismatches} torque transitions")
        per_run[name] = {
            "valid": True,
            "delay_steps": step.delay_steps,
            "joint_index": step.joint_index,
            "edge_index": step.edge_index,
            "onset_index": step.onset_index,
            "tau_jd_onset_ticks": onset,
            "warnings": warnings,
        }

    delays.sort()
    minimum = delays[0] if delays else None
    supported = (delay for delay, count in Counter(delays).items() if count >= 2)
    return {
        "recommended_delay_steps": min(supported, default=minimum),
        "min_delay_steps": minimum,
        "median_delay_steps": float(np.median(delays)) if delays else None,
        "p25_delay_steps": int(np.percentile(delays, 25, method="lower")) if delays else None,
        "valid_count": len(delays),
        "total_count": len(step_runs),
        "valid_delays": delays,
        "per_run": per_run,
    }


@dataclass(frozen=True)
class _StepStats:
    valid_count: int
    mode_delay_steps: int | None
    min_delay_steps: int | None
    max_delay_steps: int | None


@dataclass(frozen=True)
class StepLatencySummary(_StepStats):
    """Failures without joint metadata contribute only to the overall denominator."""

    total_count: int
    failed_count: int
    failure_rate: float
    consensus_delay_steps: int | None
    by_joint_and_sign: dict[tuple[int, int], _StepStats]


def _step_stats(delays: list[int]) -> _StepStats:
    common = Counter(delays).most_common(2)
    mode = None
    if common and (len(common) == 1 or common[0][1] > common[1][1]):
        mode = common[0][0]
    return _StepStats(len(delays), mode, min(delays, default=None), max(delays, default=None))


def summarize_step_latency(
    results: Sequence[StepLatencyResult | Exception | None], *, failed_count: int = 0
) -> StepLatencySummary:
    """Use the unique pooled mode for consensus. failed_count counts extra omitted trials."""
    _integer("failed_count", failed_count)
    groups = defaultdict(list)
    delays = []
    for result in results:
        if result is None or isinstance(result, Exception):
            continue
        if not isinstance(result, StepLatencyResult):
            raise TypeError("Expected a StepLatencyResult, None or an exception")
        groups[result.joint_index, result.step_sign].append(result.delay_steps)
        delays.append(result.delay_steps)
    total = len(results) + failed_count
    failures = total - len(delays)
    stats = _step_stats(delays)
    return StepLatencySummary(
        **vars(stats),
        total_count=total,
        failed_count=failures,
        failure_rate=failures / total if total else 0.0,
        consensus_delay_steps=stats.mode_delay_steps,
        by_joint_and_sign={key: _step_stats(group) for key, group in groups.items()},
    )


class _RigidBodyModel(Protocol):
    def mass_matrix(self, q: np.ndarray) -> np.ndarray: ...
    def gravity(self, q: np.ndarray) -> np.ndarray: ...
    def kinetic_energy_grad_q(self, q: np.ndarray, dq: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class MomentumLatencyResult:
    """Joint curves are MSE indexed by lag. Overall scores are RMS across valid joints."""

    best_lag: int | None
    scores_by_lag: dict[int, float]
    per_joint_scores: dict[int, np.ndarray]
    per_joint_best_lag: dict[int, int | None]
    valid_joints: list[int]
    sample_counts_per_joint: np.ndarray
    bidirectional_joints: list[int]
    is_ambiguous: bool
    warnings: list[str]


def _torque_series(name, values, q):
    if callable(values):
        values = [values(qk) for qk in q]
    if np.shape(values) == (7,):
        values = np.broadcast_to(values, q.shape)
    return _array(name, values, q.shape)


def _sliding(v, width, threshold):
    """One mask per joint and left endpoint, including the terminal state."""
    states = np.lib.stride_tricks.sliding_window_view(v, width + 1, axis=0)
    return (states.min(axis=-1) > threshold) | (states.max(axis=-1) < -threshold)


def _window_means(values, width):
    return np.lib.stride_tricks.sliding_window_view(values, width, axis=0).mean(axis=-1)


def estimate_momentum_latency(
    data,
    rb_model: _RigidBodyModel,
    *,
    max_lag: int = 10,
    dt_nominal: float = 0.001,
    dt_tol: float = 1e-7,
    vel_threshold: float = 0.02,
    g_cfg=None,
    bias_torque=None,
    min_samples_per_joint: int = 40,
    window_steps: int = 1,
    reg_rb_model=None,
    command_lpf_cutoff_hz: float | None = None,
) -> MomentumLatencyResult:
    """Scan delayed commands on common, uninterrupted intervals from a run or array map.

    g_cfg and bias_torque accept (N, 7), (7,) or a function of one configuration.
    Explicit g_cfg takes precedence over registered gravity, then full gravity.
    Multi-step windows average the left endpoints of W intervals. The original
    single-step estimator uses midpoint velocity.
    """
    arrays = getattr(data, "arrays", data)
    required = {"q", "dq", "tau_cmd", "dt", "t_abs"}
    if not isinstance(arrays, Mapping) or not required.issubset(arrays):
        raise ValueError("Expected run arrays with q, dq, tau_cmd, dt and t_abs")
    if arrays["dt"] is None or arrays["t_abs"] is None:
        raise ValueError("Momentum scan requires both dt and t_abs")
    _integer("max_lag", max_lag)
    _integer("window_steps", window_steps, 1)
    width = int(window_steps)
    _integer("min_samples_per_joint", min_samples_per_joint, 1)
    if not np.isfinite(vel_threshold) or vel_threshold < 0:
        raise ValueError("vel_threshold must be finite and nonnegative")
    u, v = _signals(arrays["tau_cmd"], arrays["dq"])
    q = _array("q", arrays["q"], v.shape)
    h = dt_nominal
    breaks = _clock_breaks(
        len(v), arrays["t_abs"], arrays["dt"], arrays.get("t_robot_ms"), h, dt_tol
    )
    warnings = []
    if g_cfg is None:
        if reg_rb_model is not None:
            g_cfg = reg_rb_model.gravity
        elif getattr(rb_model, "has_payload", False):
            message = (
                "Default g_cfg includes payload gravity and cancels the unregistered "
                "tool gravity residual in bare-only runs. Supply reg_rb_model or g_cfg."
            )
            warnings.append(message)
            warn(message, RuntimeWarning, stacklevel=2)
    if breaks.size:
        warnings.append(f"Split at {len(breaks)} clock discontinuities")
    boundaries = np.r_[0, breaks, len(v)]
    segments = getattr(data, "segments", None) or [{}]
    # Global exclusion mask so overlapping usable=False sub-intervals always exclude samples.
    excluded = np.zeros(len(v), dtype=bool)
    for seg in segments:
        if isinstance(seg, Mapping) and seg.get("usable", True) is False:
            s0 = max(0, int(seg.get("start", 0)))
            s1 = min(len(v), int(seg.get("end", len(v))))
            if s1 > s0:
                excluded[s0:s1] = True
    alpha = _command_alpha(command_lpf_cutoff_hz, h)
    if alpha != 1:
        # Reconstruct the undelayed signal once before comparing candidate lags.
        cuts = set(boundaries) | set(np.flatnonzero(np.diff(excluded)) + 1)
        for seg in segments:
            if isinstance(seg, Mapping) and "contiguous_start" in seg:
                cuts.add(int(seg["contiguous_start"]))
        boundaries = sorted(i for i in cuts if 0 <= i <= len(u))
        u = u.copy()
        for a, b in zip(boundaries, boundaries[1:]):
            u[a:b] = _filter_commands(u[a:b], alpha)
    # All candidates must have the same available command history and terminal state.
    chunks = []
    for a, b in zip(boundaries, boundaries[1:]):
        for seg in segments:
            if not isinstance(seg, Mapping) or seg.get("usable", True) is False:
                continue
            history_start = max(int(a), int(seg.get("contiguous_start", a)))
            left = max(int(seg.get("start", a)), history_start + max_lag)
            right = min(int(b), int(seg.get("end", b))) - width
            if right > left:
                cand = np.arange(left, right)
                keep = [
                    idx
                    for idx in cand
                    if not excluded[idx - max_lag : idx + width + 1].any()
                ]
                if keep:
                    chunks.append(np.asarray(keep, dtype=int))
    k = np.unique(np.concatenate(chunks)) if chunks else np.empty(0, dtype=int)
    if k.size == 0:
        warnings.append("No usable contiguous samples remain after segment and lag filtering")
        return MomentumLatencyResult(
            best_lag=None,
            scores_by_lag={lag: float("nan") for lag in range(max_lag + 1)},
            per_joint_scores={lag: np.full(7, np.nan) for lag in range(max_lag + 1)},
            per_joint_best_lag=dict.fromkeys(range(7)),
            valid_joints=[],
            sample_counts_per_joint=np.zeros(7, dtype=int),
            bidirectional_joints=[],
            is_ambiguous=True,
            warnings=warnings,
        )
    moving = _sliding(v, width, vel_threshold)[k]
    counts = moving.sum(axis=0)
    p = np.empty_like(v)
    grad = np.empty_like(v)
    gravity = np.empty_like(v)
    for i, (qi, vi) in enumerate(zip(q, v)):
        p[i] = _array("mass_matrix", rb_model.mass_matrix(qi), (7, 7)) @ vi
        grad[i] = _array("kinetic_energy_grad_q", rb_model.kinetic_energy_grad_q(qi, vi), (7,))
        gravity[i] = _array("gravity", rb_model.gravity(qi), (7,))
    compensation = gravity if g_cfg is None else _torque_series("g_cfg", g_cfg, q)
    offset = compensation - gravity + grad
    if bias_torque is not None:
        offset -= _torque_series("bias_torque", bias_torque, q)
    if width == 1:
        mean_velocity = (v[k] + v[k + 1]) * 0.5
    else:
        u = _window_means(u, width)
        offset = _window_means(offset, width)
        mean_velocity = _window_means(v, width)[k]
    balance = offset[k] - (p[k + width] - p[k]) / (width * h)

    lags = np.arange(max_lag + 1)
    curves = {j: np.full(len(lags), np.nan) for j in range(7)}
    joint_best: dict[int, int | None] = dict.fromkeys(range(7))
    valid, bidirectional = [], []
    for j in range(7):
        mask = moving[:, j]
        idx = k[mask]
        mean_v = mean_velocity[mask, j]
        if np.any(mean_v > 0) and np.any(mean_v < 0):
            bidirectional.append(j)
        if counts[j] < min_samples_per_joint:
            warnings.append(f"J{j + 1} has insufficient sliding samples ({counts[j]})")
            continue
        accel = (v[idx + width, j] - v[idx, j]) / (width * h)
        design = np.column_stack((np.ones(len(idx)), np.sign(mean_v), mean_v, accel))
        # Each RHS is a separate lag, with its own fitted bias, friction and inertia.
        residual = u[idx[:, None] - lags, j] + balance[mask, j, None]
        coefficients, _, rank, _ = np.linalg.lstsq(design, residual, rcond=None)
        if rank < design.shape[1]:
            warnings.append(f"J{j + 1} has a rank-deficient sliding design (rank {rank})")
            continue
        curves[j] = np.mean((residual - design @ coefficients) ** 2, axis=0)
        joint_best[j] = int(np.argmin(curves[j]))
        valid.append(j)

    best = None
    scores = np.full(len(lags), np.nan)
    ambiguous = not valid
    if not valid:
        warnings.append("No valid joints for momentum latency estimation")
    else:
        scores = np.sqrt(np.mean([curves[j] for j in valid], axis=0))
        best = int(np.argmin(scores))
        if best in (0, max_lag):
            ambiguous = True
            warnings.append(f"Best lag {best} is on the scan boundary")
        if len(scores) > 1 and np.partition(scores, 1)[1] <= 1.02 * scores[best]:
            ambiguous = True
            warnings.append("Flat score curve, runner-up within 2% of the minimum")
    return MomentumLatencyResult(
        best_lag=best,
        scores_by_lag={int(lag): float(scores[lag]) for lag in lags},
        per_joint_scores=curves,
        per_joint_best_lag=joint_best,
        valid_joints=valid,
        sample_counts_per_joint=counts,
        bidirectional_joints=bidirectional,
        is_ambiguous=ambiguous,
        warnings=warnings,
    )


@dataclass(frozen=True)
class ChirpLatencyResult:
    """One-sided velocity/torque FRF. Phase is measured after multiplication by jω."""

    freqs_hz: np.ndarray
    frf_complex: np.ndarray
    coherence: np.ndarray
    fit_mask: np.ndarray
    unwrapped_phase_rad: np.ndarray
    effective_delay_s: float
    zoh_corrected_delay_s: float
    phase_slope_delay_s: float
    delay_steps: int
    m_eff: float
    b_eff: float
    fit_rmse: float
    warnings: list[str]


def estimate_chirp_frf_latency(
    tau_cmd: np.ndarray,
    dq: np.ndarray,
    joint_index: int,
    *,
    dt: float = 0.001,
    t_abs: np.ndarray | None = None,
    dt_array: np.ndarray | None = None,
    t_robot_ms: np.ndarray | None = None,
    dt_nominal: float = 0.001,
    dt_tol: float = 1e-7,
    f_min_hz: float = 2.0,
    f_max_hz: float = 20.0,
    coherence_min: float = 0.75,
    nperseg: int = 512,
    max_delay_steps: int = 20,
    allow_packet_drops: bool = False,
) -> ChirpLatencyResult:
    """Fit a damped velocity FRF on uninterrupted 1 kHz chirp data.

    Supply torque and velocity perturbations relative to the pre-chirp equilibrium.
    Both fits measure effective delay. Only the complex fit is used for rounding
    after removing the half-period phase lag of the zero-order hold.
    With `allow_packet_drops=True`, mutually consistent positive packet drops split
    the chirp into contiguous 1 kHz blocks and Welch PSD/CSD segments are pooled
    strictly within blocks (never across gaps); corrupted or mismatched clocks still raise.
    """
    u, v = _signals(tau_cmd, dq)
    _check_joint(joint_index)
    blocks: list[tuple[int, int]] = [(0, len(u))]
    drops = np.empty(0, dtype=int)
    if any(clock is not None for clock in (t_abs, dt_array, t_robot_ms)):
        if allow_packet_drops:
            blocks, drops = _consistent_clock_blocks(
                len(u), t_abs, dt_array, t_robot_ms, dt_nominal, dt_tol
            )
        else:
            breaks = _clock_breaks(len(u), t_abs, dt_array, t_robot_ms, dt_nominal, dt_tol)
            if breaks.size:
                raise ValueError(f"Clock discontinuity at sample {breaks[0]}")
        if abs(dt - dt_nominal) > dt_tol:
            raise ValueError("Spectral dt must match the nominal clock period")
    _integer("nperseg", nperseg, 2)
    _integer("max_delay_steps", max_delay_steps)
    if not np.isfinite([dt, f_min_hz, f_max_hz, coherence_min]).all() or dt <= 0:
        raise ValueError("Expected finite spectral settings and a positive dt")
    if not 0 < f_min_hz < f_max_hz <= 0.5 / dt or not 0 <= coherence_min <= 1:
        raise ValueError("Invalid frequency band or coherence threshold")
    if len(u) < nperseg:
        raise ValueError("Chirp is shorter than nperseg")
    u, v = u[:, joint_index], v[:, joint_index]
    if np.ptp(u) == 0 or np.ptp(v) == 0:
        raise ValueError("Need varying torque and velocity for an FRF")

    overlap = 3 * nperseg // 4
    hop = nperseg - overlap
    warnings: list[str] = []
    if not drops.size:
        # Include the leading partial windows. A Hann window starting at sample 0
        # otherwise suppresses the low-frequency response of a fast upward sweep.
        pad = (overlap // hop * hop, 0)
        u_pad, v_pad = np.pad(u, pad), np.pad(v, pad)
        spectral = dict(fs=1 / dt, nperseg=nperseg, noverlap=overlap, detrend=False)
        freqs, suu = signal.welch(u_pad, **spectral)
        _, svv = signal.welch(v_pad, **spectral)
        _, svu = signal.csd(u_pad, v_pad, **spectral)  # scipy uses conj(U) * V
        total_complete_segments = 1 + max(0, (len(u) - nperseg) // hop)
    else:
        spectral = dict(fs=1 / dt, nperseg=nperseg, noverlap=overlap, detrend="constant")
        freqs = None
        suu_acc = svv_acc = svu_acc = None
        total_complete_segments = 0
        used_blocks = 0
        for a, b in blocks:
            if b - a < nperseg:
                continue
            k_segs = 1 + (b - a - nperseg) // hop
            f_blk, suu_b = signal.welch(u[a:b], **spectral)
            _, svv_b = signal.welch(v[a:b], **spectral)
            _, svu_b = signal.csd(u[a:b], v[a:b], **spectral)
            freqs = f_blk
            suu_acc = suu_b * k_segs if suu_acc is None else suu_acc + suu_b * k_segs
            svv_acc = svv_b * k_segs if svv_acc is None else svv_acc + svv_b * k_segs
            svu_acc = svu_b * k_segs if svu_acc is None else svu_acc + svu_b * k_segs
            total_complete_segments += k_segs
            used_blocks += 1
        if freqs is None or total_complete_segments == 0:
            raise ValueError(
                f"No contiguous 1 kHz block of length >= {nperseg} for chirp FRF "
                f"({len(drops)} packet drops)"
            )
        suu = suu_acc / total_complete_segments
        svv = svv_acc / total_complete_segments
        svu = svu_acc / total_complete_segments
        warnings.append(
            f"Pooled {total_complete_segments} Welch segments across {used_blocks} contiguous "
            f"block(s) ({len(drops)} consistent packet drops)"
        )
    frf = np.divide(svu, suu, out=np.zeros_like(svu), where=suu > 0)
    power = suu * svv
    coh = np.divide(abs(svu) ** 2, power, out=np.zeros_like(suu), where=power > 0)
    coh = np.clip(coh, 0, 1)
    mask = (
        (freqs >= f_min_hz)
        & (freqs <= f_max_hz)
        & (suu > np.finfo(float).eps * suu.max())
        & (coh >= coherence_min)
        & (coh > 0)
    )
    if mask.sum() < 3:
        raise ValueError("Too few coherent frequency bins for a delay fit")
    omega = 2 * np.pi * freqs
    phase = np.unwrap(np.angle(1j * omega * frf))
    w, measured, weights = omega[mask], frf[mask], np.sqrt(coh[mask])
    # Unreliable bins between accepted frequencies must not introduce phase wraps.
    phase[mask] = np.unwrap(np.angle(1j * w * measured))
    slope_delay = -float(np.polyfit(w, phase[mask], 1, w=weights)[0])

    def errors(params):
        mass, damping, delay = params
        model = np.exp(-1j * w * delay) / (1j * w * mass + damping)
        error = weights * (model - measured)
        return np.concatenate((error.real, error.imag))

    max_effective = (max_delay_steps + 0.5) * dt
    initial_delay = np.clip(slope_delay, 0, max_effective)
    initial_mass = np.median(1 / (w * abs(measured)))
    fit = least_squares(
        errors,
        x0=[initial_mass, 0.0, initial_delay],
        bounds=([np.finfo(float).tiny, 0, 0], [np.inf, np.inf, max_effective]),
        x_scale="jac",
        gtol=1e-12,
    )
    if not fit.success:
        raise ValueError(f"Complex FRF fit failed to converge: {fit.message}")
    mass, damping, effective = map(float, fit.x)
    corrected = effective - 0.5 * dt
    if fit.active_mask[2] or corrected < -0.25 * dt:
        warnings.append("Effective delay near the fit boundary, check the lag range and model")
    if total_complete_segments < 2:
        warnings.append("Only one complete Welch window, coherence may be unreliable")
    return ChirpLatencyResult(
        freqs_hz=freqs,
        frf_complex=frf,
        coherence=coh,
        fit_mask=mask,
        unwrapped_phase_rad=phase,
        effective_delay_s=effective,
        zoh_corrected_delay_s=corrected,
        phase_slope_delay_s=slope_delay,
        delay_steps=round(corrected / dt),
        m_eff=mass,
        b_eff=damping,
        fit_rmse=float(np.sqrt(fit.fun @ fit.fun / coh[mask].sum())),
        warnings=warnings,
    )
