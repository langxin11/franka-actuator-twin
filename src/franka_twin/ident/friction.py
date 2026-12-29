"""Offline identification of joint friction from synchronized 1 kHz Runs."""

from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import lsq_linear, nnls
from scipy.signal import savgol_filter

from franka_twin.core.run import RunData, check_run_continuity
from franka_twin.ident.latency import (
    _array,
    _command_alpha,
    _filter_commands,
    _integer,
    _sliding,
)

FrictionModelName = Literal["M0", "M1", "M2", "M3", "M4", "M5"]

FRICTION_MODELS: dict[FrictionModelName, str] = {
    "M0": "Frictionless baseline",
    "M1": "MuJoCo native symmetric Coulomb + viscous damping",
    "M2": "MuJoCo native Coulomb + polynomial damping (dof_damping and dof_dampingpoly)",
    "M3": "Asymmetric directional Coulomb + viscous friction",
    "M4": "Symmetric Stribeck friction with velocity weakening",
    "M5": "Dynamic and static friction networks (training requires [neural] extra)",
}

_H = 0.001
_SCALE = np.array([5, 30, 10, 16, 3, 3, 1])
M5_PLANT_KEYS = ("feature_version", "cg_scale", "v_transition", "dynamic", "static")
M5_DIRECTION_THRESHOLD = 0.002


def run_data_fingerprint(run: RunData) -> str:
    """Identify duplicate training signals independently of names and clock origins."""
    digest = hashlib.sha256()
    for key in ("q", "dq", "tau_cmd"):
        values = np.ascontiguousarray(run.arrays[key], dtype="<f8")
        digest.update(f"{key}{values.shape}".encode())
        digest.update(values.tobytes())
    return digest.hexdigest()


def _window_fingerprints(run, width=250):
    # Analytic command-only traces lack measured torques. Run v2 requires tau_J.
    if "tau_J" not in run.arrays or len(run.arrays["q"]) < width:
        return
    rows = np.column_stack([run.arrays[k] for k in ("q", "dq", "tau_J")]).astype("<f8")
    rows = np.round(rows, decimals=8)
    rows[rows == 0] = 0.0  # Canonicalize signed zeros before hashing.
    # Hash rows once. Stride one detects arbitrary crop offsets, including one tick.
    digests = memoryview(b"".join(hashlib.sha256(row).digest() for row in rows))
    for i in range(len(rows) - width + 1):
        yield hashlib.sha256(digests[32 * i : 32 * (i + width)]).digest()


def assert_disjoint_splits(train_runs, val_runs=(), test_runs=()) -> None:
    """Reject shared identities, whole Runs and overlapping measured subwindows."""
    seen = {}
    windows = {}
    for split, runs in (("train", train_runs), ("val", val_runs), ("test", test_runs)):
        for run in runs:
            for field, value in (
                ("experiment_id", run.meta.get("experiment_id")),
                ("fingerprint", run_data_fingerprint(run)),
            ):
                if value is None or value == "":
                    continue
                owner = seen.setdefault((field, str(value)), split)
                if owner != split:
                    raise ValueError(f"Duplicate {field} across {owner} and {split}: {value}")
            for digest in _window_fingerprints(run):
                owner = windows.setdefault(digest, split)
                if owner != split:
                    raise ValueError(f"Duplicate window fingerprint across {owner} and {split}")


@dataclass(frozen=True)
class ContaminationReport:
    """Frame masks across all axes. Counts refer to raw events before propagation."""

    mask: np.ndarray
    command_mask: np.ndarray
    reason_counts: dict[str, int]
    contaminated_fraction: float


def detect_contaminated_samples(
    run: RunData,
    *,
    delay_steps=0,
    max_delta_tau=1.0,
    rate_eps=1e-4,
    torque_limits=None,
    filter_margin=6,
) -> ContaminationReport:
    """Exclude command responses from k+L through k+L+margin, within the same clock block."""
    _integer("delay_steps", delay_steps)
    _integer("filter_margin", filter_margin)
    if not np.isfinite(rate_eps) or rate_eps < 0:
        raise ValueError("rate_eps must be finite and nonnegative")
    arrays, n = run.arrays, run.num_samples
    u = np.asarray(arrays["tau_cmd"], float)
    if not n or u.shape != (n, 7):
        raise ValueError("Expected nonempty (N, 7) tau_cmd")
    bad = np.zeros(n, bool)
    for key, data in arrays.items():
        values = np.asarray(data)
        if values.shape[:1] != (n,):
            raise ValueError(f"Inconsistent length for {key}")
        if key == "tau_J_d" and values.shape != u.shape:
            raise ValueError("tau_J_d must match tau_cmd")
        bad |= ~np.isfinite(values.reshape(n, -1)).all(axis=1)

    rate = np.zeros(n, bool)
    limit = np.zeros(n, bool)
    if max_delta_tau is not None:
        delta = np.broadcast_to(np.asarray(max_delta_tau, float), (7,))
        if not np.isfinite(delta).all() or np.any(delta <= rate_eps):
            raise ValueError("max_delta_tau must be finite and exceed rate_eps")
        if "tau_J_d" in arrays:
            desired = np.asarray(arrays["tau_J_d"], float)
            with np.errstate(invalid="ignore"):
                rate = (np.abs(u - desired) >= delta - rate_eps).any(axis=1)
    if torque_limits is not None:
        limits = np.broadcast_to(np.asarray(torque_limits, float), (7,))
        if not np.isfinite(limits).all() or np.any(limits <= 0):
            raise ValueError("torque_limits must be positive and finite")
        limit = (np.abs(u) >= limits).any(axis=1)

    command = rate | limit | ~np.isfinite(u).all(axis=1)
    if "tau_J_d" in arrays:
        command |= ~np.isfinite(arrays["tau_J_d"]).all(axis=1)
    mask = bad.copy()
    for start, end in check_run_continuity(arrays).contiguous_blocks:
        events = start + np.flatnonzero(command[start:end]) + delay_steps
        events = events[events < end]
        # Difference array for the union of overlapping response intervals.
        change = np.zeros(end - start + 1, int)
        change[events - start] += 1
        np.add.at(change, np.minimum(events + filter_margin + 1, end) - start, -1)
        mask[start:end] |= change[:-1].cumsum() > 0
    counts = dict(
        rate_limit=int(rate.sum()), torque_limit=int(limit.sum()), nonfinite=int(bad.sum())
    )
    return ContaminationReport(mask, command, counts, float(mask.mean()))


@dataclass(frozen=True)
class RestBreakawayData:
    """One row per hold or confirmed release, with signed resistance in N m."""

    joint_index: np.ndarray
    is_breakaway: np.ndarray
    y_signed: np.ndarray
    features: np.ndarray  # q/2, last significant direction, (c+g)/scale


@dataclass(frozen=True)
class FrictionWindowDataset:
    """Rows are individual joint windows. Indices refer to the original Run and left tick."""

    run_index: np.ndarray
    start_index: np.ndarray
    joint_index: np.ndarray
    v_win: np.ndarray
    q_win: np.ndarray
    c_plus_g_win: np.ndarray
    sigma: np.ndarray
    y_signed: np.ndarray
    armature: np.ndarray
    bias_torque: np.ndarray
    delay_steps: int
    rest: RestBreakawayData
    contamination_reports: list[ContaminationReport]
    metadata: dict

    @property
    def y_mag(self):
        return self.sigma * self.y_signed

    @property
    def q_bar(self):
        return self.q_win.mean(axis=1)

    @property
    def c_plus_g_bar(self):
        return self.c_plus_g_win.mean(axis=1)


def _intervals(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges.reshape(-1, 2)


def _ranges(run, report, delay):
    """Intersect clean blocks with usable segments and their allowed command history."""
    clean = ~report.mask
    segments = run.segments or [{}]
    for seg in segments:
        start, end = seg.get("start", 0), seg.get("end", len(clean))
        history = seg.get("contiguous_start", 0)
        if not 0 <= history <= start < end <= len(clean):
            raise ValueError("Invalid segment interval or contiguous_start")
        if not seg.get("usable", True):
            clean[start:end] = False
    for a, b in check_run_continuity(run.arrays).contiguous_blocks:
        for lo, hi in _intervals(clean[a:b]) + a:
            for seg in segments:
                if not seg.get("usable", True):
                    continue
                history = max(lo, seg.get("contiguous_start", lo))
                start = max(seg.get("start", lo), history + delay)
                end = min(hi, seg.get("end", hi))
                if start < end:
                    yield start, end, history


@dataclass
class _Block:
    run_index: int
    start: int
    history: int
    q: np.ndarray
    v: np.ndarray
    ref: np.ndarray | None
    p: np.ndarray
    net: np.ndarray
    cg: np.ndarray
    direct: np.ndarray | None

    def balance(self, i, width, j):
        """Mean resistance before subtracting the rotor and bias."""
        n = i + width
        return self.net[i:n, j].mean() - (self.p[n, j] - self.p[i, j]) / (width * _H)


def _blocks(
    runs,
    reports,
    rb,
    reg,
    delay,
    *,
    smooth=False,
    direct=False,
    min_width=1,
    rest_only=False,
    command_alpha=1.0,
):
    for r, (run, report) in enumerate(zip(runs, reports, strict=True)):
        data = run.arrays
        for key in ("q", "dq", "dq_ref") if "dq_ref" in data else ("q", "dq"):
            if np.shape(data.get(key)) != (run.num_samples, 7):
                raise ValueError(f"Expected (N, 7) {key}")
        for start, end, history in _ranges(run, report, delay):
            v = np.asarray(data["dq"][start:end], float)
            # Avoid a second rigid-body pass for purely dynamic blocks.
            if rest_only and not np.any(abs(v) < 0.001):
                continue
            if smooth:
                if len(v) < 12 + min_width + 1:
                    warnings.warn(
                        "Skipping short block after Savitzky-Golay trimming",
                        RuntimeWarning,
                        stacklevel=3,
                    )
                    continue
                v = savgol_filter(v, 11, 3, axis=0)[6:-6]
                start += 6
                end -= 6
            if len(v) < 2:
                continue
            q = np.asarray(data["q"][start:end], float)
            ref = (
                data["dq_ref"][start:end]
                if run.meta.get("reference_active") and "dq_ref" in data
                else None
            )
            # Warm the LPF before slicing off the lag and velocity smoothing margins.
            commands = np.asarray(data["tau_cmd"][history : end - delay], float)
            u = _filter_commands(commands, command_alpha)[start - delay - history :]
            p, net, cg = (np.empty_like(v) for _ in range(3))
            residual = np.empty_like(v[:-1]) if direct else None
            for k, (x, speed) in enumerate(zip(q, v, strict=True)):
                mass = rb.mass_matrix(x)
                p[k] = mass @ speed
                g = rb.gravity(x)
                cfg = g if reg is None else reg.gravity(x)
                if hasattr(rb, "bias_forces"):
                    cg[k] = rb.bias_forces(x, speed)
                elif hasattr(rb, "coriolis"):
                    cg[k] = g + rb.coriolis(x, speed)
                else:
                    # Constant-inertia test models may omit the zero Coriolis term.
                    cg[k] = g
                net[k] = u[k] + (cfg - g) + rb.kinetic_energy_grad_q(x, speed)
                if direct and k + 1 < len(v):
                    residual[k] = u[k] + cfg - cg[k] - mass @ ((v[k + 1] - speed) / _H)
            if not all(np.isfinite(x).all() for x in (p, net, cg)):
                raise ValueError("Nonfinite rigid-body dynamics")
            yield _Block(r, start, history, q, v, ref, p, net, cg, residual)


def _vector(value, name):
    return np.zeros(7) if value is None else _array(name, value, (7,)).copy()


def _rotor(value):
    a = _vector(value, "armature")
    if (a < 0).any():
        raise ValueError("armature must be nonnegative")
    return a


def _rest_samples(blocks, armature, bias, slope, center):
    rows = []
    for block in blocks:
        v = median_filter(block.v, size=(5, 1), mode="nearest")
        for j, speed in enumerate(v.T):
            # Use only near-zero observations to estimate the stationary noise floor.
            quiet = abs(speed[abs(speed) < 0.001])
            enter = max(0.0002, np.percentile(quiet, 95) if quiet.size else 0)
            leave = max(0.001, 2 * enter)
            rest = np.zeros(len(speed), bool)
            last = np.zeros(len(speed))
            for k, s in enumerate(speed):
                rest[k] = abs(s) <= enter or (k > 0 and rest[k - 1] and abs(s) < leave)
                last[k] = np.sign(s) if abs(s) > M5_DIRECTION_THRESHOLD else last[k - 1]

            for a, b in _intervals(rest):
                # A hold needs 11 resting states. For release, exclude the first
                # accelerating interval and require three consecutive moving states.
                windows = [(i, 10, 0) for i in range(a, b - 10, 10)]
                if b - a >= 6 and b + 3 <= len(speed):
                    direction = np.sign(speed[b])
                    if np.all(direction * speed[b : b + 3] >= leave):
                        windows.append((b - 6, 5, direction))
                for i, w, direction in windows:
                    q = block.q[i : i + w, j].mean()
                    cg = block.cg[i : i + w, j].mean()
                    y = block.balance(i, w, j) - bias[j] - slope[j] * (q - center[j])
                    y -= armature[j] * (block.v[i + w, j] - block.v[i, j]) / (w * _H)
                    if direction and direction * y <= 0:
                        continue
                    rows.append((j, bool(direction), y, q / 2, last[i], cg / _SCALE[j]))
    data = np.asarray(rows, float).reshape(-1, 6)
    return RestBreakawayData(
        data[:, 0].astype(int), data[:, 1].astype(bool), data[:, 2], data[:, 3:]
    )


def detect_rest_and_breakaway(
    runs,
    rb_model,
    *,
    reg_rb_model=None,
    delay_steps=0,
    armature=None,
    bias_torque=None,
) -> RestBreakawayData:
    """Use raw dynamics and an independent five-tick median detector."""
    runs = list(runs)
    reports = [
        detect_contaminated_samples(r, delay_steps=delay_steps, max_delta_tau=None) for r in runs
    ]
    blocks = _blocks(runs, reports, rb_model, reg_rb_model, delay_steps, rest_only=True)
    return _rest_samples(
        blocks, _rotor(armature), _vector(bias_torque, "bias_torque"), np.zeros(7), np.zeros(7)
    )


def _window_indices(block, width, stride, threshold, history=0):
    first = max(0, block.history + history - block.start)
    if len(block.v) <= first + width:
        return
    moving = _sliding(block.v, width, threshold)
    for row, j in np.argwhere(moving[first::stride]):
        yield first + row * stride, j


def _iv_armature(blocks):
    """Pool projected impulses across local position bins, separately by direction."""
    groups = [{} for _ in range(7)]
    for block in blocks:
        if block.ref is None:
            continue
        for i, j in _window_indices(block, 40, 6, 0.045):
            n = i + 40
            q = block.q[i:n, j]
            key = (np.sign(block.v[i, j]), np.floor(q.mean() / 0.15))
            groups[j].setdefault(key, []).append(
                (
                    40 * _H,
                    block.q[n, j] - q[0],
                    block.ref[n, j] - block.ref[i, j],
                    block.v[n, j] - block.v[i, j],
                    block.balance(i, 40, j) * 40 * _H,
                )
            )
    armature = np.zeros(7)
    for j, bins in enumerate(groups):
        residuals = []
        for rows in bins.values():
            if len(rows) < 6:
                continue
            values = np.asarray(rows)
            design, rhs = values[:, :2], values[:, 2:]
            residuals.append(rhs - design @ np.linalg.lstsq(design, rhs, rcond=None)[0])
        if not residuals:
            raise ValueError(f"J{j + 1}: insufficient local windows for IV armature")
        z, dv, impulse = np.concatenate(residuals).T
        denominator = z @ dv
        norm = np.linalg.norm(z) * np.linalg.norm(dv)
        if abs(denominator) < 1e-6 or abs(denominator) < 0.1 * norm:
            raise ValueError(f"J{j + 1}: weak IV reference for armature")
        armature[j] = (z @ impulse) / denominator
        if not np.isfinite(armature[j]) or armature[j] <= 0:
            raise ValueError(f"J{j + 1}: IV armature must be positive")
    return armature


def _joint_armature(blocks, bias):
    """Non-overlapping 40 ms inverse dynamics windows with two free bias terms."""
    samples = [[] for _ in range(7)]
    for block in blocks:
        for i, j in _window_indices(block, 40, 40, 0.012, history=25):
            v = block.v[i : i + 40, j]
            samples[j].append(
                (
                    block.q[i : i + 40, j].mean(),
                    (block.v[i + 40, j] - v[0]) / (40 * _H),
                    np.sign(v[0]),
                    v.mean(),
                    block.direct[i : i + 40, j].mean() - bias[j],
                )
            )
    armature, slope, center = np.zeros((3, 7))
    for j, rows in enumerate(samples):
        q, accel, sign, v, y = np.asarray(rows).reshape(-1, 5).T
        if len(np.unique(sign)) != 2:
            raise ValueError(f"J{j + 1}: armature needs bidirectional sliding")
        center[j] = q.mean()
        x = np.column_stack((np.ones(len(q)), q - center[j], accel, sign, v))
        if np.linalg.matrix_rank(x) < 5:
            raise ValueError(f"J{j + 1}: rank-deficient armature design")
        result = lsq_linear(x, y, bounds=([-np.inf, -np.inf, 0, 0, 0], np.inf), method="bvls")
        if not result.success:
            raise ValueError(f"J{j + 1}: armature regression failed")
        bias[j] += result.x[0]
        slope[j], armature[j] = result.x[1:3]
    return armature, slope, center


def _sliding_bias(joint_index, v_win, y_signed):
    """Fit a constant offset alongside symmetric Coulomb and viscous friction."""
    bias = np.zeros(7)
    mean_velocity = v_win.mean(axis=1)
    for j in range(7):
        use = joint_index == j
        v = mean_velocity[use]
        if not (np.any(v > 0) and np.any(v < 0)):
            continue
        design = np.column_stack((np.ones_like(v), np.sign(v), v))
        coefficients, _, rank, _ = np.linalg.lstsq(design, y_signed[use], rcond=None)
        if rank == 3:
            bias[j] = coefficients[0]
    return bias


def build_friction_windows(
    runs,
    rb_model,
    *,
    reg_rb_model=None,
    delay_steps=0,
    window_steps=40,
    stride_steps=10,
    vel_threshold=0.012,
    smooth_velocity=True,
    armature=None,
    estimate_armature=False,
    max_delta_tau=None,
    torque_limits=None,
    bias_torque=None,
    estimate_bias: bool = False,
    command_lpf_cutoff_hz: float | None = None,
) -> FrictionWindowDataset:
    """Extract signed momentum labels and per-tick features from independent Runs.

    Without reg_rb_model the physical and registered gravity are assumed equal.
    Supply the bare model for a physically loaded, unregistered tool.
    Use armature="iv" to require active velocity references. When estimating
    bias, supply only training runs and reuse the fitted bias for replay.
    """
    _integer("window_steps", window_steps, 1)
    _integer("stride_steps", stride_steps, 1)
    _integer("delay_steps", delay_steps)
    alpha = _command_alpha(command_lpf_cutoff_hz, _H)
    if not np.isfinite(vel_threshold) or vel_threshold < 0:
        raise ValueError("vel_threshold must be finite and nonnegative")
    if estimate_armature and armature is not None:
        raise ValueError("Cannot specify both fixed and estimated armature")
    if estimate_bias and bias_torque is not None:
        raise ValueError("Cannot combine explicit bias_torque with estimate_bias=True")
    require_iv = isinstance(armature, str) and armature == "iv"
    estimate_armature = estimate_armature or require_iv
    rotor = _rotor(None if require_iv else armature)
    bias = _vector(bias_torque, "bias_torque")
    runs = list(runs)
    reports = [
        detect_contaminated_samples(
            run, delay_steps=delay_steps, max_delta_tau=max_delta_tau, torque_limits=torque_limits
        )
        for run in runs
    ]
    iv = any(run.meta.get("reference_active") and "dq_ref" in run.arrays for run in runs)
    if require_iv and not iv:
        raise ValueError("IV armature requires an active dq_ref in training runs")
    args = runs, reports, rb_model, reg_rb_model, delay_steps
    blocks = list(
        _blocks(
            *args,
            command_alpha=alpha,
            smooth=smooth_velocity,
            direct=estimate_armature and not iv,
            min_width=min(window_steps, 40) if estimate_armature else window_steps,
        )
    )
    slope, center = np.zeros((2, 7))
    method = "fixed"
    if estimate_armature:
        if iv:
            method = "IV"
            rotor = _iv_armature(blocks)
        else:
            method = "NNLS"
            rotor, slope, center = _joint_armature(blocks, bias)
            if estimate_bias:
                # Fit the intercept on sliding windows instead of using the joint fit's offset.
                bias.fill(0)

    rows, velocity, position, forces = [], [], [], []
    w = window_steps
    for block in blocks:
        for i, j in _window_indices(block, w, stride_steps, vel_threshold):
            q = block.q[i : i + w, j]
            v = block.v[i : i + w, j]
            accel = (block.v[i + w, j] - v[0]) / (w * _H)
            y = (
                block.balance(i, w, j)
                - rotor[j] * accel
                - bias[j]
                - slope[j] * (q.mean() - center[j])
            )
            rows.append((block.run_index, block.start + i, j, np.sign(v.mean()), y))
            velocity.append(v)
            position.append(q)
            forces.append(block.cg[i : i + w, j])
    data = np.asarray(rows, float).reshape(-1, 5)
    run_index, start_index, joint_index = data[:, :3].astype(int).T
    v_win = np.asarray(velocity).reshape(-1, w)
    y_signed = data[:, 4]
    bias_source = "explicit" if bias_torque is not None else "zero"
    if estimate_bias:
        bias = _sliding_bias(joint_index, v_win, y_signed)
        y_signed -= bias[joint_index]
        bias_source = "training_ols_intercept"
    raw = _blocks(*args, rest_only=True, command_alpha=alpha) if smooth_velocity else blocks
    rest = _rest_samples(raw, rotor, bias, slope, center)
    metadata = dict(
        armature_method=method,
        command_lpf_cutoff_hz=command_lpf_cutoff_hz,
        bias_source=bias_source,
        bias_slope=slope.tolist(),
        q_star=center.tolist(),
        window_steps=int(w),
        stride_steps=int(stride_steps),
        fingerprints=[run_data_fingerprint(run) for run in runs],
    )
    return FrictionWindowDataset(
        run_index,
        start_index,
        joint_index,
        v_win,
        np.asarray(position).reshape(-1, w),
        np.asarray(forces).reshape(-1, w),
        data[:, 3],
        y_signed,
        rotor,
        bias,
        int(delay_steps),
        rest,
        reports,
        metadata,
    )


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError("M5 requires PyTorch. Install the optional [neural] extra.") from exc
    return torch


def _networks(torch):
    nn = torch.nn

    def network(inputs, outputs):
        return nn.Sequential(
            nn.Linear(inputs, 12), nn.Tanh(), nn.Linear(12, outputs), nn.Softplus()
        )

    return nn.ModuleDict(
        {
            "dynamic": nn.ModuleList(network(4, 1) for _ in range(7)),
            "static": nn.ModuleList(network(3, 2) for _ in range(7)),
        }
    )


def validate_m5_params(params: dict | None) -> dict:
    """Validate an M5 replay bundle and return independent float64 arrays."""

    def array(value, name, shape):
        try:
            data = np.asarray(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid M5 {name}") from exc
        if data.shape != shape or data.dtype.kind not in "iuf":
            raise ValueError(f"M5 {name} must be numeric with shape {shape}")
        data = data.astype(np.float64)
        if not np.isfinite(data).all():
            raise ValueError(f"M5 {name} must be finite")
        return data

    if not isinstance(params, dict) or params.keys() != set(M5_PLANT_KEYS):
        raise ValueError(f"Invalid M5 friction_params: expected exactly {M5_PLANT_KEYS}")
    version = params["feature_version"]
    if isinstance(version, bool) or not isinstance(version, (int, np.integer)) or version != 1:
        raise ValueError("M5 feature_version must be 1")
    scale = array(params["cg_scale"], "cg_scale", (7,))
    transition = float(array(params["v_transition"], "v_transition", ()))
    if np.any(scale <= 0) or transition <= 0:
        raise ValueError("M5 cg_scale and v_transition must be positive")
    result = dict(feature_version=1, cg_scale=scale, v_transition=transition)
    for name, inputs, outputs in (("dynamic", 4, 1), ("static", 3, 2)):
        net = params[name]
        shapes = {
            "w1": (7, 12, inputs),
            "b1": (7, 12),
            "w2": (7, outputs, 12),
            "b2": (7, outputs),
        }
        if not isinstance(net, dict) or net.keys() != shapes.keys():
            raise ValueError(f"Invalid M5 {name} keys: expected {tuple(shapes)}")
        result[name] = {
            key: array(net[key], f"{name}.{key}", shape) for key, shape in shapes.items()
        }
    return result


def _export_m5_network(axes):
    def stack(layer, attr):
        return np.stack([getattr(axis[layer], attr).detach().cpu().numpy() for axis in axes])

    return dict(
        w1=stack(0, "weight"), b1=stack(0, "bias"), w2=stack(2, "weight"), b2=stack(2, "bias")
    )


def _json_path(path):
    path = Path(path)
    return path if path.suffix == ".json" else path / "friction.json"


@dataclass(frozen=True)
class FrictionFitResult:
    """Classical parameter vectors or a pair of seven-axis neural module lists."""

    model_name: FrictionModelName
    params: dict
    armature: np.ndarray
    bias_torque: np.ndarray
    delay_steps: int
    train_window_counts: np.ndarray
    train_rmse_per_joint: np.ndarray
    degraded_joints: list[int]
    warnings: list[str]
    metadata: dict

    def to_plant_friction_params(self) -> dict:
        if self.model_name == "M5":
            if isinstance(self.params, dict):
                return validate_m5_params(self.params)
            if not isinstance(self.params, _torch().nn.ModuleDict):
                raise ValueError("Expected an M5 ModuleDict or replay parameters")
            return validate_m5_params(
                {
                    "feature_version": 1,
                    "cg_scale": _SCALE,
                    "v_transition": 0.005,
                    "dynamic": _export_m5_network(self.params["dynamic"]),
                    "static": _export_m5_network(self.params["static"]),
                }
            )
        return {key: value.copy() for key, value in self.params.items()}

    def save(self, path) -> None:
        """Save to a JSON file or directory. Only manage the matching weights sidecar."""
        path = _json_path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        weights = path.with_suffix(".pt")
        info = dict(vars(self), metadata=self.metadata.copy())
        for key in ("armature", "bias_torque", "train_window_counts"):
            info[key] = info[key].tolist()
        info["train_rmse_per_joint"] = [
            float(x) if np.isfinite(x) else None for x in self.train_rmse_per_joint
        ]
        if self.model_name == "M5":
            _torch().save(self.params.state_dict(), weights)
            info["metadata"]["weights_sha256"] = hashlib.sha256(weights.read_bytes()).hexdigest()
            info["params"] = {}
        else:
            info["params"] = {key: value.tolist() for key, value in self.params.items()}
        path.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if self.model_name != "M5":
            weights.unlink(missing_ok=True)

    @classmethod
    def load(cls, path) -> FrictionFitResult:
        path = _json_path(path)
        info = json.loads(path.read_text(encoding="utf-8"))
        for key in ("armature", "bias_torque", "train_rmse_per_joint", "train_window_counts"):
            info[key] = np.asarray(info[key], int if key == "train_window_counts" else float)
        if info["model_name"] == "M5":
            torch = _torch()
            weights = path.with_suffix(".pt")
            if (
                hashlib.sha256(weights.read_bytes()).hexdigest()
                != info["metadata"]["weights_sha256"]
            ):
                raise ValueError("M5 weight digest mismatch")
            nets = _networks(torch)
            nets.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            info["params"] = nets.eval()
        else:
            info["params"] = {
                key: np.asarray(value, float) for key, value in info["params"].items()
            }
        return cls(**info)


_KEYS = {
    "M0": (),
    "M1": ("coulomb", "viscous"),
    "M2": ("coulomb", "viscous", "d2", "d3"),
    "M3": ("coulomb_neg", "viscous_neg", "coulomb_pos", "viscous_pos"),
    "M4": ("coulomb", "stribeck_delta", "v_stribeck", "viscous"),
}


def _classical(name, s, sign, y, grid):
    """Return ordered parameters, predicted window magnitudes and coverage issues."""
    if name == "M0":
        return (), np.zeros_like(y), []
    x = np.column_stack((np.ones(len(y)), s.mean(axis=1)))
    issues = []
    if name in ("M1", "M2"):
        if name == "M2":
            x = np.column_stack((x, (s**2).mean(axis=1), (s**3).mean(axis=1)))
        if np.linalg.matrix_rank(x) < x.shape[1]:
            issues.append("rank-deficient speed design")
        beta = nnls(x, y)[0]
        return beta, x @ beta, issues
    if name == "M3":
        params, pred = [], np.empty_like(y)
        for direction in (-1, 1):
            use = sign == direction
            if use.sum() < 2 or np.linalg.matrix_rank(x[use]) < 2:
                beta = nnls(x, y)[0]
                issues.append(f"direction {direction:+d} lacks speed coverage, using M1")
            else:
                beta = nnls(x[use], y[use])[0]
            params.extend(beta)
            pred[use] = x[use] @ beta
        return params, pred, issues

    best = np.inf
    for vs in grid:
        decay = np.exp(-((s / vs) ** 2)).mean(axis=1)
        design = np.column_stack((x[:, 0], decay, x[:, 1]))
        beta, error = nnls(design, y)
        if error < best:
            best, params, pred = error, (*beta[:2], vs, beta[2]), design @ beta
            rank = np.linalg.matrix_rank(design)
    if params[2] in (grid[0], grid[-1]):
        issues.append("Stribeck speed on grid boundary")
    if rank < 3 or min(params[:2]) < 1e-8:
        issues.append("degenerate Stribeck fit")
    return params, pred, issues


def _fit_neural(dataset, seed, epochs, lr, metadata):
    torch = _torch()
    _integer("epochs", epochs, 1)
    if not np.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be positive and finite")
    rest = dataset.rest
    for j in range(7):
        static = rest.joint_index == j
        releases = rest.y_signed[static & rest.is_breakaway]
        if not (
            np.any(dataset.joint_index == j)
            and np.any(static & ~rest.is_breakaway)
            and np.any(releases > 0)
            and np.any(releases < 0)
        ):
            raise ValueError(f"J{j + 1}: M5 requires sliding, holds and bidirectional breakaway")

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        nets = _networks(torch)
    loss = torch.nn.HuberLoss(delta=0.05)
    errors, contexts = [], []
    for j in range(7):
        dyn, stat = nets["dynamic"][j], nets["static"][j]
        use = dataset.joint_index == j
        velocity = dataset.v_win[use]
        q = dataset.q_win[use] / 2
        cg = dataset.c_plus_g_win[use] / _SCALE[j]
        x = tensor(np.stack((q, np.sign(velocity), cg, abs(velocity)), axis=-1))
        y = tensor(dataset.y_mag[use])
        # Retain representative measured contexts for offline symmetric approximation.
        indices = np.linspace(0, len(y) - 1, min(32, len(y)), dtype=int)
        contexts.append(np.column_stack((q.mean(1), cg.mean(1)))[indices].tolist())
        static = rest.joint_index == j
        z = tensor(rest.features[static])
        force = tensor(rest.y_signed[static])
        release = torch.as_tensor(rest.is_breakaway[static])
        optimizer = torch.optim.Adam([*dyn.parameters(), *stat.parameters()], lr=lr)
        for _ in range(epochs):
            optimizer.zero_grad()
            pred = dyn(x).squeeze(-1).mean(dim=1)
            bounds = stat(z)
            bound = torch.where(force < 0, bounds[:, 0], bounds[:, 1])
            diff = bound - force.abs()
            objective = (
                loss(pred, y)
                + loss(diff[release], torch.zeros_like(diff[release]))
                + loss(torch.relu(-diff[~release]), torch.zeros_like(diff[~release]))
                + 1e-4 * bounds.mean()
            )
            if not torch.isfinite(objective):
                raise ValueError(f"J{j + 1}: nonfinite M5 training loss")
            objective.backward()
            optimizer.step()
        with torch.no_grad():
            error = dyn(x).squeeze(-1).mean(dim=1) - y
            if not torch.isfinite(error).all() or not torch.isfinite(stat(z)).all():
                raise ValueError(f"J{j + 1}: nonfinite M5 outputs")
            errors.append(float(error.square().mean().sqrt()))
    metadata.update(
        seed=int(seed), feature_version=1, contexts=contexts, epochs=int(epochs), lr=float(lr)
    )
    return nets.eval(), np.asarray(errors)


def fit_friction_model(
    model_name: FrictionModelName,
    dataset: FrictionWindowDataset,
    *,
    seed=0,
    epochs=250,
    lr=1e-2,
    stribeck_grid=None,
) -> FrictionFitResult:
    """Fit each axis independently using the same window mask for every candidate."""
    if model_name not in FRICTION_MODELS:
        raise ValueError(f"Unknown friction model {model_name}")
    counts = np.bincount(dataset.joint_index, minlength=7)
    metadata = dataset.metadata.copy()
    metadata["speed_range"] = []
    for j in range(7):
        speed = abs(dataset.v_win[dataset.joint_index == j])
        metadata["speed_range"].append(
            [float(speed.min()), float(speed.max())] if speed.size else None
        )
    degraded, notes = [], []
    if model_name == "M5":
        params, errors = _fit_neural(dataset, seed, epochs, lr, metadata)
    else:
        grid = None
        if model_name == "M4":
            grid = (
                np.r_[np.geomspace(0.002, 0.3, 24), np.geomspace(0.36, 1.0, 6)]
                if stribeck_grid is None
                else np.asarray(stribeck_grid, float)
            )
            if grid.ndim != 1 or not grid.size or not np.isfinite(grid).all() or np.any(grid <= 0):
                raise ValueError("stribeck_grid needs positive finite velocities")
            grid = np.unique(grid)
            metadata["stribeck_grid"] = grid.tolist()
        params = {key: np.zeros(7) for key in _KEYS[model_name]}
        errors = np.full(7, np.nan)
        for j in range(7):
            use = dataset.joint_index == j
            if not counts[j]:
                degraded.append(j)
                notes.append(f"J{j + 1}: no sliding windows")
                if model_name == "M4":
                    params["v_stribeck"][j] = 0.05
                continue
            y = dataset.y_mag[use]
            values, pred, issues = _classical(
                model_name, abs(dataset.v_win[use]), dataset.sigma[use], y, grid
            )
            for key, value in zip(params, values, strict=True):
                params[key][j] = value
            errors[j] = np.sqrt(np.mean((pred - y) ** 2))
            if issues:
                degraded.append(j)
                notes.extend(f"J{j + 1}: {issue}" for issue in issues)
    return FrictionFitResult(
        model_name,
        params,
        dataset.armature.copy(),
        dataset.bias_torque.copy(),
        dataset.delay_steps,
        counts,
        errors,
        degraded,
        notes,
        metadata,
    )


def fit_friction_suite(
    dataset: FrictionWindowDataset,
    models=("M0", "M1", "M2", "M3", "M4"),
    **kwargs,
) -> dict[FrictionModelName, FrictionFitResult]:
    return {name: fit_friction_model(name, dataset, **kwargs) for name in models}


def _magnitudes(result, j, speed):
    """Evaluate undiscounted sliding magnitudes over directions and measured contexts."""
    name, p = result.model_name, result.params
    if name == "M0":
        return np.zeros((1, len(speed)))
    if name == "M3":
        return np.stack(
            [p[f"coulomb_{side}"][j] + p[f"viscous_{side}"][j] * speed for side in ("neg", "pos")]
        )
    if name == "M5":
        torch = _torch()
        contexts = np.asarray(result.metadata["contexts"][j])
        q, direction, s = np.meshgrid(contexts[:, 0], [-1, 1], speed, indexing="ij")
        cg = np.broadcast_to(contexts[:, 1, None, None], s.shape)
        x = np.stack((q, direction, cg, s), axis=-1)
        with torch.no_grad():
            return (
                p["dynamic"][j](torch.tensor(x, dtype=torch.float32))
                .numpy()
                .reshape(-1, len(speed))
            )
    force = p["coulomb"][j] + p["viscous"][j] * speed
    if name == "M2":
        force += p["d2"][j] * speed**2 + p["d3"][j] * speed**3
    if name == "M4":
        force += p["stribeck_delta"][j] * np.exp(-((speed / p["v_stribeck"][j]) ** 2))
    return force[None, :]


def _interval_force_per_speed(result, j, speed, lower):
    """Bound F(s)/s from below on each (left, right], including the first interval."""
    left, right = speed[:-1], speed[1:]
    p = result.params
    if result.model_name == "M2":
        # c/s decreases, while the polynomial part increases from its exact limit.
        return p["coulomb"][j] / right + p["viscous"][j] + p["d2"][j] * left + p["d3"][j] * left**2
    if result.model_name == "M5":
        # Tanh and Softplus are 1-Lipschitz. Bound changes for every saved context.
        net = p["dynamic"][j]
        first = net[0].weight.detach().numpy()[:, 3].astype(float)
        last = net[2].weight.detach().numpy()[0].astype(float)
        lipschitz = np.abs(last) @ np.abs(first)
        return np.maximum(0, lower[1:] - lipschitz * (right - left)) / right
    # Both directional affine branches and the Stribeck law have decreasing F(s)/s.
    return lower[1:] / right


def fit_franky_symmetric_approximation(
    result: FrictionFitResult,
    *,
    discount=0.5,
    velocity_max=1.5,
    velocity_epsilon=0.03,
) -> dict:
    """Bound symmetric compensation up to each axis's approved speed.

    RMSE uses uniform speeds across both directions and all sampled neural contexts.
    """
    if not 0 < discount <= 0.85:
        raise ValueError("discount must be in (0, 0.85]")
    if not np.isfinite(velocity_epsilon) or velocity_epsilon < 0.02:
        raise ValueError("velocity_epsilon must be finite and >= 0.02 rad/s")
    limits = np.asarray(velocity_max, float)
    if limits.ndim == 0:
        limits = np.full(7, limits)
    if limits.shape != (7,) or not np.isfinite(limits).all() or np.any(limits <= 0):
        raise ValueError("velocity_max must be a positive finite scalar or seven-vector")
    if result.model_name != "M5":
        for key in _KEYS[result.model_name]:
            values = _array(key, result.params[key], (7,))
            if np.any(values < 0) or (key == "v_stribeck" and np.any(values == 0)):
                raise ValueError(f"Invalid friction parameter {key}")
    coulomb, viscous, cap, rmse = np.zeros((4, 7))
    for j, limit in enumerate(limits):
        # Keep the uniform fit and error metric independent of the logarithmic guard grid.
        linear = np.linspace(0, limit, 4001)
        fit_speed = linear[::8]
        speed = np.unique(np.r_[linear, np.geomspace(min(1e-6, limit), limit, 2049)])
        forces = _magnitudes(result, j, speed)
        if not np.isfinite(forces).all() or (forces < 0).any():
            raise ValueError("Expected finite nonnegative friction magnitudes")
        lower = forces.min(axis=0)
        fit_forces = discount * forces[:, np.searchsorted(speed, fit_speed)]
        if result.model_name == "M1":
            fc, b = (discount * result.params[key][j] for key in ("coulomb", "viscous"))
        else:
            x = np.column_stack((np.ones_like(fit_speed), fit_speed))
            fc, b = nnls(x, fit_forces.min(axis=0))[0]
        if fc == b == 0:
            rmse[j] = np.sqrt(np.mean(fit_forces**2))
            continue
        output = fc * np.tanh(speed / velocity_epsilon) + b * speed
        active = output > 0
        scale = np.min(discount * lower[active] / output[active], initial=1.0)
        # For M1 the exact discounted coefficients already bound tanh by one.
        if result.model_name != "M1":
            floor = discount * _interval_force_per_speed(result, j, speed, lower)
            # tanh(s/eps)/s decreases. Its maximum on each interval is at the
            # left endpoint, with limit 1/eps at zero. This also covers grid gaps.
            slope = fc / velocity_epsilon + b
            s = speed[1:-1]
            ceiling = np.r_[slope, fc * np.tanh(s / velocity_epsilon) / s + b]
            scale = np.min(floor / ceiling, initial=scale)
            if lower[0] == 0:
                scale = min(scale, floor.min() / slope)
        scale *= 1 - 1e-12
        coulomb[j], viscous[j] = scale * fc, scale * b
        cap[j] = coulomb[j] + viscous[j] * limit
        output = coulomb[j] * np.tanh(fit_speed / velocity_epsilon) + viscous[j] * fit_speed
        rmse[j] = np.sqrt(np.mean((output - fit_forces) ** 2))
    return dict(
        coulomb=coulomb,
        viscous=viscous,
        max_torque=cap,
        velocity_epsilon=float(velocity_epsilon),
        rmse_per_joint=rmse,
    )
