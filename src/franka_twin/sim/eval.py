"""Offline torque, open-loop and closed-loop scores for synchronized Run v2 data."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from franka_twin.core.run import RunData, check_run_continuity
from franka_twin.ident.latency import _filter_commands
from franka_twin.sim.controllers import JointImpedanceConfig, JointImpedanceController
from franka_twin.sim.plant import ActuatorPlant, PlantConfig


def geodesic_rotation_error_deg(R_a, R_b) -> float:
    """SO(3) distance, using the skew part for accuracy near zero and pi."""
    a, b = np.asarray(R_a, dtype=float), np.asarray(R_b, dtype=float)
    if a.shape != (3, 3) or b.shape != (3, 3) or not np.isfinite([a, b]).all():
        raise ValueError("Expected two finite 3x3 rotation matrices")
    r = a.T @ b
    sine = np.linalg.norm(r - r.T) / np.sqrt(8)
    cosine = np.clip((np.trace(r) - 1) / 2, -1, 1)
    return float(np.rad2deg(np.arctan2(sine, cosine)))


def grouped_joint_summary(values_7, *, rms=True) -> dict:
    """Pool per-axis RMSE by root mean square, or per-axis MAE by mean."""
    values = np.asarray(values_7, dtype=float)
    if values.shape != (7,) or not np.isfinite(values).all():
        raise ValueError("Expected seven finite joint scores")

    def pool(x):
        return float(np.sqrt(np.mean(x**2)) if rms else np.mean(x))

    return dict(
        per_joint=values.tolist(),
        j1_j4=pool(values[:4]),
        j5_j7=pool(values[4:]),
        all_7=pool(values),
    )


def _rmse(errors):
    return grouped_joint_summary(np.sqrt(np.mean(np.square(errors), axis=0)))


@dataclass(frozen=True)
class L1Result:
    rmse_nm: dict | None
    valid_windows: int
    total_windows: int
    excluded_fraction: float


@dataclass(frozen=True)
class Segment:
    """Half-open scored range, with the earliest permitted historical command."""

    start: int
    end: int
    history_start: int
    coverage: float

    @property
    def num_samples(self):
        return self.end - self.start


@dataclass(frozen=True)
class L2Result:
    segment: Segment | None
    horizons: dict[int, dict]
    window_mae_deg: dict | None
    full_valid_duration_s: float
    full_failure_reason: str | None
    contiguous_block_count: int = 0
    eligible_block_count: int = 0


@dataclass(frozen=True)
class L3Result:
    scorable: bool
    reason: str | None
    segment: Segment | None = None
    completion_rate: float = 0.0
    q_rmse_deg: dict | None = None
    dq_rmse_rad_s: dict | None = None
    tau_cmd_rmse_nm: dict | None = None
    flange_rmse_mm: float | None = None
    tcp_rmse_mm: float | None = None
    rotation_rms_deg: float | None = None
    rotation_peak_deg: float | None = None


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _segments(run, delay, dt):
    """Intersect usable annotations with measured clock blocks and mode boundaries."""
    a, n = run.arrays, run.num_samples
    report = check_run_continuity(a, dt_nominal=dt)
    cuts = {start for start, _ in report.contiguous_blocks} | {n}
    if "robot_mode" in a:
        cuts.update(np.flatnonzero(np.diff(a["robot_mode"])) + 1)
    # Adjacent phases sharing a history origin can be replayed together.
    # An unusable interval always breaks history, including overlapping annotations.
    origins = np.full(n, -1, dtype=int)
    excluded = np.zeros(n, dtype=bool)
    for seg in run.segments or [{}]:
        start, end = seg.get("start", 0), seg.get("end", n)
        history = seg.get("contiguous_start", start)
        if not 0 <= history <= start < end <= n:
            raise ValueError("Invalid segment bounds")
        if seg.get("usable", True):
            origins[start:end] = np.maximum(origins[start:end], history)
        else:
            excluded[start:end] = True
            cuts.update((start, end))
    origins[excluded] = -1
    cuts = sorted(cuts)
    blocks = []
    for left, right in zip(cuts, cuts[1:]):
        boundaries = np.flatnonzero(np.diff(origins[left:right])) + left + 1
        bounds = [left, *boundaries.tolist(), right]
        for start, end in zip(bounds, bounds[1:]):
            if origins[start] < 0:
                continue
            history = max(left, int(origins[start]))
            first = max(start, history + delay)
            if end - first >= 2:
                blocks.append(Segment(first, end, history, (end - first) / n))
    return blocks


class _Replay:
    """One model and its recorded inputs. The live plant resets only at replay starts."""

    def __init__(self, run, config, dt, *, common_delay=None):
        if not np.isclose(config.dt, dt, rtol=0, atol=1e-12):
            raise ValueError("Plant dt must match dt_nominal")
        self.a = run.arrays
        self.dt, self.delay = dt, config.delay_steps
        self.plant = plant = ActuatorPlant(config)
        self.blocks = _segments(run, self.delay if common_delay is None else common_delay, dt)
        self.longest = max(self.blocks, key=lambda block: block.num_samples, default=None)
        for key in ("q", "dq", "tau_cmd"):
            if self.a[key].shape != (run.num_samples, 7):
                raise ValueError(f"{key} must have shape (N, 7)")
        self.q = self.a["q"] + plant._offset
        self.v = self.a["dq"]
        self.u = self.a["tau_cmd"]
        if config.enforce_torque_limits:
            self.u = np.where(
                np.isfinite(self.u), np.clip(self.u, -plant._limits, plant._limits), np.nan
            )
        # These checks include the recorded right endpoint, even if simulation stays safe.
        lo, hi = plant.model.jnt_range.T
        self.failures = {}
        for k in np.flatnonzero(((self.q < lo) | (self.q > hi)).any(axis=1)):
            self.failures[k] = "Recorded joint limit violation"
        for key in ("q", "dq", "tau_cmd"):
            for k in np.flatnonzero(~np.isfinite(self.a[key]).all(axis=1)):
                self.failures[k] = f"Non-finite recorded {key}"
        for block in self.blocks:
            for k in range(block.start, block.end):
                if k not in self.failures:
                    _, pairs = plant.true_rb.check_self_collision(self.q[k])
                    if any(dist < -1e-4 for _, _, dist in pairs):
                        self.failures[k] = "Recorded penetrating self-contact"

    def filtered(self, block):
        """Row i is LPF output after i commands since history_start, before delay."""
        commands = self.u[block.history_start : block.end]
        out = np.zeros((len(commands) + 1, 7))
        out[1:] = _filter_commands(commands, self.plant.filter_alpha)
        return out

    def reset(self, start, filtered, block=None):
        if start in self.failures:
            raise RuntimeError(self.failures[start])
        i = start - self.delay
        self.plant.reset(
            self.q[start],
            self.v[start],
            command_history=self.u[i:start],
            filter_state=filtered[i - (block or self.longest).history_start],
        )
        if self.plant.failure_reason:
            raise RuntimeError(self.plant.failure_reason)

    def advance(self, k, cmd):
        self.plant.step(cmd)
        if self.plant.failure_reason:
            raise RuntimeError(self.plant.failure_reason)
        if k + 1 in self.failures:
            raise RuntimeError(self.failures[k + 1])


def _l1_windows(replay, width, stride):
    _positive_int(width, "window_steps")
    _positive_int(stride, "stride_steps")
    p, h = replay.plant, replay.dt
    windows = {}
    for block in replay.blocks:
        if block.num_samples <= width:
            continue
        filtered = replay.filtered(block)
        impulse = np.full((block.num_samples - 1, 7), np.nan)
        for i, k in enumerate(range(block.start, block.end)):
            if k in replay.failures:
                continue
            q, v = replay.q[k], replay.v[k]
            rb = p.true_rb
            bias = rb.bias_forces(q, v)
            if any(c.efc_address >= 0 or c.dist < -1e-4 for c in rb.data.contact):
                if i:
                    impulse[i - 1] = np.nan
                continue
            if k + 1 == block.end or k + 1 in replay.failures:
                continue
            u = filtered[k - block.history_start - replay.delay + 1]
            if not np.isfinite(u).all():
                continue
            g_cfg = p.reg_rb.gravity(replay.a["q"][k])
            mass = rb._mass_matrix() + np.diag(p.model.dof_armature)
            f = p.predict_step_friction(q, v, u, g_cfg)
            # Discrete impulse balance at the left endpoint, including the rotor once.
            impulse[i] = h * (u + g_cfg - bias - p._bias - f) - mass @ (replay.v[k + 1] - v)
        for i in range(0, block.num_samples - width, stride):
            sample = impulse[i : i + width]
            if np.isfinite(sample).all():
                windows[block.start + i] = sample.sum(axis=0) / (width * h)
    return windows


def _l1_summary(run, windows, width, stride):
    # Count potential windows before cuts, history requirements and constraint masks.
    valid = len(windows)
    total = max(valid, len(range(0, run.num_samples - width, stride)))
    return L1Result(
        _rmse(list(windows.values())) if valid else None,
        valid,
        total,
        1 - valid / total if total else 1.0,
    )


def evaluate_l1_torque(
    run: RunData, plant_config: PlantConfig, *, window_steps=40, stride_steps=10, dt_nominal=0.001
) -> L1Result:
    """Pool signed window-mean torque residuals across all usable continuous segments."""
    windows = _l1_windows(_Replay(run, plant_config, dt_nominal), window_steps, stride_steps)
    return _l1_summary(run, windows, window_steps, stride_steps)


def _open_loop(replay, start, end, filtered, block=None):
    """Compare k+1 after applying u[k]. Return the valid prefix and first failure."""
    errors = []
    k = start
    try:
        replay.reset(start, filtered, block)
        for k in range(start, end - 1):
            replay.advance(k, replay.u[k])
            errors.append(np.abs(np.rad2deg(replay.plant.data.qpos - replay.q[k + 1])))
    except (RuntimeError, ValueError, FloatingPointError) as exc:
        return errors, f"Window {start}, step {k}: {exc}"
    return errors, None


def _l2(replay, horizons_ms, stride):
    _positive_int(stride, "window_stride")
    horizons_ms = tuple(dict.fromkeys(horizons_ms))
    h = replay.dt
    steps = {}
    for ms in (*horizons_ms, 1000):
        _positive_int(ms, "horizon in ms")
        count = ms / (1000 * h)
        if ms > 1000 or not np.isclose(count, round(count), rtol=0, atol=1e-9):
            raise ValueError("Horizons must be whole ticks within one second")
        steps[ms] = round(count)
    width = steps[1000]
    total_starts = eligible_blocks = 0
    endpoints = {ms: [] for ms in horizons_ms}
    failures = {ms: [] for ms in horizons_ms}
    full_windows = []
    duration, reason = 0.0, "No usable continuous segment"
    for block in replay.blocks:
        starts = range(block.start, block.end - width, stride)
        if not starts and block is not replay.longest:
            continue
        filtered = replay.filtered(block)
        if starts:
            eligible_blocks += 1
            total_starts += len(starts)
        for start in starts:
            errors, failure = _open_loop(replay, start, start + width + 1, filtered, block)
            if len(errors) == width:
                full_windows.append(np.mean(errors, axis=0))
            for ms in horizons_ms:
                if len(errors) >= steps[ms]:
                    endpoints[ms].append(errors[steps[ms] - 1])
                else:
                    failures[ms].append(failure)
        # The uninterrupted rollout shares L3's segment, even for a sub-second run.
        if block is replay.longest:
            errors, reason = _open_loop(replay, block.start, block.end, filtered, block)
            duration = len(errors) * h

    horizons = {}
    for ms, values in endpoints.items():
        mae = None
        if values and len(values) == total_starts:
            mae = grouped_joint_summary(np.mean(values, axis=0), rms=False)
        horizons[ms] = dict(
            completed=len(values),
            total=total_starts,
            endpoint_mae_deg=mae,
            failure_reasons=failures[ms],
        )
    window_mae = None
    if full_windows and len(full_windows) == total_starts:
        window_mae = grouped_joint_summary(np.mean(full_windows, axis=0), rms=False)
    return L2Result(
        replay.longest,
        horizons,
        window_mae,
        duration,
        reason,
        contiguous_block_count=len(replay.blocks),
        eligible_block_count=eligible_blocks,
    )


def evaluate_l2_open_loop(
    run: RunData,
    plant_config: PlantConfig,
    *,
    horizons_ms=(100, 500, 1000),
    window_stride=1000,
    dt_nominal=0.001,
) -> L2Result:
    """Score independent one-second replays and a separate uninterrupted rollout."""
    return _l2(_Replay(run, plant_config, dt_nominal), horizons_ms, window_stride)


def _reference_issue(run, controller_config, allow_unverified_reference):
    if "q_ref" not in run.arrays:
        return "Missing q_ref"
    if run.meta.get("reference_active") is not True and not allow_unverified_reference:
        return "Missing synchronized reference evidence (reference_active is not True)"
    if controller_config is None:
        return "Missing controller_config"
    for key in ("q_ref", "dq_ref", "tau_ff", "tau_J_d"):
        if key in run.arrays and run.arrays[key].shape != (run.num_samples, 7):
            return f"Invalid {key} shape"
    return None


def _l3(replay, controller_config, tcp_offset_flange_m, *, q_history=None):
    block = replay.longest
    if block is None:
        return L3Result(False, "No usable continuous segment")
    tcp = None
    if tcp_offset_flange_m is not None:
        tcp = np.asarray(tcp_offset_flange_m, dtype=float)
        if tcp.shape != (3,) or not np.isfinite(tcp).all():
            raise ValueError("Expected a finite three-vector for tcp_offset_flange_m")
    p, a = replay.plant, replay.a
    ctrl = JointImpedanceController(controller_config, rb_model=p.reg_rb)
    q_errors, v_errors, cmd_errors = [], [], []
    flange, tool, angles = [], [], []
    start, k = block.start, block.start
    try:
        replay.reset(start, replay.filtered(block))
        if "tau_J_d" in a:
            previous = a["tau_J_d"][start]
        else:
            previous = replay.u[start - 1] if start > block.history_start else p.tau_J_d
        for k in range(start, block.end):
            if q_history is not None:
                q_history.append(p.q_raw.copy())
            cmd = ctrl.compute_torque(
                p.q_raw,
                p.dq,
                a["q_ref"][k],
                a["dq_ref"][k] if "dq_ref" in a else None,
                a["tau_ff"][k] if "tau_ff" in a else None,
                tau_J_d=previous,
            )
            if p.config.enforce_torque_limits:
                cmd = np.clip(cmd, -p._limits, p._limits)
            measured = p.true_rb.flange_pose(replay.q[k])
            predicted = p.true_rb.flange_pose(p.data.qpos)
            delta = predicted[:3, 3] - measured[:3, 3]
            rot, ref = predicted[:3, :3], measured[:3, :3]
            flange.append(1000 * np.linalg.norm(delta))
            if tcp is not None:
                tool.append(1000 * np.linalg.norm(delta + (rot - ref) @ tcp))
            angles.append(geodesic_rotation_error_deg(ref, rot))
            q_errors.append(np.rad2deg(p.data.qpos - replay.q[k]))
            v_errors.append(p.dq - replay.v[k])
            cmd_errors.append(cmd - a["tau_cmd"][k])
            if k + 1 < block.end:
                replay.advance(k, cmd)
                previous = p.tau_J_d
    except (RuntimeError, ValueError, FloatingPointError) as exc:
        return L3Result(False, f"Step {k}: {exc}", block, (k - start) / (block.num_samples - 1))

    def rms(values):
        return float(np.sqrt(np.mean(np.square(values))))

    return L3Result(
        True,
        None,
        block,
        1.0,
        q_rmse_deg=_rmse(q_errors),
        dq_rmse_rad_s=_rmse(v_errors),
        tau_cmd_rmse_nm=_rmse(cmd_errors),
        flange_rmse_mm=rms(flange),
        tcp_rmse_mm=rms(tool) if tool else None,
        rotation_rms_deg=rms(angles),
        rotation_peak_deg=max(angles),
    )


def evaluate_l3_closed_loop(
    run: RunData,
    plant_config: PlantConfig,
    controller_config: JointImpedanceConfig | None,
    *,
    tcp_offset_flange_m=None,
    dt_nominal=0.001,
    allow_unverified_reference=False,
) -> L3Result:
    """Replay synchronized references. The override still requires recorded q_ref."""
    issue = _reference_issue(run, controller_config, allow_unverified_reference)
    if issue:
        return L3Result(False, issue)
    return _l3(_Replay(run, plant_config, dt_nominal), controller_config, tcp_offset_flange_m)


def evaluate_model_suite(
    run: RunData,
    model_configs: Mapping[str, PlantConfig],
    *,
    controller_config: JointImpedanceConfig | None = None,
    tcp_offset_flange_m=None,
    window_steps=40,
    stride_steps=10,
    horizons_ms=(100, 500, 1000),
    window_stride=1000,
    dt_nominal=0.001,
    allow_unverified_reference=False,
    l3_overlays: dict[str, np.ndarray] | None = None,
) -> dict:
    """Compare on common starts and L1 windows. Optionally retain scored L3 trajectories."""
    delay = max(config.delay_steps for config in model_configs.values())
    issue = _reference_issue(run, controller_config, allow_unverified_reference)
    results, windows = {}, {}
    for name, config in model_configs.items():
        replay = _Replay(run, config, dt_nominal, common_delay=delay)
        windows[name] = _l1_windows(replay, window_steps, stride_steps)
        history = [] if l3_overlays is not None else None
        results[name] = {
            "l2": _l2(replay, horizons_ms, window_stride),
            "l3": L3Result(False, issue)
            if issue
            else _l3(replay, controller_config, tcp_offset_flange_m, q_history=history),
        }
        if l3_overlays is not None and results[name]["l3"].scorable:
            l3_overlays[name] = np.stack(history)
    common = sorted(set.intersection(*(set(w) for w in windows.values())))
    for name, values in windows.items():
        selected = {i: values[i] for i in common}
        results[name]["l1"] = _l1_summary(run, selected, window_steps, stride_steps)
    return results
