"""Torque-mode excitation protocols for latency, friction, payload, and joint-offset capture."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from franka_twin.robot.safety import RobotModel, get_joint_limits

ExcitationMode = Literal["step", "dwells", "sliding", "fourier"]


@dataclass(frozen=True)
class ExcitationPlan:
    """Declarative specification for a torque-mode identification excitation run."""

    mode: ExcitationMode
    profile_name: str
    duration_s: float
    compensate_coriolis: bool = False
    enable_friction_comp: bool = False
    notes: str = ""


def quintic_blend(t: float, duration_s: float) -> tuple[float, float, float]:
    """Return `(s, s_dot, s_ddot)` for a C2-continuous quintic time scaling."""
    if duration_s <= 0.0:
        raise ValueError("duration_s must be positive")
    if t <= 0.0:
        return 0.0, 0.0, 0.0
    if t >= duration_s:
        return 1.0, 0.0, 0.0
    tau = t / duration_s
    s = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
    s_dot = (30.0 * tau**2 - 60.0 * tau**3 + 30.0 * tau**4) / duration_s
    s_ddot = (60.0 * tau - 180.0 * tau**2 + 120.0 * tau**3) / (duration_s**2)
    return float(s), float(s_dot), float(s_ddot)


def build_resting_torque_step_profile(
    joint_index: int,
    step_torque_nm: float,
    *,
    baseline_s: float = 0.5,
    step_duration_s: float = 0.15,
    dt: float = 0.001,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a deterministic 1 kHz torque-step excitation `(t, tau_ff)` for latency ID."""
    if not 0 <= joint_index < 7:
        raise ValueError(f"joint_index must be in 0..6, got {joint_index}")
    n_base = int(round(baseline_s / dt))
    n_step = int(round(step_duration_s / dt))
    t = np.arange(n_base + n_step, dtype=np.float64) * dt
    tau_ff = np.zeros((len(t), 7), dtype=np.float64)
    tau_ff[n_base:, joint_index] = float(step_torque_nm)
    return t, tau_ff


def _ticks(seconds: float, dt: float, *, optional: bool = False) -> int:
    if not np.isfinite([seconds, dt]).all() or seconds < 0 or dt <= 0:
        raise ValueError("Expected a nonnegative duration and a positive sample period")
    count = round(seconds / dt)
    if count == 0 and not (optional and seconds == 0):
        raise ValueError("Duration is shorter than one sample")
    return count


def _check_axis(joint_index: int, torque: float) -> None:
    if (
        not isinstance(joint_index, (int, np.integer))
        or isinstance(joint_index, bool)
        or not 0 <= joint_index < 7
        or not np.isfinite(torque)
    ):
        raise ValueError("Expected a joint index in 0..6 and finite torque")


def build_safe_step_profile(
    joint_index: int,
    step_torque_nm: float,
    *,
    baseline_s: float = 0.5,
    step_duration_s: float = 0.15,
    ramp_down_s: float = 0.1,
    post_s: float = 0.15,
    dt: float = 0.001,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep the sharp identification edge, then smoothly withdraw feedforward torque."""
    _check_axis(joint_index, step_torque_nm)
    base = _ticks(baseline_s, dt, optional=True)
    end = base + _ticks(step_duration_s, dt)
    ramp = _ticks(ramp_down_s, dt)
    post = _ticks(post_s, dt, optional=True)
    t = np.arange(end + ramp + post) * dt
    tau = np.zeros((len(t), 7))
    tau[base:end, joint_index] = step_torque_nm
    u = np.arange(1, ramp + 1) / ramp
    tau[end : end + ramp, joint_index] = step_torque_nm * (1 - u**3 * (10 - 15 * u + 6 * u**2))
    return t, tau


def _seven(values: np.ndarray, name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=float)
    if vector.shape != (7,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain seven finite values")
    return vector


def build_fourier_trajectory(
    q_center: np.ndarray,
    *,
    duration_s: float = 8.0,
    dt: float = 0.001,
    amplitude: float | np.ndarray = 0.18,
    num_harmonics: int = 5,
    seed: int = 0,
    lower_limits: np.ndarray | None = None,
    upper_limits: np.ndarray | None = None,
    window: Literal["sin4", "flat_top"] = "sin4",
    taper_fraction: float = 0.12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return t, q, dq, ddq on an endpoint-inclusive grid with a C2 envelope.

    Amplitude bounds each joint's excursion. Where a limit is close, scale the
    entire signal and its derivatives together to keep 1% of the clearance.
    For flat_top, taper_fraction sets the duration fraction of each quintic ramp.
    """
    center = _seven(q_center, "q_center")
    n = _ticks(duration_s, dt)
    if not isinstance(num_harmonics, (int, np.integer)) or not 0 < 2 * num_harmonics < n:
        raise ValueError("Expected positive harmonics below Nyquist")
    scale = np.broadcast_to(np.asarray(amplitude, dtype=float), (7,)).copy()
    if not np.isfinite(scale).all() or np.any(scale < 0):
        raise ValueError("amplitude must be finite and nonnegative")
    if lower_limits is not None:
        scale = np.minimum(scale, 0.99 * (center - _seven(lower_limits, "lower_limits")))
    if upper_limits is not None:
        scale = np.minimum(scale, 0.99 * (_seven(upper_limits, "upper_limits") - center))
    if np.any(scale < 0):
        raise ValueError("q_center lies outside joint limits")

    t = np.arange(n + 1) * dt
    rate = np.pi / t[-1]
    if not 0 < taper_fraction <= 0.5:
        raise ValueError("taper_fraction must be in (0, 0.5]")
    if window == "sin4":
        angle = rate * t[:, None]
        sine, cosine = np.sin(angle), np.cos(angle)
        w = sine**4
        dw = 4 * rate * sine**3 * cosine
        ddw = 4 * rate**2 * (3 * sine**2 * cosine**2 - sine**4)
    elif window == "flat_top":
        # Reflect the ramp about the midpoint. Only the first derivative changes sign.
        ramp = taper_fraction * t[-1]
        u = np.minimum(np.minimum(t, t[-1] - t) / ramp, 1.0)[:, None]
        direction = np.where(t[:, None] <= t[-1] / 2, 1.0, -1.0)
        w = u**3 * (10 - 15 * u + 6 * u**2)
        dw = direction * 30 * u**2 * (1 - u)**2 / ramp
        ddw = 60 * u * (1 - u) * (1 - 2 * u) / ramp**2
    else:
        raise ValueError(f"Unknown Fourier window: {window!r}")
    rng = np.random.default_rng(seed)
    signal = np.zeros((len(t), 7))
    velocity = np.zeros_like(signal)
    acceleration = np.zeros_like(signal)
    harmonics = np.arange(1, num_harmonics + 1)
    weights = 1.0 / harmonics
    for k, weight in zip(harmonics, weights / weights.sum()):
        omega = 2 * k * rate
        phase = omega * t[:, None] + rng.uniform(0, 2 * np.pi, 7)
        component = weight * np.sin(phase)
        signal += component
        velocity += weight * omega * np.cos(phase)
        acceleration -= omega**2 * component
    q = center + scale * w * signal
    dq = scale * (dw * signal + w * velocity)
    ddq = scale * (ddw * signal + 2 * dw * velocity + w * acceleration)
    q[[0, -1]] = center
    dq[[0, -1]] = ddq[[0, -1]] = 0
    return t, q, dq, ddq


def build_chirp_torque_profile(
    joint_index: int,
    *,
    amplitude_nm: float = 2.0,
    f_start_hz: float = 0.5,
    f_end_hz: float = 20.0,
    duration_s: float = 8.0,
    baseline_s: float = 0.5,
    taper_s: float = 0.25,
    dt: float = 0.001,
) -> tuple[np.ndarray, np.ndarray]:
    """Logarithmic sine sweep with a quiet baseline and symmetric raised-cosine tapers."""
    _check_axis(joint_index, amplitude_nm)
    base = _ticks(baseline_s, dt, optional=True)
    n = _ticks(duration_s, dt)
    taper = _ticks(taper_s, dt)
    if not 0 < f_start_hz < f_end_hz < 0.5 / dt or 2 * taper > n:
        raise ValueError(
            "Expected increasing positive frequencies below Nyquist and nonoverlapping tapers"
        )
    t = np.arange(base + n + 1) * dt
    local = np.arange(n + 1) * dt
    rate = np.log(f_end_hz / f_start_hz) / local[-1]
    phase = 2 * np.pi * f_start_hz * np.expm1(rate * local) / rate
    window = np.ones(n + 1)
    edge = 0.5 * (1 - np.cos(np.pi * np.arange(taper) / taper))
    window[:taper], window[-taper:] = edge, edge[::-1]
    tau = np.zeros((len(t), 7))
    tau[base:, joint_index] = amplitude_nm * window * np.sin(phase)
    return t, tau


def validate_joint_trajectory(
    q_traj: np.ndarray,
    dq_traj: np.ndarray | None = None,
    *,
    model: RobotModel = "panda",
    margin_rad: float = 0.02,
    max_vel_rad_s: float | np.ndarray | None = None,
) -> tuple[bool, list[str]]:
    """Check every sample against the model limits and optional velocity bounds."""
    issues = []
    try:
        lower, upper = get_joint_limits(model)
        q = np.asarray(q_traj, dtype=float)
        if q.ndim != 2 or q.shape[1] != 7 or not len(q) or not np.isfinite(q).all():
            return False, ["q_traj must be a finite, nonempty (N, 7) array"]
        if not np.isfinite(margin_rad) or margin_rad < 0:
            return False, ["Invalid joint margin"]
        invalid = (q < lower + margin_rad) | (q > upper - margin_rad)
        for joint in np.flatnonzero(invalid.any(axis=0)):
            sample = np.flatnonzero(invalid[:, joint])[0]
            issues.append(f"J{joint + 1} position limit at sample {sample}")
        if dq_traj is None:
            if max_vel_rad_s is not None:
                issues.append("Velocity limits require dq_traj")
        else:
            dq = np.asarray(dq_traj, dtype=float)
            if dq.shape != q.shape or not np.isfinite(dq).all():
                issues.append("dq_traj must be finite and match q_traj")
            elif max_vel_rad_s is not None:
                limit = np.broadcast_to(np.asarray(max_vel_rad_s, dtype=float), (7,))
                if not np.isfinite(limit).all() or np.any(limit <= 0):
                    issues.append("Velocity limits must be finite and positive")
                elif np.any(np.abs(dq) > limit):
                    issues.append("Joint velocity limit exceeded")
    except (TypeError, ValueError) as exc:
        issues.append(str(exc))
    return not issues, issues
