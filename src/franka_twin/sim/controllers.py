"""Offline joint torque laws. Gravity compensation belongs to the plant."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from franka_twin.robot.safety import DEFAULT_JOINT_DAMPING
from franka_twin.sim.dynamics import RigidBodyModel, _vector


@dataclass(frozen=True)
class JointImpedanceConfig:
    """Paired joint limits enable repulsion. Position error clipping is optional."""

    stiffness: np.ndarray
    damping: np.ndarray
    lower_joint_limits: np.ndarray | None = None
    upper_joint_limits: np.ndarray | None = None
    joint_limit_activation_distance: float = 0.1
    joint_limit_stiffness: float = 4.0
    joint_limit_damping: float = 1.0
    joint_limit_max_torque: float = 5.0
    constant_torque_offset: np.ndarray | None = None
    compensate_coriolis: bool = False
    max_delta_tau: float = 1.0
    friction_comp: dict | None = None
    max_position_error: float | None = None


class _TorqueController:
    def __init__(self, rb_model, compensate_coriolis, max_delta_tau):
        if compensate_coriolis and rb_model is None:
            raise ValueError("Coriolis compensation requires rb_model")
        self._rb = rb_model if compensate_coriolis else None
        self._delta = _vector(max_delta_tau, "max_delta_tau", nonnegative=True)
        self._last = np.zeros(7)

    def reset(self, tau_J_d=None) -> None:
        self._last = np.zeros(7) if tau_J_d is None else _vector(tau_J_d, "tau_J_d")

    def _limit(self, torque, tau_J_d):
        previous = self._last if tau_J_d is None else _vector(tau_J_d, "tau_J_d")
        self._last = previous + np.clip(torque - previous, -self._delta, self._delta)
        return self._last.copy()


class JointImpedanceController(_TorqueController):
    """Use measured velocity for friction feedforward and raw angles for feedback.

    friction_comp takes coulomb, viscous, max_torque and velocity_epsilon (rad/s).
    The rate limit is per sample, relative to tau_J_d or the last returned command.
    """

    def __init__(self, config: JointImpedanceConfig, rb_model: RigidBodyModel | None = None):
        super().__init__(rb_model, config.compensate_coriolis, config.max_delta_tau)
        self.config = config
        self._kp = _vector(config.stiffness, "stiffness", nonnegative=True)
        self._kd = _vector(config.damping, "damping", nonnegative=True)
        self._offset = _vector(
            0 if config.constant_torque_offset is None else config.constant_torque_offset,
            "constant_torque_offset",
        )
        self._limits = None
        if config.lower_joint_limits is not None and config.upper_joint_limits is not None:
            lo = _vector(config.lower_joint_limits, "lower_joint_limits")
            hi = _vector(config.upper_joint_limits, "upper_joint_limits")
            if np.any(lo >= hi):
                raise ValueError("Joint lower limits must be below upper limits")
            self._limits = lo, hi
        for name in (
            "joint_limit_activation_distance",
            "joint_limit_stiffness",
            "joint_limit_damping",
            "joint_limit_max_torque",
            "max_position_error",
        ):
            value = getattr(config, name)
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError(f"Invalid {name}")
        self._friction = None
        params = config.friction_comp
        if params is not None:
            self._friction = tuple(
                _vector(params[k], k, nonnegative=True)
                for k in ("coulomb", "viscous", "max_torque")
            )
            self._eps = max(float(params.get("velocity_epsilon", params.get("eps", 0.02))), 1e-9)
            if not np.isfinite(self._eps):
                raise ValueError("Invalid velocity_epsilon")

    def _repulsion(self, q, v):
        cfg = self.config
        lo, hi = self._limits
        distance = cfg.joint_limit_activation_distance
        # Only oppose motion toward a limit. Allow unimpeded retreat.
        lower = lo + distance - q
        upper = q - (hi - distance)
        push = np.where(
            lower > 0,
            cfg.joint_limit_stiffness * lower - cfg.joint_limit_damping * np.minimum(v, 0),
            0,
        )
        push -= np.where(
            upper > 0,
            cfg.joint_limit_stiffness * upper + cfg.joint_limit_damping * np.maximum(v, 0),
            0,
        )
        return np.clip(push, -cfg.joint_limit_max_torque, cfg.joint_limit_max_torque)

    def compute_torque(
        self, q_raw, dq, q_ref, dq_ref=None, tau_ff=None, *, tau_J_d=None
    ) -> np.ndarray:
        q, v = _vector(q_raw, "q_raw"), _vector(dq, "dq")
        error = _vector(q_ref, "q_ref") - q
        cap = self.config.max_position_error
        if cap is not None:
            error = np.clip(error, -cap, cap)
        vd = 0 if dq_ref is None else _vector(dq_ref, "dq_ref")
        torque = self._kp * error + self._kd * (vd - v) + self._offset
        if tau_ff is not None:
            torque += _vector(tau_ff, "tau_ff")
        if self._limits is not None:
            torque += self._repulsion(q, v)
        if self._friction is not None:
            fc, viscous, limit = self._friction
            torque += np.clip(fc * np.tanh(v / self._eps) + viscous * v, -limit, limit)
        if self._rb is not None:
            torque += self._rb.coriolis(q, v)
        return self._limit(torque, tau_J_d)


class TorqueStopController(_TorqueController):
    """Blend the initial readback into damping, with a per-sample slew limit.

    Call reset(tau_J_d) on entry or supply the initial readback on the first tick.
    The first tick is at t=0. Pass elapsed_s for externally clocked playback.
    """

    def __init__(
        self,
        damping=None,
        ramp_duration: float = 0.2,
        velocity_epsilon: float = 0.02,
        max_duration: float = 2.0,
        compensate_coriolis: bool = False,
        max_delta_tau: float = 1.0,
        *,
        rb_model: RigidBodyModel | None = None,
        dt: float = 0.001,
    ):
        super().__init__(rb_model, compensate_coriolis, max_delta_tau)
        self.damping = _vector(
            DEFAULT_JOINT_DAMPING if damping is None else damping, "damping", nonnegative=True
        )
        if (
            not np.isfinite([ramp_duration, velocity_epsilon, max_duration, dt]).all()
            or min(ramp_duration, velocity_epsilon, max_duration) < 0
            or dt <= 0
        ):
            raise ValueError("Invalid stop timing or velocity threshold")
        self.ramp_duration = ramp_duration
        self.velocity_epsilon = velocity_epsilon
        self.max_duration = max_duration
        self.dt = dt
        self.reset()

    def reset(self, tau_J_d=None) -> None:
        super().reset(tau_J_d)
        self._initial = None if tau_J_d is None else self._last.copy()
        self._tick = 0
        self.motion_finished = False

    def compute_torque(self, q_raw, dq, elapsed_s=None, *, tau_J_d=None) -> np.ndarray:
        t = self._tick * self.dt if elapsed_s is None else elapsed_s
        if not np.isfinite(t) or t < 0:
            raise ValueError("Invalid elapsed_s")
        v = _vector(dq, "dq")
        if self._initial is None:
            self._initial = self._last if tau_J_d is None else _vector(tau_J_d, "tau_J_d")
        target = -self.damping * v
        if self._rb is not None:
            target += self._rb.coriolis(q_raw, v)
        alpha = 1.0 if t >= self.ramp_duration else t / self.ramp_duration
        torque = (1 - alpha) * self._initial + alpha * target
        if t >= self.max_duration or (alpha == 1 and np.max(np.abs(v)) < self.velocity_epsilon):
            self.motion_finished = True
        self._tick += 1
        return self._limit(torque, tau_J_d)
