"""Direct torque simulation with native MuJoCo or coupled dry friction."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

from franka_twin.core.export_load import payload_from_dict
from franka_twin.core.run import DATASET_PATHS, RunData
from franka_twin.ident.friction import (
    M5_DIRECTION_THRESHOLD,
    M5_PLANT_KEYS,
    FrictionModelName,
    validate_m5_params,
)
from franka_twin.robot.runtime import CalibratedParameters
from franka_twin.robot.safety import PayloadSpec, RobotModel
from franka_twin.sim.dynamics import (
    FR3_TORQUE_LIMITS,
    PANDA_TORQUE_LIMITS,
    RigidBodyModel,
    _rigid_body_spec,
    _vector,
)


@dataclass(frozen=True)
class PlantConfig:
    """Simulation parameters in SI units. Coefficients are scalars or seven-vectors.

    friction_params keys by model (missing amplitudes and slopes default to zero):
      M0: none
      M1: coulomb, viscous
      M2: coulomb, viscous, d2, d3 (resistance d2*abs(v)*v + d3*v**3)
      M3: coulomb_neg, viscous_neg, coulomb_pos, viscous_pos
      M4: coulomb, stribeck_delta, v_stribeck (>0, default 0.05 rad/s), viscous
      M5: feature_version, cg_scale, v_transition, dynamic and static network weights

    M3/M4 shift both dry bounds by signed viscous torque at the current speed.
    payload is physical. Only registered_payload contributes to the reported load.
    The optional command filter follows the delay queue. Violations are always
    recorded and halt_on_violation additionally raises at the first unsafe state.
    """

    robot_model: RobotModel = "panda"
    dt: float = 0.001
    delay_steps: int = 0
    friction_model: FrictionModelName = "M3"
    joint_offset_rad: np.ndarray | None = None
    armature: np.ndarray | None = None
    friction_params: dict | None = None
    bias_torque_nm: np.ndarray | None = None
    payload: PayloadSpec | None = None
    registered_payload: PayloadSpec | None = None
    enforce_torque_limits: bool = True
    torque_limits_nm: np.ndarray | None = None
    command_lpf_cutoff_hz: float | None = None
    halt_on_violation: bool = False
    mjcf: Path | None = None


def plant_config_from_params(data: dict[str, Any]) -> PlantConfig:
    """Load a calibration for replay, with physical payload and bare registration."""
    try:
        load = data["payload"]
        payload = None if load is None else payload_from_dict(load)
        # Runtime validation requires an explicit load even for an unloaded arm.
        bundle = CalibratedParameters(
            robot_model=data.get("robot_model", "panda"),
            delay_steps=data["delay_steps"],
            payload=payload or PayloadSpec(0.0, (0.0,) * 3, (0.0,) * 9),
            joint_offset_rad=data["joint_offset_rad"],
            observable_mask=data.get("observable_mask"),
            armature=data.get("armature"),
            friction_model=data["friction_model"],
            friction_params=data["friction_params"],
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid calibration bundle: {exc}") from exc
    if not isinstance(bundle.friction_model, str) or not isinstance(bundle.friction_params, dict):
        raise ValueError("Expected a friction_model name and a friction_params object")
    offsets = bundle.joint_offset_rad
    if bundle.observable_mask is not None:
        offsets = np.where(bundle.observable_mask, offsets, 0.0)
    return PlantConfig(
        robot_model=bundle.robot_model,
        delay_steps=bundle.delay_steps,
        armature=bundle.armature,
        payload=payload,
        joint_offset_rad=offsets,
        friction_model=bundle.friction_model,
        friction_params=bundle.friction_params,
        bias_torque_nm=data.get("bias_torque_nm"),
        command_lpf_cutoff_hz=data.get("command_lpf_cutoff_hz"),
    )


def box_qp_kkt_residual(M, w, f, lower, upper) -> float:
    """Infinity norm of the projected gradient, including box feasibility."""
    f = np.asarray(f, dtype=float)
    grad = np.linalg.solve(M, f - w)
    return float(np.max(np.abs(f - np.clip(f - grad, lower, upper))))


def solve_friction_box_qp(M, w, lower, upper, *, tol=1e-11, max_iter=500) -> np.ndarray:
    """Minimize (f-w)' inv(M) (f-w) / 2 over a box for SPD mass M.

    A feasible active-set method. For fixed bounds A the free gradient vanishes,
    so M[A,A] grad[A] = f[A]-w[A]. This avoids forming the inverse or treating
    the axes as independent. Fixed-width coordinates never leave the active set.
    """
    M = np.asarray(M, dtype=float)
    w, lo, hi = np.broadcast_arrays(*[np.asarray(x, dtype=float) for x in (w, lower, upper)])
    if w.ndim != 1 or not w.size or M.shape != (w.size, w.size) or np.any(lo > hi):
        raise ValueError("Incompatible mass matrix, torque or bounds")
    if not np.isfinite([w, lo, hi]).all() or not np.isfinite(M).all() or tol <= 0:
        raise ValueError("Expected finite QP inputs and positive tolerance")

    f = np.clip(w, lo, hi)
    if np.array_equal(f, w) or np.array_equal(lo, hi):
        return f
    active = (f != w) | (lo == hi)
    for _ in range(max_iter):
        grad = np.zeros_like(w)
        grad[active] = np.linalg.solve(M[np.ix_(active, active)], (f - w)[active])
        target = w + M @ grad
        target[active] = f[active]
        blocked = (target < lo) | (target > hi)
        if np.any(blocked):
            # Walk to the first blocking bound and add it to the working set.
            bound = np.clip(target, lo, hi)
            steps = np.full_like(w, np.inf)
            steps[blocked] = (bound - f)[blocked] / (target - f)[blocked]
            j = steps.argmin()
            f = np.clip(f + steps[j] * (target - f), lo, hi)
            f[j] = bound[j]
            active[j] = True
            continue

        f = target
        # At a lower bound grad >= 0, at an upper bound grad <= 0.
        violation = np.where(f == lo, -grad, grad)
        violation[lo == hi] = 0
        j = violation.argmax()
        if violation[j] <= tol:
            return f
        active[j] = False
    raise RuntimeError(f"Friction box QP did not converge in {max_iter} iterations")


_FRICTION_KEYS = {
    "M0": (),
    "M1": ("coulomb", "viscous"),
    "M2": ("coulomb", "viscous", "d2", "d3"),
    "M3": ("coulomb_neg", "viscous_neg", "coulomb_pos", "viscous_pos"),
    "M4": ("coulomb", "stribeck_delta", "v_stribeck", "viscous"),
    "M5": M5_PLANT_KEYS,
}


def _friction_parameters(config: PlantConfig) -> dict[str, Any]:
    if config.friction_model not in _FRICTION_KEYS:
        raise ValueError(f"Unsupported friction model {config.friction_model!r}")
    if config.friction_model == "M5":
        return validate_m5_params(config.friction_params)
    keys = _FRICTION_KEYS[config.friction_model]
    values = config.friction_params or {}
    unknown = values.keys() - set(keys)
    if unknown:
        raise ValueError(f"Unknown {config.friction_model} parameters {unknown}")
    params = {}
    for key in keys:
        default = 0.05 if key == "v_stribeck" else 0.0
        params[key] = _vector(values.get(key, default), key, nonnegative=True)
    if "v_stribeck" in params and np.any(params["v_stribeck"] <= 0):
        raise ValueError("v_stribeck must be positive")
    return params


def _m5_forward(net, features):
    """Evaluate seven independent MLPs on (..., joint, feature) inputs."""
    hidden = np.einsum("joi,...ji->...jo", net["w1"], features) + net["b1"]
    np.tanh(hidden, out=hidden)
    x = np.einsum("joi,...ji->...jo", net["w2"], hidden) + net["b2"]
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _has_active_constraint(data: mj.MjData) -> bool:
    """Joint limits and contacts, excluding native frictionloss constraints."""
    return bool(
        mj.mjtConstraint.mjCNSTR_LIMIT_JOINT in data.efc_type
        or any(c.efc_address >= 0 for c in data.contact)
    )


class ActuatorPlant:
    """One step returns the observation at k and advances the plant to k+1.

    reset takes physical joint angles. Logged q is raw and O_T_EE uses the
    physical flange as EE. tau_J is link-side inverse dynamics at the observed
    state using the preceding interval's acceleration (zero on reset).
    """

    def __init__(self, config: PlantConfig, *, initial_q=None):
        self.config = config
        if not np.isfinite(config.dt) or config.dt <= 0:
            raise ValueError("dt must be positive")
        if not isinstance(config.delay_steps, (int, np.integer)) or config.delay_steps < 0:
            raise ValueError("delay_steps must be a nonnegative integer")
        cutoff = config.command_lpf_cutoff_hz
        self.filter_alpha = 1.0
        if cutoff is not None:
            if not np.isfinite(cutoff) or cutoff <= 0:
                raise ValueError("command_lpf_cutoff_hz must be finite and positive")
            ratio = 2 * np.pi * cutoff * config.dt
            self.filter_alpha = ratio / (1 + ratio)
        self._params = _friction_parameters(config)
        self._native = config.friction_model in ("M0", "M1", "M2")
        self._offset = _vector(
            0 if config.joint_offset_rad is None else config.joint_offset_rad, "joint_offset_rad"
        )
        self._bias = _vector(
            0 if config.bias_torque_nm is None else config.bias_torque_nm, "bias_torque_nm"
        )
        armature = _vector(
            0 if config.armature is None else config.armature, "armature", nonnegative=True
        )
        limits = config.torque_limits_nm
        if limits is None:
            limits = PANDA_TORQUE_LIMITS if config.robot_model == "panda" else FR3_TORQUE_LIMITS
        self._limits = _vector(limits, "torque_limits_nm", nonnegative=True)
        self.bare_rb = RigidBodyModel(config.robot_model, mjcf=config.mjcf)
        self.reg_rb = RigidBodyModel(
            config.robot_model, payload=config.registered_payload, mjcf=config.mjcf
        )
        self.true_rb = RigidBodyModel(config.robot_model, payload=config.payload, mjcf=config.mjcf)

        spec = _rigid_body_spec(config.robot_model, config.payload, mjcf=config.mjcf)
        spec.option.timestep = config.dt
        for i, joint in enumerate(spec.joints):
            joint.armature = armature[i]
            if config.friction_model in ("M1", "M2"):
                joint.frictionloss = self._params["coulomb"][i]
                joint.damping[0] = self._params["viscous"][i]
            if config.friction_model == "M2":
                joint.damping[1:] = self._params["d2"][i], self._params["d3"][i]
            motor = spec.add_actuator(
                name=f"motor{i + 1}", target=joint.name, trntype=mj.mjtTrn.mjTRN_JOINT
            )
            motor.set_to_motor()
        self.model = spec.compile()
        self.data = mj.MjData(self.model)
        self._prediction = mj.MjData(self.model)
        self.reset(initial_q)

    def set_registered_payload(self, payload: PayloadSpec | None) -> None:
        """Change only the controller's gravity model, preserving physical state and FIFO."""
        self.reg_rb = RigidBodyModel(
            self.config.robot_model, payload=payload, mjcf=self.config.mjcf
        )
        self.config = replace(self.config, registered_payload=payload)

    def reset(self, q=None, dq=None, *, command_history=None, filter_state=None) -> None:
        """Restore physical state, oldest-first pending commands and previous LPF output."""
        delay = self.config.delay_steps
        history = (
            np.zeros((delay, 7))
            if command_history is None
            else np.array(command_history, dtype=float, copy=True)
        )
        if delay == 0 and history.shape == (0,):
            history = history.reshape(0, 7)
        if history.shape != (delay, 7) or not np.isfinite(history).all():
            raise ValueError(f"command_history must be finite with shape ({delay}, 7)")
        self._u_filt = _vector(0 if filter_state is None else filter_state, "filter_state")
        mj.mj_resetData(self.model, self.data)
        if q is None:
            q = np.deg2rad([0, -45, 0, -135, 0, 90, 45])
        self.data.qpos[:] = _vector(q, "q")
        self.data.qvel[:] = _vector(0 if dq is None else dq, "dq")
        self._tick = 0
        self._queue = deque(history)
        self._last_cmd = history[-1] if delay else np.zeros(7)
        self._last_tau = None
        self._ddq = np.zeros(7)
        self._last_motion_dir = np.zeros(7)
        self.last_friction = np.zeros(7)
        mj.mj_forward(self.model, self.data)
        self._check_state(self.data)

    def _check_state(self, data, *, accumulate=False):
        """Keep violations at either end of the current integration interval."""
        if not accumulate:
            self.limit_violated = self.contact_detected = False
            self.failure_reason: str | None = None
            self.last_friction_valid = True
        lower, upper = self.model.jnt_range.T
        outside = (data.qpos < lower) | (data.qpos > upper)
        self.limit_violated |= bool(outside.any())
        self.contact_detected |= any(c.dist <= 0.0 for c in data.contact)
        if not np.isfinite([data.qpos, data.qvel, data.qacc]).all():
            self.failure_reason = "Non-finite plant state"
        elif self.failure_reason is None:
            if self.limit_violated:
                self.failure_reason = f"Joint limit violated at J{outside.argmax() + 1}"
            elif self.contact_detected:
                self.failure_reason = "Penetrating self-contact"
        # Even a shallow active constraint can contribute to inferred friction.
        if self.failure_reason or _has_active_constraint(data):
            self.last_friction_valid = False
        if self.failure_reason and self.config.halt_on_violation:
            raise RuntimeError(self.failure_reason)

    @property
    def q_raw(self) -> np.ndarray:
        return self.data.qpos - self._offset

    @property
    def dq(self) -> np.ndarray:
        return self.data.qvel.copy()

    @property
    def tau_J_d(self) -> np.ndarray:
        return self._last_cmd.copy()

    def _friction_bounds(self, q, v, bias_forces, *, last_dir=None):
        p = self._params
        if self.config.friction_model == "M5":
            speed = np.abs(v)
            if last_dir is None:
                last_dir = np.where(speed > M5_DIRECTION_THRESHOLD, np.sign(v), 0.0)
            angle = q / 2.0
            cg = bias_forces / p["cg_scale"]
            static = _m5_forward(p["static"], np.column_stack((angle, last_dir, cg)))
            # Batch both sliding directions, independent of the current velocity sign.
            features = np.empty((2, 7, 4))
            features[:, :, 0] = angle
            features[0, :, 1] = -1.0
            features[1, :, 1] = 1.0
            features[:, :, 2] = cg
            features[:, :, 3] = speed
            dynamic = _m5_forward(p["dynamic"], features)[..., 0]
            blend = np.exp(-((v / p["v_transition"]) ** 2))
            bounds = blend * static.T + (1.0 - blend) * dynamic
            # Preserve a strictly positive box width even if Softplus underflows.
            neg, pos = np.maximum(bounds, np.finfo(np.float64).smallest_subnormal)
            return -neg, pos
        if self.config.friction_model == "M3":
            shift = np.where(v < 0, p["viscous_neg"], p["viscous_pos"]) * v
            return shift - p["coulomb_neg"], shift + p["coulomb_pos"]
        shift = p["viscous"] * v
        dry = p["coulomb"] + p["stribeck_delta"] * np.exp(-((v / p["v_stribeck"]) ** 2))
        return shift - dry, shift + dry

    def predict_step_friction(self, q, dq, u_eff, g_cfg) -> np.ndarray:
        """Predict resistance at physical q without advancing the live state or FIFO."""
        if self.config.friction_model == "M0":
            return np.zeros(7)
        data = self._prediction
        mj.mj_resetData(self.model, data)
        data.qpos[:] = _vector(q, "q")
        v = _vector(dq, "dq")
        data.qvel[:] = v
        mj.mj_forward(self.model, data)
        mass = np.empty((7, 7))
        mj.mj_fullM(self.model, data, mass)
        if self._native and _has_active_constraint(data):
            raise RuntimeError("Cannot infer friction under joint limit or contact constraints")
        u, g = _vector(u_eff, "u_eff"), _vector(g_cfg, "g_cfg")
        net = u + g - data.qfrc_bias - self._bias
        if self._native:
            return self._native_friction_step(data, v, u, g, mass, net)
        w = net + mass @ v / self.config.dt
        bounds = self._friction_bounds(data.qpos, v, data.qfrc_bias)
        return solve_friction_box_qp(mass, w, *bounds)

    def _native_friction_step(self, data, v, u_eff, g_cfg, mass, net):
        data.ctrl[:] = u_eff
        data.qfrc_applied[:] = g_cfg - self._bias
        mj.mj_step(self.model, data)
        return net - mass @ ((data.qvel - v) / self.config.dt)

    def _advance(self, v, u_eff, g_cfg, mass, bias_forces):
        h = self.config.dt
        data = self.data
        mass[np.diag_indices(7)] += self.model.dof_armature
        net = u_eff + g_cfg - bias_forces - self._bias
        if self._native:
            self.last_friction = self._native_friction_step(data, v, u_eff, g_cfg, mass, net)
            if _has_active_constraint(data):
                self.last_friction_valid = False
        else:
            data.ctrl[:] = u_eff
            data.qfrc_applied[:] = g_cfg - self._bias
            w = net + mass @ v / h
            if self.config.friction_model == "M5":
                np.sign(v, out=self._last_motion_dir, where=np.abs(v) > M5_DIRECTION_THRESHOLD)
            lower, upper = self._friction_bounds(
                data.qpos, v, bias_forces, last_dir=self._last_motion_dir
            )
            self.last_friction = solve_friction_box_qp(mass, w, lower, upper)
            data.qvel[:] = h * np.linalg.solve(mass, w - self.last_friction)
            data.qpos[:] += h * data.qvel
            data.time += h
        self._ddq = (data.qvel - v) / h
        # mj_step leaves contact geometry at k. Refresh it at k+1 for both integrators.
        if np.isfinite([data.qpos, data.qvel]).all():
            mj.mj_forward(self.model, data)
        self._check_state(data, accumulate=True)

    def observe(self) -> dict[str, Any]:
        """Read state k without advancing the integrator, command queue or filters."""
        frame, _, _ = self._observe()
        return frame

    def _observe(self):
        raw, v = self.q_raw, self.dq
        finite = np.isfinite([self.data.qpos, v, self.data.qacc]).all()
        if finite:
            tau, pose, mass, bias = self.true_rb._step_terms(self.data.qpos, v, self._ddq)
            self._check_state(self.true_rb.data)
        else:
            self._check_state(self.data)
            tau, pose = np.full(7, np.nan), np.full((4, 4), np.nan)
            mass = bias = None
        h = self.config.dt
        t = self._tick * h
        registered = self.config.registered_payload
        load = registered.mass_kg if registered is not None else 0.0
        frame = {
            "t_abs": t,
            "t_rel": t,
            "dt": h,
            "t_robot_ms": round(1000 * t),
            "q": raw,
            "dq": v,
            "tau_J": tau,
            "dtau_J": np.zeros(7) if self._last_tau is None else (tau - self._last_tau) / h,
            "tau_ext": np.zeros(7),
            "O_T_EE": pose.ravel(order="F"),
            "m_ee": 0.0,
            "m_load": load,
            "m_total": load,
            "success_rate": 1.0,
            "robot_mode": 2,
            "tau_J_d": self.tau_J_d,
        }
        return frame, mass, bias

    def step(self, tau_cmd, *, q_ref=None, dq_ref=None, tau_ff=None) -> dict[str, Any]:
        """Clip the command before queuing it. Reference snapshots are log-only."""
        cmd = _vector(tau_cmd, "tau_cmd")
        if self.config.enforce_torque_limits:
            cmd = np.clip(cmd, -self._limits, self._limits)
        frame, mass, bias = self._observe()
        frame.update(
            tau_cmd=cmd.copy(),
            q_ref=np.zeros(7) if q_ref is None else _vector(q_ref, "q_ref"),
            dq_ref=np.zeros(7) if dq_ref is None else _vector(dq_ref, "dq_ref"),
            tau_ff=np.zeros(7) if tau_ff is None else _vector(tau_ff, "tau_ff"),
        )
        if mass is None:
            return frame
        self._queue.append(cmd)
        delayed = self._queue.popleft()
        alpha = self.filter_alpha
        self._u_filt = (1 - alpha) * self._u_filt + alpha * delayed
        self._advance(frame["dq"], self._u_filt, self.reg_rb.gravity(frame["q"]), mass, bias)
        self._last_cmd = cmd
        self._last_tau = frame["tau_J"].copy()
        self._tick += 1
        return frame


def frames_to_run_data(
    frames: Iterable[dict[str, Any]], meta: dict[str, Any], segments: list[dict] | None = None
) -> RunData:
    """Stack synchronized pre-step frames using the Run v2 dataset names."""
    rows = list(frames)
    if not rows:
        raise ValueError("At least one frame is required")
    types = {"t_robot_ms": np.int64, "robot_mode": np.int32}
    arrays = {
        key: np.asarray([row[key] for row in rows], dtype=types.get(key, float))
        for key in DATASET_PATHS
    }
    return RunData(meta=meta, segments=segments or [], arrays=arrays)
