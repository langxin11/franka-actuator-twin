"""Torque-only franky client, snapshot checks and callback-aware tracking."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from franka_twin.core.profile import detect_installed_franky_server_version
from franka_twin.robot.excite import quintic_blend
from franka_twin.robot.recorder import TorqueRunRecorder
from franka_twin.robot.safety import (
    DEFAULT_JOINT_DAMPING,
    DEFAULT_JOINT_STIFFNESS,
    ZERO_LOAD_TOL_KG,
    PayloadSpec,
    RobotModel,
    affine_to_col_major_16,
    assert_bare_desk_load,
    assert_load_readback_matches,
    assert_loopback_host,
    assert_no_double_load,
    extract_active_errors,
    get_joint_limits,
    get_kinematic_limits,
)

DeskLoadMode = Literal["bare-only", "explicit-nonzero", "runtime"]
LoadRegistration = Literal["fci", "desk", "none"]
SessionState = Literal["idle", "running", "stopping", "stop_failed", "stopped"]
_IDLE_MODES = ("RobotMode.Idle", "Idle", "1")


@dataclass(frozen=True)
class RobotSnapshot:
    """A single state read with the end-effector transform in v2 column-major order."""

    robot_mode: str
    current_errors: list[str]
    q: np.ndarray
    dq: np.ndarray
    ee_pos_m: np.ndarray
    m_ee: float
    m_load: float
    m_total: float
    has_errors: bool = False
    last_motion_errors: list[str] = field(default_factory=list)
    O_T_EE: np.ndarray | None = None
    F_x_Cload: np.ndarray | None = None
    I_load: np.ndarray | None = None
    F_x_Cee: np.ndarray | None = None
    I_ee: np.ndarray | None = None
    F_x_Ctotal: np.ndarray | None = None
    I_total: np.ndarray | None = None

    def assert_runtime_load(
        self, registration: LoadRegistration, expected: PayloadSpec | None = None
    ) -> None:
        """Require a consistent total and at most one registered payload source."""
        assert_bare_desk_load(self.m_ee, self.m_load, self.m_total, allow_nonzero=True)
        if registration == "none":
            if self.m_ee > ZERO_LOAD_TOL_KG and self.m_load > ZERO_LOAD_TOL_KG:
                raise RuntimeError("Double load: both Desk m_ee and FCI m_load are non-zero")
            return
        if registration == "fci":
            if self.m_ee > ZERO_LOAD_TOL_KG:
                raise RuntimeError("FCI registration requires zero Desk m_ee")
            mass, com, inertia, other = self.m_load, self.F_x_Cload, self.I_load, self.m_ee
        elif registration == "desk":
            if self.m_load > ZERO_LOAD_TOL_KG:
                raise RuntimeError("Desk registration requires zero FCI m_load")
            mass, com, inertia, other = self.m_ee, self.F_x_Cee, self.I_ee, self.m_load
        else:
            raise ValueError("Invalid load_registration")
        if expected is not None:
            if com is None or inertia is None:
                raise RuntimeError(f"Missing {registration} payload readback")
            # The same tolerances apply to the selected source and the unused channel.
            assert_load_readback_matches(expected, mass, com, inertia, other, self.m_total)


def _vector(value: Any, name: str) -> np.ndarray:
    vector = np.array(value, dtype=np.float64, copy=True)
    if vector.shape != (7,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain seven finite values")
    return vector


class FrankaClient:
    """Safe wrapper around franky.Robot. An injected robot is never constructed here."""

    def __init__(
        self,
        host: str = "172.16.1.2",
        *,
        model: RobotModel = "panda",
        sim: bool = False,
        default_torque_threshold: float = 20.0,
        default_force_threshold: float = 30.0,
        allow_collision_behavior_write: bool = False,
        check_wheel_compat: bool = True,
        robot: Any = None,
    ) -> None:
        self.lower_limits, self.upper_limits = get_joint_limits(model)
        self.host, self.model, self.sim = host, model, sim
        self._injected_robot = robot is not None
        self._is_live_hardware = not sim and not self._injected_robot
        if sim:
            assert_loopback_host(host)
        elif robot is None:
            if allow_collision_behavior_write is not True:
                raise PermissionError(
                    "Constructing franky.Robot writes collision thresholds. "
                    "Explicitly set allow_collision_behavior_write=True to authorize this."
                )
            if check_wheel_compat:
                version, server = detect_installed_franky_server_version()
                if server is None or (server != 5 if model == "panda" else server < 6):
                    raise RuntimeError(f"Incompatible franky-control wheel {version} for {model}")
        if robot is None:
            from franky import RealtimeConfig, Robot

            thresholds = (default_torque_threshold, default_force_threshold)
            if not np.isfinite(thresholds).all() or min(thresholds) <= 0:
                raise ValueError("Collision thresholds must be finite and positive")
            robot = Robot(
                host,
                realtime_config=RealtimeConfig.Ignore if sim else RealtimeConfig.Enforce,
                default_torque_threshold=default_torque_threshold,
                default_force_threshold=default_force_threshold,
            )
        self.robot = robot

    def read_snapshot(self) -> RobotSnapshot:
        state = self.robot.state
        pose = affine_to_col_major_16(state.O_T_EE)
        errors = extract_active_errors(state.current_errors)

        def optional_array(name: str) -> np.ndarray | None:
            value = getattr(state, name, None)
            return None if value is None else np.array(value, dtype=float, copy=True)

        return RobotSnapshot(
            robot_mode=str(state.robot_mode),
            current_errors=errors,
            q=_vector(state.q, "q"),
            dq=_vector(state.dq, "dq"),
            ee_pos_m=pose[12:15].copy(),
            m_ee=float(state.m_ee),
            m_load=float(state.m_load),
            m_total=float(state.m_total),
            has_errors=bool(getattr(self.robot, "has_errors", False)) or bool(errors),
            last_motion_errors=extract_active_errors(getattr(state, "last_motion_errors", ())),
            O_T_EE=pose,
            F_x_Cload=optional_array("F_x_Cload"),
            I_load=optional_array("I_load"),
            F_x_Cee=optional_array("F_x_Cee"),
            I_ee=optional_array("I_ee"),
            F_x_Ctotal=optional_array("F_x_Ctotal"),
            I_total=optional_array("I_total"),
        )

    def recover_from_errors(self) -> bool:
        """Attempt one explicit recovery and check a fresh snapshot even on failure."""
        recovered = self.robot.recover_from_errors()
        snapshot = self.read_snapshot()
        return bool(recovered) and not snapshot.has_errors

    def set_load_safe(
        self,
        payload: PayloadSpec,
        *,
        readback_timeout_s: float = 0.25,
        readback_poll_s: float = 0.015,
    ) -> RobotSnapshot:
        payload.validate()
        if (
            not np.isfinite([readback_timeout_s, readback_poll_s]).all()
            or readback_timeout_s < 0.0
            or readback_poll_s <= 0.0
        ):
            raise ValueError(
                "readback_timeout_s must be nonnegative and readback_poll_s must be positive"
            )
        before = self.read_snapshot()
        if before.has_errors or getattr(self.robot, "is_in_control", False):
            raise RuntimeError("Cannot configure the payload during active control or a fault")
        if before.robot_mode not in _IDLE_MODES or np.max(abs(before.dq)) > 0.02:
            raise RuntimeError("Payload configuration requires stationary Idle")
        before.assert_runtime_load("fci")
        assert_no_double_load(before.m_ee, payload.mass_kg)
        self.robot.set_load(payload.mass_kg, list(payload.com_m), list(payload.inertia_col_major))
        # Poll briefly so the FCI UDP state stream reflects the newly written payload rather
        # than failing on a stale pre-write datagram read at 0 ms.
        deadline = time.monotonic() + readback_timeout_s
        last_exc: RuntimeError | None = None
        while True:
            after = self.read_snapshot()
            if after.m_ee > ZERO_LOAD_TOL_KG:
                after.assert_runtime_load("fci", payload)
            try:
                after.assert_runtime_load("fci", payload)
                return after
            except RuntimeError as exc:
                if "readback mismatch" not in str(exc):
                    raise
                last_exc = exc
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise last_exc
            time.sleep(min(readback_poll_s, remaining))

    def _checked_position(self, q: np.ndarray) -> np.ndarray:
        q = _vector(q, "joint position")
        if np.any((q < self.lower_limits) | (q > self.upper_limits)):
            raise ValueError("Joint position outside model limits")
        return q

    def move_joints_torque(
        self,
        q_goal: np.ndarray,
        *,
        duration_s: float = 4.0,
        stiffness: np.ndarray = DEFAULT_JOINT_STIFFNESS,
        damping: np.ndarray = DEFAULT_JOINT_DAMPING,
        settle_s: float = 0.5,
        period_s: float = 0.005,
        recorder: TorqueRunRecorder | None = None,
        preflight_check: bool = True,
        tool_collision_box_m: tuple[float, float, float] | None = None,
        desk_load_mode: DeskLoadMode = "bare-only",
        bare_flange: bool = False,
        velocity_scale: float = 0.5,
        accel_scale: float = 0.5,
    ) -> None:
        """Schedule quintic references. All sample timestamps come from motion callbacks."""
        if self._is_live_hardware:
            if preflight_check is not True:
                raise PermissionError("Live hardware requires preflight_check=True")
            if tool_collision_box_m is None and bare_flange is not True:
                raise ValueError("Provide tool_collision_box_m or explicitly set bare_flange=True")
        if not (0 < velocity_scale <= 1 and 0 < accel_scale <= 1):
            raise ValueError("velocity_scale and accel_scale must be in (0, 1]")
        goal = self._checked_position(q_goal)
        if (
            not np.isfinite([duration_s, period_s, settle_s]).all()
            or min(duration_s, period_s) <= 0
            or settle_s < 0
        ):
            raise ValueError("Expected positive duration and period and nonnegative settle time")
        q0 = None
        if preflight_check:
            from franka_twin.sim.dynamics import RigidBodyModel

            model = RigidBodyModel(self.model, tool_collision_box_m=tool_collision_box_m)
            times = np.linspace(0, duration_s, max(101, int(np.ceil(duration_s * 1000)) + 1))
            # Include the exact speed and acceleration extrema between grid samples.
            extrema = duration_s * (0.5 + np.array([-1, 0, 1]) / np.sqrt(12))
            times = np.union1d(times, extrema)
            blend = np.array([quintic_blend(t, duration_s) for t in times])
            q0 = self._checked_position(self.read_snapshot().q)
            span = goal - q0
            q_path = q0 + blend[:, :1] * span
            dq_path = blend[:, 1:2] * span
            ddq_path = blend[:, 2:3] * span
            vel_lim, acc_lim = get_kinematic_limits(self.model)
            max_vel, max_acc = vel_lim * velocity_scale, acc_lim * accel_scale
            ok, reasons = model.check_trajectory_safety(
                q_path, dq_path, ddq_path, stride=1, max_vel=max_vel, max_acc=max_acc
            )
            if not ok:
                # The model short-circuits on rate violations. Still report unsafe geometry
                # so the caller knows that slowing down alone cannot fix the path.
                if np.any(abs(dq_path) > max_vel) or np.any(abs(ddq_path) > max_acc):
                    for i, q in enumerate(q_path):
                        hit, contacts = model.check_self_collision(q)
                        if hit:
                            reasons.append(f"Self-collision at sample {i}: {contacts}")
                            break
                raise RuntimeError("Trajectory preflight failed: " + ", ".join(reasons))
        with TorqueTrackingSession(
            self,
            recorder=recorder,
            stiffness=stiffness,
            damping=damping,
            desk_load_mode=desk_load_mode,
            preflight_q=q0,
        ) as session:
            if q0 is None:
                q0 = session.initial_q
            span = goal - q0
            start = time.monotonic()
            while True:
                elapsed = time.monotonic() - start
                s, speed, _ = quintic_blend(elapsed, duration_s)
                session.set_target(q0 + s * span, speed * span)
                if elapsed >= duration_s + settle_s:
                    break
                time.sleep(min(period_s, duration_s + settle_s - elapsed))


class TorqueTrackingSession:
    """One tracking motion followed by one instrumented torque stop."""

    def __init__(
        self,
        client: FrankaClient,
        recorder: TorqueRunRecorder | None = None,
        *,
        stiffness: np.ndarray = DEFAULT_JOINT_STIFFNESS,
        damping: np.ndarray = DEFAULT_JOINT_DAMPING,
        compensate_coriolis: bool = True,
        friction: Any | None = None,
        finish_timeout_s: float = 3.0,
        desk_load_mode: DeskLoadMode = "bare-only",
        max_start_vel_rad_s: float = 0.02,
        require_idle: bool = True,
        post_stop_vel_tol: float = 0.03,
        verify_post_stop: bool = True,
        preflight_q: np.ndarray | None = None,
        load_registration: LoadRegistration = "none",
        expected_payload: PayloadSpec | None = None,
        stop_ramp_duration_s: float = 0.05,
        stop_max_duration_s: float = 0.25,
    ) -> None:
        self.client = client
        if client._is_live_hardware and (require_idle is not True or verify_post_stop is not True):
            raise PermissionError("Live hardware requires require_idle and verify_post_stop")
        if load_registration not in ("fci", "desk", "none"):
            raise ValueError("Invalid load_registration")
        self.load_registration = load_registration
        self.expected_payload = expected_payload
        self.recorder = recorder if recorder is not None else TorqueRunRecorder()
        self.stiffness = _vector(stiffness, "stiffness")
        self.damping = _vector(damping, "damping")
        if np.any(self.stiffness < 0) or np.any(self.damping < 0):
            raise ValueError("Gains must be nonnegative")
        if not np.isfinite(finish_timeout_s) or finish_timeout_s < 0:
            raise ValueError("Invalid finish timeout")
        self.finish_timeout_s = finish_timeout_s
        if desk_load_mode not in ("bare-only", "explicit-nonzero", "runtime"):
            raise ValueError("Invalid desk_load_mode")
        for speed in (max_start_vel_rad_s, post_stop_vel_tol):
            if not np.isfinite(speed) or speed < 0:
                raise ValueError("Velocity thresholds must be finite and nonnegative")
        self.desk_load_mode = desk_load_mode
        self.max_start_vel_rad_s = max_start_vel_rad_s
        self.require_idle = require_idle
        self.post_stop_vel_tol = post_stop_vel_tol
        self.verify_post_stop = verify_post_stop
        self._preflight_q = None if preflight_q is None else _vector(preflight_q, "preflight_q")
        self.compensate_coriolis = compensate_coriolis
        self.friction = friction
        if not (np.isfinite([stop_ramp_duration_s, stop_max_duration_s]).all() and stop_ramp_duration_s > 0 and stop_max_duration_s >= stop_ramp_duration_s):
            raise ValueError("Invalid stop_ramp_duration_s or stop_max_duration_s")
        self.stop_ramp_duration_s = float(stop_ramp_duration_s)
        self.stop_max_duration_s = float(stop_max_duration_s)
        self._state: SessionState = "idle"
        self._stop_error: str | None = None
        self._command_lock = threading.Lock()

    @property
    def session_state(self) -> SessionState:
        return self._state

    @property
    def _active(self) -> bool:
        return self._state in ("running", "stopping", "stop_failed")

    def _check_stationary(self, snap: RobotSnapshot, speed_limit: float, phase: str) -> None:
        if snap.has_errors or snap.current_errors:
            raise RuntimeError(f"{phase}: Robot has active errors: {snap.current_errors}")
        if (
            self.client._is_live_hardware or self.require_idle
        ) and snap.robot_mode not in _IDLE_MODES:
            raise RuntimeError(f"{phase}: expected Idle, got {snap.robot_mode}")
        speed = np.max(np.abs(snap.dq))
        if speed > speed_limit:
            raise RuntimeError(f"{phase}: joint velocity {speed:g} exceeds {speed_limit:g} rad/s")

    def __enter__(self) -> TorqueTrackingSession:
        from franky import JointImpedanceTrackingMotion, TorqueStopMotion

        if self._state != "idle" or self.recorder.num_samples or self.recorder.has_errors:
            raise RuntimeError("Start a session with an idle, empty recorder")
        if getattr(self.client.robot, "is_in_control", False):
            raise RuntimeError("Robot is already in active control (is_in_control)")
        snap = self.client.read_snapshot()
        self._check_stationary(snap, self.max_start_vel_rad_s, "Start")
        if self.desk_load_mode == "runtime":
            snap.assert_runtime_load(self.load_registration, self.expected_payload)
        else:
            assert_bare_desk_load(
                snap.m_ee,
                snap.m_load,
                snap.m_total,
                allow_nonzero=self.desk_load_mode == "explicit-nonzero",
            )
        self.initial_q = self.client._checked_position(snap.q)
        if self._preflight_q is not None and not np.allclose(
            self.initial_q, self._preflight_q, atol=5e-3, rtol=0
        ):
            drift = float(np.max(np.abs(self.initial_q - self._preflight_q)))
            raise RuntimeError(
                f"Start position changed since trajectory preflight (max|dq0|={drift:.5f} rad > 0.005)"
            )
        self.motion = JointImpedanceTrackingMotion(
            stiffness=self.stiffness,
            damping=self.damping,
            lower_joint_limits=self.client.lower_limits,
            upper_joint_limits=self.client.upper_limits,
            compensate_coriolis=self.compensate_coriolis,
            friction=self.friction,
        )
        self._publish(self.initial_q, np.zeros(7), np.zeros(7))
        self.motion.register_callback(self.recorder.on_step)
        # Prepare the stop before starting control so it is also ready on exceptional exits.
        # Higher damping and a bounded stop duration prevent large gravity sag during
        # bare-only (uncompensated payload) handoff to Idle.
        stop_damping = np.maximum(
            self.damping, np.array([60.0, 60.0, 60.0, 60.0, 25.0, 20.0, 10.0], dtype=np.float64)
        )
        self.stop_motion = TorqueStopMotion(
            damping=stop_damping,
            ramp_duration=self.stop_ramp_duration_s,
            max_duration=self.stop_max_duration_s,
            compensate_coriolis=self.compensate_coriolis,
        )
        self.stop_motion.register_callback(self.recorder.on_step)
        self.client.robot.move(self.motion, asynchronous=True)
        self._state = "running"
        return self

    def _publish(self, q: np.ndarray, dq: np.ndarray, tau_ff: np.ndarray) -> None:
        from franky import JointReference

        self.motion.set_reference(JointReference(q=q, dq=dq, tau_ff=tau_ff))
        self._last_target_q = q.copy()
        self.recorder.set_reference(q, dq, tau_ff)

    def set_target(
        self,
        q: np.ndarray,
        dq: np.ndarray | None = None,
        tau_ff: np.ndarray | None = None,
        *,
        max_target_step_rad: float | None = 0.05,
    ) -> None:
        # Serialize publication with the transition to stopping, never with the join.
        with self._command_lock:
            if self._state != "running" or self.recorder.has_errors:
                raise RuntimeError("Inactive session or failed recorder")
            if not getattr(self.client.robot, "is_in_control", True):
                raise RuntimeError("Tracking motion ended unexpectedly")
            target = self.client._checked_position(q)
            if max_target_step_rad is not None:
                if not np.isfinite(max_target_step_rad) or max_target_step_rad < 0:
                    raise ValueError("max_target_step_rad must be finite and nonnegative")
                lower = self._last_target_q - max_target_step_rad
                upper = self._last_target_q + max_target_step_rad
                if np.any((target < lower) | (target > upper)):
                    raise ValueError("Joint target step exceeds max_target_step_rad")
            self._publish(
                target,
                np.zeros(7) if dq is None else _vector(dq, "dq"),
                np.zeros(7) if tau_ff is None else _vector(tau_ff, "tau_ff"),
            )

    def stop(self) -> None:
        with self._command_lock:
            if self._state in ("idle", "stopped"):
                return
            if self._state == "stop_failed":
                raise RuntimeError(f"Previous stop failed: {self._stop_error}")
            if self._state == "stopping":
                raise RuntimeError("Torque stop already in progress")
            self._state = "stopping"
        try:
            self._stop_and_verify()
        except BaseException as exc:
            self._stop_error = f"{type(exc).__name__}: {exc}"
            self._state = "stop_failed"
            raise
        self._state = "stopped"

    def _stop_and_verify(self) -> None:
        robot = self.client.robot
        deadline = time.monotonic() + self.finish_timeout_s
        tracking = getattr(robot, "is_in_control", True)
        if tracking:
            robot.move(self.stop_motion, asynchronous=True)
        joined = robot.join_motion(timeout=max(0.0, deadline - time.monotonic()))
        if not tracking:
            raise RuntimeError("Tracking ended before the torque stop")
        if not joined:
            raise RuntimeError("Torque stop did not join before timeout")
        if not self.recorder.wait_for_finish(max(0.0, deadline - time.monotonic())):
            raise RuntimeError("Timed out waiting for the motion_finished callback")
        if self.recorder.has_errors:
            raise RuntimeError("Torque recorder reported callback errors or overflow")
        if self.client._is_live_hardware or self.verify_post_stop:
            self._check_stationary(self.client.read_snapshot(), self.post_stop_vel_tol, "Post-stop")

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.stop()
