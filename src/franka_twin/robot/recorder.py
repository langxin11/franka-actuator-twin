"""Synchronized torque callbacks collected on franky's background executor."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from franka_twin.core.run import DATASET_SPECS, RunData, check_run_continuity
from franka_twin.robot.safety import affine_to_col_major_16


def _seconds(value: Any) -> float:
    return float(value.to_sec() if hasattr(value, "to_sec") else value)


def _joint_row(value: Any) -> np.ndarray:
    row = np.array(value, dtype=np.float64, copy=True)
    if row.shape != (7,) or not np.isfinite(row).all():
        raise ValueError("Expected seven finite joint values")
    return row


class TorqueRunRecorder:
    """Record one control loop, including its separately registered torque stop.

    References are latest Python snapshots. The state, times and torque command
    come from the same control tick even if callback execution is delayed.
    """

    def __init__(self, max_samples: int | None = None) -> None:
        if max_samples is not None and (type(max_samples) is not int or max_samples <= 0):
            raise ValueError("max_samples must be a positive integer")
        self.max_samples = max_samples
        self._lock = threading.Lock()
        self._motion_finished_event = threading.Event()
        self.reset()

    def reset(self) -> None:
        """Clear a recorder after its previous callbacks have drained."""
        with self._lock:
            self._rows: list[dict[str, Any]] = []
            self._callback_errors: list[str] = []
            self._t_robot_ms_from_state = True
            self._reference_set = False
            self._reference_sync_verified = False
            self._reference_updates = 0
            self._reference = {key: np.zeros(7) for key in ("q_ref", "dq_ref", "tau_ff")}
            self._ref_history: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            self._row_ref_idx: list[int] = []
            self._overflowed = False
            self._first_tick_seen = False
            self._motion_finished_count = 0
            self._motion_finished_event.clear()

    @property
    def has_errors(self) -> bool:
        with self._lock:
            return bool(self._callback_errors) or self._overflowed

    @property
    def callback_errors(self) -> list[str]:
        with self._lock:
            return self._callback_errors.copy()

    @property
    def num_samples(self) -> int:
        with self._lock:
            return len(self._rows)

    @property
    def reference_history(self) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Ordered snapshots published via ``set_reference`` for causal offline alignment."""
        with self._lock:
            return list(self._ref_history)

    @property
    def row_reference_indices(self) -> list[int]:
        """Index into ``reference_history`` active when each recorded row ran in Python."""
        with self._lock:
            return list(self._row_ref_idx)

    def wait_for_finish(self, timeout_s: float = 3.0) -> bool:
        return self._motion_finished_event.wait(timeout_s)

    def set_reference(
        self,
        q_ref: np.ndarray | None = None,
        dq_ref: np.ndarray | None = None,
        tau_ff: np.ndarray | None = None,
        sync_verified: bool = False,
    ) -> None:
        """Mark a reference verified only with independent evidence of its effective tick."""
        updates = {
            key: _joint_row(value)
            for key, value in (("q_ref", q_ref), ("dq_ref", dq_ref), ("tau_ff", tau_ff))
            if value is not None
        }
        if updates:
            with self._lock:
                # Replace arrays, never mutate references held by older rows.
                self._reference.update(updates)
                self._reference_sync_verified = sync_verified is True and (
                    not self._reference_set or self._reference_sync_verified
                )
                self._reference_set = True
                self._reference_updates += 1
                self._ref_history.append(
                    (
                        self._reference["q_ref"],
                        self._reference["dq_ref"],
                        self._reference["tau_ff"],
                    )
                )

    def on_step(
        self, robot_state: Any, time_step: Any, rel_time: Any, abs_time: Any, command: Any
    ) -> None:
        """Record errors locally because exceptions cannot propagate to the motion caller."""
        with self._lock:
            try:
                if self._motion_finished_event.is_set():
                    raise RuntimeError("Unexpected callback after motion_finished, reset required")
                if self.max_samples is not None and len(self._rows) >= self.max_samples:
                    self._overflowed = True
                    return
                dt, t_rel, t_abs = map(_seconds, (time_step, rel_time, abs_time))
                clock = getattr(getattr(robot_state, "time", None), "to_msec", None)
                robot_ms = clock() if clock is not None else round(t_abs * 1000)
                finished = bool(getattr(command, "motion_finished", False))
                row = {
                    "t_abs": t_abs,
                    "t_rel": t_rel,
                    "dt": dt,
                    "t_robot_ms": np.int64(robot_ms),
                    "q": _joint_row(robot_state.q),
                    "dq": _joint_row(robot_state.dq),
                    "tau_J": _joint_row(robot_state.tau_J),
                    "dtau_J": _joint_row(robot_state.dtau_J),
                    "tau_ext": _joint_row(robot_state.tau_ext_hat_filtered),
                    "O_T_EE": affine_to_col_major_16(robot_state.O_T_EE),
                    "m_ee": float(robot_state.m_ee),
                    "m_load": float(robot_state.m_load),
                    "m_total": float(robot_state.m_total),
                    "success_rate": float(robot_state.control_command_success_rate),
                    "robot_mode": np.int32(int(robot_state.robot_mode)),
                    "tau_cmd": _joint_row(getattr(command, "tau_J", command)),
                    "tau_J_d": _joint_row(robot_state.tau_J_d),
                    **self._reference,
                }
                if not np.isfinite(
                    [
                        dt,
                        t_rel,
                        t_abs,
                        row["m_ee"],
                        row["m_load"],
                        row["m_total"],
                        row["success_rate"],
                    ]
                ).all():
                    raise ValueError("Non-finite callback time, mass or success rate")
                if not self._rows:
                    self._first_tick_seen = t_rel == 0 and (t_abs == 0 or abs(t_abs - dt) <= 1e-7)
                self._rows.append(row)
                self._row_ref_idx.append(len(self._ref_history) - 1)
                self._t_robot_ms_from_state &= clock is not None
                if finished:
                    self._motion_finished_count += 1
                    self._motion_finished_event.set()
            except Exception as exc:
                self._callback_errors.append(f"{type(exc).__name__}: {exc}")

    def to_run_data(
        self,
        meta: dict[str, Any],
        segments: list[dict[str, Any]] | None = None,
        *,
        require_finished: bool = False,
        require_complete: bool = False,
        allow_errors: bool = False,
    ) -> RunData:
        with self._lock:
            if not allow_errors:
                if self._callback_errors:
                    raise RuntimeError(f"Recorder callback failed: {self._callback_errors[0]}")
                if self._overflowed:
                    raise RuntimeError("Recorder capacity overflow")
            if not self._rows:
                raise RuntimeError("No 1 kHz samples were recorded.")
            finished = self._motion_finished_event.is_set()
            if (require_finished or require_complete) and not finished:
                raise RuntimeError("Missing motion_finished callback")
            if require_complete and not self._first_tick_seen:
                raise RuntimeError("Missing initial first tick (t_rel == 0)")
            if require_complete and self._motion_finished_count != 1:
                raise RuntimeError(
                    f"Expected exactly 1 motion_finished callback, got {self._motion_finished_count}"
                )
            rows = self._rows.copy()
            info = dict(
                meta,
                t_robot_ms_source="robot_state" if self._t_robot_ms_from_state else "fallback",
                reference_active=self._reference_set,
                reference_sync_verified=self._reference_sync_verified,
                reference_updates=self._reference_updates,
                first_tick_seen=self._first_tick_seen,
                motion_finished_seen=finished,
                motion_finished_count=self._motion_finished_count,
                callback_error_count=len(self._callback_errors),
                overflowed=self._overflowed,
            )
        arrays = {
            key: np.asarray([row[key] for row in rows], dtype=spec.dtype)
            for key, spec in DATASET_SPECS.items()
        }
        report = check_run_continuity(arrays)
        if require_complete and info["t_robot_ms_source"] != "robot_state":
            raise RuntimeError("Incomplete capture: missing independent robot_state.time clock")
        if require_complete and not report.is_contiguous_1khz:
            raise RuntimeError(f"Incomplete capture: non-contiguous 1 kHz stream ({report.issues})")
        info.update(
            continuity_ok=report.is_contiguous_1khz, contiguous_blocks=report.contiguous_blocks
        )
        return RunData(info, [] if segments is None else segments, arrays)
