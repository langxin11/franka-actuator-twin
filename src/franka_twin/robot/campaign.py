"""Interactive, torque-only dynamics acquisition campaign orchestrator (`collect --execute`)."""

from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from franka_twin.core.profile import RobotProfile
from franka_twin.core.run import is_run_dir, load_run, save_run
from franka_twin.core.term import fmt_duration, print_joint_table
from franka_twin.robot.client import (
    DeskLoadMode,
    FrankaClient,
    RobotSnapshot,
    TorqueTrackingSession,
)
from franka_twin.robot.excite import (
    build_chirp_torque_profile,
    build_fourier_trajectory,
    build_safe_step_profile,
    quintic_blend,
)
from franka_twin.robot.recorder import TorqueRunRecorder
from franka_twin.robot.safety import (
    DEFAULT_JOINT_DAMPING,
    DEFAULT_JOINT_STIFFNESS,
    assert_bare_desk_load,
    get_joint_limits,
    get_kinematic_limits,
)

if TYPE_CHECKING:
    from franka_twin.robot.runtime import CalibratedFrankaRuntime
    from franka_twin.sim.dynamics import RigidBodyModel

logger = logging.getLogger(__name__)

CampaignStage = Literal["ready", "step", "dwells", "fourier", "wrist", "chirp"]
ALL_CAMPAIGN_STAGES: tuple[CampaignStage, ...] = (
    "ready",
    "step",
    "dwells",
    "fourier",
    "wrist",
    "chirp",
)
_IDLE_MODES = ("RobotMode.Idle", "Idle", "1")
_DEFAULT_FOURIER_SPLITS: tuple[dict[str, Any], ...] = (
    {"name": "03_fourier_train_slow", "split": "training", "role": "train", "stretch": 2.0},
    {"name": "04_fourier_train_fast", "split": "training", "role": "train", "stretch": 1.0},
    {"name": "05_fourier_val_select", "split": "validation", "role": "val_select", "stretch": 1.5},
    {"name": "06_fourier_test_final", "split": "validation", "role": "test_final", "stretch": 1.0},
)


@dataclass(frozen=True)
class CampaignConfig:
    """Declarative configuration for a staged torque-mode acquisition campaign."""

    profile: RobotProfile
    session_dir: Path
    stages: tuple[CampaignStage, ...] = ("ready", "step", "dwells", "fourier")
    load_state: Literal["auto", "bare", "loaded"] = "auto"
    dwell_profile: RobotProfile | None = None
    step_joints: tuple[int, ...] | None = None
    step_polarities: tuple[int, ...] = (1, -1)
    fourier_amplitude_rad: float = 0.25
    fourier_base_duration_s: float = 8.0
    wrist_duration_s: float = 8.0
    chirp_joint_index: int = 3
    chirp_amplitude_nm: float = 2.0
    chirp_duration_s: float = 8.0
    dwell_approach_offset_rad: float = 0.03
    dwell_transition_s: float = 3.5
    dwell_approach_s: float = 1.5
    dwell_settle_s: float = 0.5
    dwell_hold_s: float = 1.5
    velocity_scale: float = 0.35
    accel_scale: float = 0.35
    ready_duration_s: float = 4.0
    stream_period_s: float = 0.005
    step_period_s: float = 0.002
    command_lpf_cutoff_hz: float = 100.0
    overwrite: bool = False
    resume: bool = False
    fourier_window: Literal["sin4", "flat_top"] = "sin4"

    def __post_init__(self) -> None:
        if not self.stages:
            raise ValueError("stages must be non-empty")
        for stage in self.stages:
            if stage not in ALL_CAMPAIGN_STAGES:
                raise ValueError(f"Unknown campaign stage: {stage!r}")
        if self.load_state not in ("auto", "bare", "loaded"):
            raise ValueError(f"Invalid load_state: {self.load_state!r}")
        if self.fourier_window not in ("sin4", "flat_top"):
            raise ValueError(f"Invalid fourier_window: {self.fourier_window!r}")
        if not (0.0 < self.velocity_scale <= 1.0 and 0.0 < self.accel_scale <= 1.0):
            raise ValueError("velocity_scale and accel_scale must lie in (0, 1]")
        if not (np.isfinite(self.fourier_amplitude_rad) and self.fourier_amplitude_rad > 0.0):
            raise ValueError("fourier_amplitude_rad must be finite and positive")
        if not (np.isfinite(self.command_lpf_cutoff_hz) and self.command_lpf_cutoff_hz > 0.0):
            raise ValueError("command_lpf_cutoff_hz must be finite and positive")
        for pol in self.step_polarities:
            if pol not in (-1, 1):
                raise ValueError(f"step_polarities entries must be +1 or -1, got {pol!r}")
        if not (0 <= self.chirp_joint_index < 7):
            raise ValueError(f"chirp_joint_index must be in 0..6, got {self.chirp_joint_index}")
        for name, val in (
            ("fourier_base_duration_s", self.fourier_base_duration_s),
            ("wrist_duration_s", self.wrist_duration_s),
            ("chirp_duration_s", self.chirp_duration_s),
            ("dwell_approach_offset_rad", self.dwell_approach_offset_rad),
            ("dwell_transition_s", self.dwell_transition_s),
            ("dwell_approach_s", self.dwell_approach_s),
            ("dwell_settle_s", self.dwell_settle_s),
            ("dwell_hold_s", self.dwell_hold_s),
            ("ready_duration_s", self.ready_duration_s),
            ("stream_period_s", self.stream_period_s),
            ("step_period_s", self.step_period_s),
        ):
            if not (np.isfinite(val) and val > 0.0):
                raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class CampaignResult:
    """Summary of executed/skipped stages and written Run v2 directories."""

    session_dir: Path
    executed_stages: list[str] = field(default_factory=list)
    skipped_stages: list[str] = field(default_factory=list)
    saved_runs: dict[str, str] = field(default_factory=dict)
    manifest_path: Path | None = None


def resolve_tool_geometry(profile: RobotProfile) -> tuple[tuple[float, float, float] | None, bool]:
    """Return `(tool_collision_box_m, bare_flange)` required for live hardware preflight."""
    raw_box = profile.raw.get("fallback_collision_box_m")
    if raw_box is not None:
        arr = np.asarray(raw_box, dtype=np.float64)
        if arr.shape != (3,) or not np.isfinite(arr).all() or np.any(arr <= 0.0):
            raise ValueError(f"Invalid fallback_collision_box_m in profile {profile.name!r}")
        return (float(arr[0]), float(arr[1]), float(arr[2])), False
    if profile.name == "bare":
        return None, True
    raise ValueError(
        f"Profile {profile.name!r} must define fallback_collision_box_m for live hardware preflight."
    )


def default_interactive_confirm(summary: str, *, require_keyword: str | None = "RUN") -> bool:
    """Request explicit approval before motion."""
    if not sys.stdin.isatty():
        raise RuntimeError(
            "Interactive confirmation requires a TTY stdin. "
            "Refusing to run hardware motion non-interactively."
        )
    style = "red" if require_keyword is not None else "cyan"
    Console().print(Panel(Text(summary), border_style=style))
    if require_keyword is not None:
        return (
            input(f"Type {require_keyword} to proceed (anything else skips): ") == require_keyword
        )
    return input("Proceed with this stage? [y/N]: ").strip().lower() in ("y", "yes", "run")


def _check_prestage_robot(
    client: FrankaClient,
    desk_load_mode: DeskLoadMode,
    *,
    settle_wait_s: float = 1.5,
) -> RobotSnapshot:
    deadline = time.monotonic() + max(0.0, settle_wait_s)
    while True:
        snap = client.read_snapshot()
        if snap.has_errors or snap.current_errors:
            raise RuntimeError(f"Robot has active errors before stage start: {snap.current_errors}")
        if snap.robot_mode not in _IDLE_MODES:
            raise RuntimeError(f"Expected RobotMode.Idle before stage start, got {snap.robot_mode}")
        if desk_load_mode == "runtime":
            snap.assert_runtime_load("none")
        else:
            assert_bare_desk_load(
                snap.m_ee,
                snap.m_load,
                snap.m_total,
                allow_nonzero=(desk_load_mode == "explicit-nonzero"),
            )
        max_dq = float(np.max(np.abs(snap.dq)))
        if max_dq <= 0.02:
            return snap
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"Robot is not stationary before stage start: max|dq|={max_dq:.4f} rad/s"
            )
        time.sleep(0.05)


def _format_stage_summary(
    *,
    stage_label: str,
    run_path: Path | None,
    snap: RobotSnapshot,
    q_traj: np.ndarray | None = None,
    dq_traj: np.ndarray | None = None,
    ddq_traj: np.ndarray | None = None,
    tau_ff_traj: np.ndarray | None = None,
    extra_lines: list[str] | None = None,
) -> str:
    lines = [
        f"Stage: {stage_label}",
        f"Target path: {run_path if run_path is not None else '(no recording)'}",
        (
            f"Robot state: mode={snap.robot_mode}, errors={snap.current_errors}, "
            f"m_ee={snap.m_ee:.4f} m_load={snap.m_load:.4f} m_total={snap.m_total:.4f} kg"
        ),
    ]
    if q_traj is not None and len(q_traj):
        disp = float(np.max(np.abs(q_traj - snap.q)))
        lines.append(f"Motion: samples={len(q_traj)}, max_displacement={disp:.3f} rad")
    if dq_traj is not None and len(dq_traj):
        lines.append(f"Peak |dq|: {float(np.max(np.abs(dq_traj))):.3f} rad/s")
    if ddq_traj is not None and len(ddq_traj):
        lines.append(f"Peak |ddq|: {float(np.max(np.abs(ddq_traj))):.3f} rad/s^2")
    if tau_ff_traj is not None and len(tau_ff_traj):
        lines.append(f"Peak |tau_ff|: {float(np.max(np.abs(tau_ff_traj))):.3f} N*m")
    lines.append("Dense stride=1 self-collision & kinematic preflight: CLEAR")
    if extra_lines:
        lines.extend(extra_lines)
    return "\n".join(lines)


def _preflight_trajectory(
    rb: RigidBodyModel,
    *,
    q_traj: np.ndarray,
    dq_traj: np.ndarray,
    ddq_traj: np.ndarray,
    velocity_scale: float,
    accel_scale: float,
    margin_rad: float = 0.02,
) -> None:
    vel_lim, acc_lim = get_kinematic_limits(rb.robot_model)
    ok, issues = rb.check_trajectory_safety(
        q_traj,
        dq_traj,
        ddq_traj,
        stride=1,
        margin_rad=margin_rad,
        max_vel=vel_lim * velocity_scale,
        max_acc=acc_lim * accel_scale,
    )
    if not ok:
        raise RuntimeError(f"Trajectory safety preflight failed: {'; '.join(issues[:5])}")


def _interp_rows(t_grid: np.ndarray, arr: np.ndarray, elapsed: float) -> np.ndarray:
    """Linearly interpolate an `(N, 7)` grid at `elapsed`, clamped to endpoints."""
    if elapsed <= float(t_grid[0]):
        return arr[0].copy()
    if elapsed >= float(t_grid[-1]):
        return arr[-1].copy()
    idx = int(np.searchsorted(t_grid, elapsed, side="right")) - 1
    idx = max(0, min(idx, len(t_grid) - 2))
    t0, t1 = float(t_grid[idx]), float(t_grid[idx + 1])
    alpha = (elapsed - t0) / (t1 - t0) if t1 > t0 else 0.0
    return (1.0 - alpha) * arr[idx] + alpha * arr[idx + 1]


def _append_quintic_segment(
    q_chunks: list[np.ndarray],
    dq_chunks: list[np.ndarray],
    ddq_chunks: list[np.ndarray],
    q_start: np.ndarray,
    q_end: np.ndarray,
    duration_s: float,
    dt: float,
) -> None:
    n = max(1, round(duration_s / dt))
    span = q_end - q_start
    q_seg = np.empty((n, 7), dtype=np.float64)
    dq_seg = np.empty((n, 7), dtype=np.float64)
    ddq_seg = np.empty((n, 7), dtype=np.float64)
    for k in range(n):
        s, sd, sdd = quintic_blend((k + 1) * dt, duration_s)
        q_seg[k] = q_start + s * span
        dq_seg[k] = sd * span
        ddq_seg[k] = sdd * span
    q_chunks.append(q_seg)
    dq_chunks.append(dq_seg)
    ddq_chunks.append(ddq_seg)


def _append_hold_segment(
    q_chunks: list[np.ndarray],
    dq_chunks: list[np.ndarray],
    ddq_chunks: list[np.ndarray],
    q_hold: np.ndarray,
    duration_s: float,
    dt: float,
) -> None:
    n = max(1, round(duration_s / dt))
    q_chunks.append(np.repeat(q_hold[None, :], n, axis=0))
    dq_chunks.append(np.zeros((n, 7), dtype=np.float64))
    ddq_chunks.append(np.zeros((n, 7), dtype=np.float64))


def _build_dwell_schedule(
    ready_rad: np.ndarray,
    dwell_poses_deg: np.ndarray,
    *,
    q_start: np.ndarray | None = None,
    lower: np.ndarray,
    upper: np.ndarray,
    approach_offset_rad: float,
    transition_s: float,
    approach_s: float,
    settle_s: float,
    hold_s: float,
    dt: float = 0.001,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Build one continuous bidirectional dwell trajectory and timed hold descriptors."""
    start_q = ready_rad.copy() if q_start is None else np.asarray(q_start, dtype=np.float64).copy()
    q_chunks: list[np.ndarray] = [start_q[None, :].copy()]
    dq_chunks: list[np.ndarray] = [np.zeros((1, 7), dtype=np.float64)]
    ddq_chunks: list[np.ndarray] = [np.zeros((1, 7), dtype=np.float64)]
    cur_q = start_q.copy()
    cur_idx = 1
    windows: list[dict[str, Any]] = []

    for pid, off_deg in enumerate(dwell_poses_deg):
        target_q = ready_rad + np.deg2rad(off_deg)
        for approach_dir in (1, -1):
            # approach_dir=+1 approaches from below (q < target); -1 approaches from above.
            q_pre = np.clip(
                target_q - approach_dir * approach_offset_rad, lower + 0.03, upper - 0.03
            )
            _append_quintic_segment(q_chunks, dq_chunks, ddq_chunks, cur_q, q_pre, transition_s, dt)
            cur_idx += len(q_chunks[-1])
            _append_quintic_segment(
                q_chunks, dq_chunks, ddq_chunks, q_pre, target_q, approach_s, dt
            )
            cur_idx += len(q_chunks[-1])
            _append_hold_segment(q_chunks, dq_chunks, ddq_chunks, target_q, settle_s, dt)
            cur_idx += len(q_chunks[-1])
            hold_start_t = (cur_idx - 1) * dt
            _append_hold_segment(q_chunks, dq_chunks, ddq_chunks, target_q, hold_s, dt)
            cur_idx += len(q_chunks[-1])
            hold_end_t = (cur_idx - 1) * dt
            windows.append(
                {
                    "pair_id": f"pose_{pid:02d}",
                    "approach_dir": int(approach_dir),
                    "target_q": target_q.copy(),
                    "t_start": float(hold_start_t),
                    "t_end": float(hold_end_t),
                }
            )
            cur_q = target_q.copy()

    # Smoothly return to ready at the end of the continuous dwell run.
    _append_quintic_segment(q_chunks, dq_chunks, ddq_chunks, cur_q, ready_rad, transition_s, dt)
    q_all = np.vstack(q_chunks)
    dq_all = np.vstack(dq_chunks)
    ddq_all = np.vstack(ddq_chunks)
    t_all = np.arange(len(q_all), dtype=np.float64) * dt
    return t_all, q_all, dq_all, ddq_all, windows


@dataclass(frozen=True)
class _PlannedSubRun:
    """One preflighted sub-run belonging to a campaign stage."""

    key: str
    run_name: str
    run_dir: Path
    t_grid: np.ndarray
    q_traj: np.ndarray
    dq_traj: np.ndarray
    ddq_traj: np.ndarray | None
    tau_ff_traj: np.ndarray | None
    stiffness: np.ndarray
    damping: np.ndarray
    compensate_coriolis: bool
    period_s: float
    meta: dict[str, Any]
    stage_label: str
    timed_windows: list[dict[str, Any]] | None = None
    hold_current_pose: bool = False
    step_alias_j4: bool = False


def _preflight_quintic_move(
    rb: RigidBodyModel,
    q_start: np.ndarray,
    q_end: np.ndarray,
    *,
    duration_s: float,
    velocity_scale: float,
    accel_scale: float,
    dt: float = 0.001,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build and densely preflight a pure-torque quintic joint transition."""
    q_chunks: list[np.ndarray] = [np.asarray(q_start, dtype=np.float64)[None, :].copy()]
    dq_chunks: list[np.ndarray] = [np.zeros((1, 7), dtype=np.float64)]
    ddq_chunks: list[np.ndarray] = [np.zeros((1, 7), dtype=np.float64)]
    _append_quintic_segment(q_chunks, dq_chunks, ddq_chunks, q_start, q_end, duration_s, dt)
    q_all = np.vstack(q_chunks)
    dq_all = np.vstack(dq_chunks)
    ddq_all = np.vstack(ddq_chunks)
    _preflight_trajectory(
        rb,
        q_traj=q_all,
        dq_traj=dq_all,
        ddq_traj=ddq_all,
        velocity_scale=velocity_scale,
        accel_scale=accel_scale,
    )
    return q_all, dq_all, ddq_all


def _format_stage_plan_summary(
    *,
    stage_label: str,
    snap: RobotSnapshot,
    sub_runs: list[_PlannedSubRun],
    return_to_ready_s: float | None = None,
    return_move: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    extra_lines: list[str] | None = None,
) -> str:
    """Format one stage-level confirmation summary covering all pending sub-runs."""
    lines = [
        f"Stage: {stage_label}",
        (
            f"Target path: {sub_runs[0].run_dir}"
            if len(sub_runs) == 1
            else f"Sub-runs ({len(sub_runs)}): {', '.join(sr.run_name for sr in sub_runs)}"
        ),
        (
            f"Robot state: mode={snap.robot_mode}, errors={snap.current_errors}, "
            f"m_ee={snap.m_ee:.4f} m_load={snap.m_load:.4f} m_total={snap.m_total:.4f} kg"
        ),
    ]
    if return_to_ready_s is not None:
        lines.append(f"Return to ready before stage: yes ({fmt_duration(return_to_ready_s)})")

    total_samples = sum(len(sr.t_grid) for sr in sub_runs)
    total_duration_s = sum(float(sr.t_grid[-1]) for sr in sub_runs) + (return_to_ready_s or 0.0)
    disp = max(float(np.max(np.abs(sr.q_traj - snap.q))) for sr in sub_runs)
    peak_dq = max(float(np.max(np.abs(sr.dq_traj))) for sr in sub_runs)
    ddq_peaks = [float(np.max(np.abs(sr.ddq_traj))) for sr in sub_runs if sr.ddq_traj is not None]
    tau_peaks = [
        float(np.max(np.abs(sr.tau_ff_traj))) for sr in sub_runs if sr.tau_ff_traj is not None
    ]
    if return_move is not None:
        q_ret, dq_ret, ddq_ret = return_move
        disp = max(disp, float(np.max(np.abs(q_ret - snap.q))))
        peak_dq = max(peak_dq, float(np.max(np.abs(dq_ret))))
        ddq_peaks.append(float(np.max(np.abs(ddq_ret))))

    lines.append(
        f"Motion: sub_runs={len(sub_runs)}, samples={total_samples}, "
        f"duration={fmt_duration(total_duration_s)}, max_displacement={disp:.3f} rad"
    )
    lines.append(f"Peak |dq|: {peak_dq:.3f} rad/s")
    if ddq_peaks:
        lines.append(f"Peak |ddq|: {max(ddq_peaks):.3f} rad/s^2")
    if tau_peaks:
        lines.append(f"Peak |tau_ff|: {max(tau_peaks):.3f} N*m")
    lines.append(
        f"Dense stride=1 self-collision & kinematic preflight: CLEAR ({len(sub_runs)}/{len(sub_runs)} sub-runs)"
    )
    if extra_lines:
        lines.extend(extra_lines)
    return "\n".join(lines)


def _ensure_at_ready(
    client: FrankaClient,
    config: CampaignConfig,
    tool_box: tuple[float, float, float] | None,
    bare_flange: bool,
    *,
    confirm_fn: Callable[[str], bool] | None = None,
    tol_rad: float = 0.06,
) -> RobotSnapshot | None:
    snap = _check_prestage_robot(client, config.profile.desk_load_mode)  # type: ignore[arg-type]
    if float(np.max(np.abs(snap.q - config.profile.ready_rad))) > tol_rad:
        if confirm_fn is not None and not confirm_fn(
            f"Return to ready before capture ({config.ready_duration_s:g} s).\n"
            f"Target q (deg): {np.round(np.rad2deg(config.profile.ready_rad), 2).tolist()}"
        ):
            return None
        client.move_joints_torque(
            config.profile.ready_rad,
            duration_s=config.ready_duration_s,
            preflight_check=True,
            tool_collision_box_m=tool_box,
            bare_flange=bare_flange,
            desk_load_mode=config.profile.desk_load_mode,  # type: ignore[arg-type]
            velocity_scale=config.velocity_scale,
            accel_scale=config.accel_scale,
        )
        snap = _check_prestage_robot(client, config.profile.desk_load_mode)  # type: ignore[arg-type]
    return snap


def _stream_trajectory_run(
    client: FrankaClient,
    *,
    rb: RigidBodyModel,
    run_dir: Path,
    t_grid: np.ndarray,
    q_traj: np.ndarray,
    dq_traj: np.ndarray,
    ddq_traj: np.ndarray | None,
    tau_ff_traj: np.ndarray | None,
    stiffness: np.ndarray,
    damping: np.ndarray,
    compensate_coriolis: bool,
    desk_load_mode: DeskLoadMode,
    velocity_scale: float,
    accel_scale: float,
    period_s: float,
    meta: dict[str, Any],
    overwrite: bool,
    stage_label: str,
    confirm_fn: Callable[[str], bool] | None = None,
    timed_windows: list[dict[str, Any]] | None = None,
    base_segments: list[dict[str, Any]] | None = None,
    extra_summary: list[str] | None = None,
    runtime: CalibratedFrankaRuntime | None = None,
    load_registration: Literal["fci", "desk"] = "fci",
    correct_offset: bool = False,
    friction: Any | None = None,
) -> bool:
    """Preflight, optionally confirm, stream one pure-torque Run v2 capture, and save it."""
    snap = _check_prestage_robot(client, desk_load_mode)
    if runtime is not None:
        snap.assert_runtime_load(
            load_registration, runtime.params.payload if load_registration == "desk" else None
        )
    start_err = float(np.max(np.abs(snap.q - q_traj[0])))
    if start_err > 0.06:
        raise RuntimeError(
            f"Stage {stage_label!r} requires starting near q_traj[0]; "
            f"current max|q - q0|={start_err:.4f} rad. "
            "Run the 'ready' stage first."
        )
    dt_grid = float(t_grid[1] - t_grid[0]) if len(t_grid) > 1 else 0.001
    leadin_s = 0.0
    if start_err > 1e-3:
        # Smooth quintic lead-in from settled Idle pose to q_traj[0] so t=0 has zero jump.
        leadin_s = 0.6
        n_lead = max(1, round(leadin_s / dt_grid))
        q_lead = np.empty((n_lead, 7), dtype=np.float64)
        dq_lead = np.empty_like(q_lead)
        ddq_lead = np.empty_like(q_lead)
        span = q_traj[0] - snap.q
        for k in range(n_lead):
            s, sd, sdd = quintic_blend(k * dt_grid, leadin_s)
            q_lead[k] = snap.q + s * span
            dq_lead[k] = sd * span
            ddq_lead[k] = sdd * span
        q_traj = np.vstack([q_lead, q_traj])
        dq_traj = np.vstack([dq_lead, dq_traj])
        ddq_base = np.zeros_like(q_traj[n_lead:]) if ddq_traj is None else ddq_traj
        ddq_traj = np.vstack([ddq_lead, ddq_base])
        if correct_offset and runtime is not None:
            # The settled start pose is known only now. Check the new transition in both frames.
            _preflight_trajectory(
                rb,
                q_traj=runtime.correct_q(q_traj[: n_lead + 1]),
                dq_traj=dq_traj[: n_lead + 1],
                ddq_traj=ddq_traj[: n_lead + 1],
                velocity_scale=velocity_scale,
                accel_scale=accel_scale,
            )
        if tau_ff_traj is not None:
            tau_ff_traj = np.vstack([np.zeros((n_lead, 7), dtype=np.float64), tau_ff_traj])
        t_grid = np.concatenate([np.arange(n_lead, dtype=np.float64) * dt_grid, t_grid + leadin_s])
        if timed_windows is not None:
            timed_windows = [
                {
                    **w,
                    "t_start": float(w["t_start"]) + leadin_s,
                    "t_end": float(w["t_end"]) + leadin_s,
                }
                for w in timed_windows
            ]
    ddq_check = np.zeros_like(q_traj) if ddq_traj is None else ddq_traj
    _preflight_trajectory(
        rb,
        q_traj=q_traj,
        dq_traj=dq_traj,
        ddq_traj=ddq_check,
        velocity_scale=velocity_scale,
        accel_scale=accel_scale,
    )
    if confirm_fn is not None:
        summary = _format_stage_summary(
            stage_label=stage_label,
            run_path=run_dir,
            snap=snap,
            q_traj=q_traj,
            dq_traj=dq_traj,
            ddq_traj=ddq_traj,
            tau_ff_traj=tau_ff_traj,
            extra_lines=extra_summary,
        )
        if not confirm_fn(summary):
            return False

    if runtime is not None:
        runtime.apply_payload(client, load_registration=load_registration)
    recorder = TorqueRunRecorder()
    duration_s = float(t_grid[-1])
    tau_ff_grid = np.zeros_like(q_traj) if tau_ff_traj is None else tau_ff_traj
    window_marks: list[dict[str, Any]] = []
    active_window: dict[str, Any] | None = None
    win_cursor = 0
    leadin_end_idx = 0
    n_motion = 0

    with TorqueTrackingSession(
        client,
        recorder,
        stiffness=stiffness,
        damping=damping,
        compensate_coriolis=compensate_coriolis,
        friction=friction,
        load_registration=load_registration if runtime is not None else "none",
        expected_payload=runtime.params.payload if runtime is not None else None,
        desk_load_mode=desk_load_mode,
        preflight_q=snap.q,
    ) as session:
        t0 = time.monotonic()
        while True:
            elapsed = time.monotonic() - t0
            if leadin_s > 0.0 and leadin_end_idx == 0 and elapsed >= leadin_s:
                leadin_end_idx = recorder.num_samples
            q_cmd = _interp_rows(t_grid, q_traj, elapsed)
            dq_cmd = _interp_rows(t_grid, dq_traj, elapsed)
            ff_cmd = _interp_rows(t_grid, tau_ff_grid, elapsed)
            session.set_target(q_cmd, dq_cmd, ff_cmd)

            if timed_windows is not None:
                if active_window is not None and elapsed >= active_window["t_end"]:
                    end_idx = recorder.num_samples
                    if end_idx > active_window["start"]:
                        window_marks.append(
                            {
                                "pair_id": active_window["pair_id"],
                                "approach_dir": active_window["approach_dir"],
                                "target_q": active_window["target_q"].tolist(),
                                "start": int(active_window["start"]),
                                "end": int(end_idx),
                            }
                        )
                    active_window = None
                while (
                    active_window is None
                    and win_cursor < len(timed_windows)
                    and elapsed >= timed_windows[win_cursor]["t_end"]
                ):
                    win_cursor += 1
                if (
                    active_window is None
                    and win_cursor < len(timed_windows)
                    and elapsed >= timed_windows[win_cursor]["t_start"]
                ):
                    active_window = dict(timed_windows[win_cursor], start=recorder.num_samples)
                    win_cursor += 1

            if elapsed >= duration_s:
                break
            time.sleep(min(period_s, duration_s - elapsed))

        if active_window is not None:
            end_idx = recorder.num_samples
            if end_idx > active_window["start"]:
                window_marks.append(
                    {
                        "pair_id": active_window["pair_id"],
                        "approach_dir": active_window["approach_dir"],
                        "target_q": active_window["target_q"].tolist(),
                        "start": int(active_window["start"]),
                        "end": int(end_idx),
                    }
                )
        n_motion = recorder.num_samples

    total_samples = recorder.num_samples
    segments: list[dict[str, Any]] = []
    if window_marks:
        for i, mark in enumerate(window_marks, start=1):
            segments.append(
                {
                    "id": i,
                    "role": "dwell",
                    "pair_id": mark["pair_id"],
                    "approach_dir": mark["approach_dir"],
                    "target_q": mark["target_q"],
                    "start": mark["start"],
                    "end": mark["end"],
                    "contiguous_start": 0,
                    "usable": True,
                }
            )
    elif base_segments is not None:
        for seg in base_segments:
            copied = dict(seg)
            copied["start"] = min(int(copied["start"]) + leadin_end_idx, n_motion)
            copied["end"] = min(int(copied["end"]) + leadin_end_idx, n_motion)
            if copied["end"] > copied["start"]:
                segments.append(copied)
    else:
        if leadin_end_idx > 0:
            segments.append(
                {
                    "id": 1,
                    "role": "leadin",
                    "start": 0,
                    "end": leadin_end_idx,
                    "contiguous_start": 0,
                    "usable": False,
                }
            )
        segments.append(
            {
                "id": len(segments) + 1,
                "role": str(meta.get("role", "excitation")),
                "start": leadin_end_idx,
                "end": n_motion,
                "contiguous_start": 0,
                "usable": True,
            }
        )

    if total_samples > n_motion:
        segments.append(
            {
                "id": len(segments) + 1,
                "role": "stop",
                "start": n_motion,
                "end": total_samples,
                "contiguous_start": 0,
                "usable": False,
            }
        )

    # Read the tracking motion after stop. The franky default is 1 N·m per tick.
    motion_params = getattr(session.motion, "params", None)
    safety = getattr(motion_params, "safety", None)
    run_meta = dict(meta)
    run_meta.update(
        {
            "source": "sim" if client.sim else "real",
            "profile": rb.robot_model if "profile" not in run_meta else run_meta["profile"],
            "robot_model": rb.robot_model,
            "stiffness": stiffness.tolist(),
            "damping": damping.tolist(),
            "compensate_coriolis": bool(compensate_coriolis),
            "max_delta_tau": float(getattr(safety, "max_delta_tau", 1.0)),
            "friction": meta.get("friction"),
            "velocity_scale": float(velocity_scale),
            "accel_scale": float(accel_scale),
        }
    )
    if correct_offset and runtime is not None:
        run_meta.setdefault("applied_offset_rad", runtime.correct_q(np.zeros(7)).tolist())
    run_data = recorder.to_run_data(run_meta, segments, require_finished=True)
    if correct_offset and runtime is not None:
        # Keep observations raw and store the common kinematic reference for scoring.
        run_data.arrays["q_ref"] = runtime.correct_q(run_data.arrays["q_ref"])

    from franka_twin.robot.ref_sync import align_and_verify_reference
    from franka_twin.sim.dynamics import RigidBodyModel as _RigidBodyModel

    sync_rb = rb
    if compensate_coriolis and runtime is not None and load_registration != "none":
        sync_rb = _RigidBodyModel(rb.robot_model, payload=runtime.params.payload)
    run_data, sync_report = align_and_verify_reference(
        run_data,
        rb_model=sync_rb,
        reference_history=recorder.reference_history,
        row_reference_indices=recorder.row_reference_indices,
    )
    if sync_report.verified:
        logger.debug("Reference sync verified for %s: %s", run_dir, sync_report.reason)
    else:
        logger.debug("Reference sync unverified for %s: %s", run_dir, sync_report.reason)

    save_run(run_dir, run_data, overwrite=overwrite)
    cont_ok = bool(run_data.meta.get("continuity_ok", False))
    tag = "OK" if cont_ok else "WARN: CLOCK GAPS"
    logger.info("Saved %s (%d samples, continuity %s)", run_dir, run_data.num_samples, tag)
    print_joint_table(
        [
            ("Span (deg)", np.rad2deg(np.ptp(run_data.arrays["q"], axis=0)), ".2f"),
            ("Peak |dq| (rad/s)", np.max(np.abs(run_data.arrays["dq"]), axis=0), ".3f"),
        ],
        title=f"{run_dir.name} · {run_data.num_samples} samples · Continuity {tag}",
    )
    return True


def _write_manifest_atomic(path: Path, payload: dict[str, Any]) -> None:
    _write_text_atomic(
        path, json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def _write_text_atomic(path: Path, content: str) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent)
    temp_path = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp:
            tmp.write(content)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def load_resume_manifest(config: CampaignConfig, *, sim: bool) -> dict[str, Any]:
    """Validate session identity before any connection or motion."""
    path = Path(config.session_dir) / "campaign_manifest.json"
    if not path.is_file():
        raise ValueError(f"Missing resume manifest: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "mode": "sim" if sim else "real",
        "profile": config.profile.name,
        "robot_model": config.profile.robot_model,
    }
    for key, value in expected.items():
        if data.get(key) != value:
            raise ValueError(f"Resume {key} mismatch: expected {value!r}, got {data.get(key)!r}")
    if "fourier" in config.stages and data.get("fourier_window", "sin4") != config.fourier_window:
        splits = config.profile.raw.get("fourier", {}).get("splits") or _DEFAULT_FOURIER_SPLITS
        if any(sp["name"] in data.get("saved_runs", {}) for sp in splits):
            raise ValueError("Resume fourier_window mismatch. Use the original --fourier-window.")
    return data


def run_acquisition_campaign(
    client: FrankaClient,
    config: CampaignConfig,
    *,
    confirm_fn: Callable[[str], bool] = default_interactive_confirm,
) -> CampaignResult:
    """Execute requested torque-mode acquisition stages with explicit per-stage approval.

    On any stage failure, abort immediately without calling `recover_from_errors()`
    so the operator retains full control over inspection and recovery.
    """
    from franka_twin.sim.dynamics import RigidBodyModel

    previous = load_resume_manifest(config, sim=client.sim) if config.resume else {}
    profile = config.profile
    tool_box, bare_flange = resolve_tool_geometry(profile)
    rb = RigidBodyModel(profile.robot_model, tool_collision_box_m=tool_box)  # type: ignore[arg-type]
    lower, upper = get_joint_limits(profile.robot_model)  # type: ignore[arg-type]
    desk_load_mode: DeskLoadMode = profile.desk_load_mode  # type: ignore[assignment]
    is_bare_load = (
        (profile.name == "bare") if config.load_state == "auto" else (config.load_state == "bare")
    )

    session_dir = Path(config.session_dir)
    session_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = session_dir / "campaign_manifest.json"
    result = CampaignResult(
        session_dir=session_dir,
        manifest_path=manifest_path,
        saved_runs=previous.get("saved_runs", {}),
    )
    status = previous.get("stage_status", {})
    manifest = {
        "mode": "sim" if client.sim else "real",
        "stage_status": status,
        "created_at_utc": previous.get("created_at_utc") or datetime.now(timezone.utc).isoformat(),
        "profile": profile.name,
        "robot_model": profile.robot_model,
        "load_state": "bare" if is_bare_load else "loaded",
        "fourier_window": (
            config.fourier_window
            if "fourier" in config.stages
            else previous.get("fourier_window", config.fourier_window)
        ),
        "command_lpf_cutoff_hz": float(config.command_lpf_cutoff_hz),
        "velocity_scale": float(config.velocity_scale),
        "accel_scale": float(config.accel_scale),
        "executed_stages": result.executed_stages,
        "skipped_stages": result.skipped_stages,
        "saved_runs": result.saved_runs,
    }

    def persist() -> None:
        manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        _write_manifest_atomic(manifest_path, manifest)

    def is_completed(key: str, run_name: str | None = None) -> bool:
        if config.resume and status.get(key) == "done":
            saved = result.saved_runs.get(run_name) if run_name else None
            if run_name is None or (saved and is_run_dir(saved)):
                logger.info("Resume skipping completed %s", key)
                return True
        return False

    def mark_stage_skipped(pending_keys: list[str]) -> None:
        for key in pending_keys:
            status[key] = "skipped"
        if stage not in result.skipped_stages:
            result.skipped_stages.append(stage)
        logger.info("Skipped stage %s", stage)
        persist()

    def mark_subrun_done(key: str, run_dir: Path | None = None) -> None:
        status[key] = "done"
        if stage not in result.executed_stages:
            result.executed_stages.append(stage)
        if run_dir is not None:
            result.saved_runs[run_dir.name] = str(run_dir)
        logger.info("Completed %s", key)
        persist()

    def save_step_alias(run_dir: Path) -> None:
        # Calibration also consumes the positive J4 capture under this name.
        nonlocal active
        active = "step_j4"
        canonical_dir = session_dir / active
        save_run(canonical_dir, load_run(run_dir, strict=True), overwrite=config.overwrite)
        result.saved_runs[active] = str(canonical_dir)
        status[active] = "done"
        persist()
        active = stage

    kp_hold = DEFAULT_JOINT_STIFFNESS.copy()
    kd_hold = DEFAULT_JOINT_DAMPING.copy()
    kp_step = DEFAULT_JOINT_STIFFNESS * 0.25
    kd_step = DEFAULT_JOINT_DAMPING * 0.5

    def run_planned_stage(
        stage_label: str,
        sub_runs: list[_PlannedSubRun],
        *,
        snap: RobotSnapshot,
        need_return_to_ready: bool,
        return_move: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
        extra_summary: list[str] | None = None,
    ) -> None:
        nonlocal active
        for sr in sub_runs:
            active = sr.key
            ddq_check = np.zeros_like(sr.q_traj) if sr.ddq_traj is None else sr.ddq_traj
            _preflight_trajectory(
                rb,
                q_traj=sr.q_traj,
                dq_traj=sr.dq_traj,
                ddq_traj=ddq_check,
                velocity_scale=config.velocity_scale,
                accel_scale=config.accel_scale,
            )
        active = stage
        summary = _format_stage_plan_summary(
            stage_label=stage_label,
            snap=snap,
            sub_runs=sub_runs,
            return_to_ready_s=config.ready_duration_s if need_return_to_ready else None,
            return_move=return_move,
            extra_lines=extra_summary,
        )
        if not confirm_fn(summary):
            mark_stage_skipped([sr.key for sr in sub_runs])
            return

        for sr in sub_runs:
            active = sr.key
            logger.info("Starting %s", sr.key)
            snap_sub = _ensure_at_ready(client, config, tool_box, bare_flange)
            assert snap_sub is not None
            q_traj = (
                np.repeat(snap_sub.q[None, :], len(sr.t_grid), axis=0)
                if sr.hold_current_pose
                else sr.q_traj
            )
            _stream_trajectory_run(
                client,
                rb=rb,
                run_dir=sr.run_dir,
                t_grid=sr.t_grid,
                q_traj=q_traj,
                dq_traj=sr.dq_traj,
                ddq_traj=sr.ddq_traj,
                tau_ff_traj=sr.tau_ff_traj,
                stiffness=sr.stiffness,
                damping=sr.damping,
                compensate_coriolis=sr.compensate_coriolis,
                desk_load_mode=desk_load_mode,
                velocity_scale=config.velocity_scale,
                accel_scale=config.accel_scale,
                period_s=sr.period_s,
                meta=sr.meta,
                overwrite=config.overwrite,
                stage_label=sr.stage_label,
                confirm_fn=None,
                timed_windows=sr.timed_windows,
            )
            mark_subrun_done(sr.key, sr.run_dir)
            if sr.step_alias_j4:
                save_step_alias(sr.run_dir)
            active = stage

    def check_stage_entry(
        *, preflight_leadin: bool = False
    ) -> tuple[RobotSnapshot, bool, tuple[np.ndarray, np.ndarray, np.ndarray] | None]:
        snap = _check_prestage_robot(client, desk_load_mode)
        err = float(np.max(np.abs(snap.q - profile.ready_rad)))
        need_return = err > 0.06
        if need_return:
            ret_move = _preflight_quintic_move(
                rb,
                snap.q,
                profile.ready_rad,
                duration_s=config.ready_duration_s,
                velocity_scale=config.velocity_scale,
                accel_scale=config.accel_scale,
            )
            return snap, True, ret_move
        if preflight_leadin and err > 1e-3:
            _preflight_quintic_move(
                rb,
                snap.q,
                profile.ready_rad,
                duration_s=0.6,
                velocity_scale=config.velocity_scale,
                accel_scale=config.accel_scale,
            )
        return snap, False, None

    def execute_stage(stage: CampaignStage) -> None:
        nonlocal active
        if stage == "ready":
            if is_completed("ready"):
                return
            snap = _check_prestage_robot(client, desk_load_mode)
            q_ready_traj, dq_ready_traj, ddq_ready_traj = _preflight_quintic_move(
                rb,
                snap.q,
                profile.ready_rad,
                duration_s=config.ready_duration_s,
                velocity_scale=config.velocity_scale,
                accel_scale=config.accel_scale,
            )
            summary = _format_stage_summary(
                stage_label="ready (pure-torque quintic move to profile ready_rad)",
                run_path=None,
                snap=snap,
                q_traj=q_ready_traj,
                dq_traj=dq_ready_traj,
                ddq_traj=ddq_ready_traj,
                extra_lines=[
                    f"Target q (deg): {np.round(np.rad2deg(profile.ready_rad), 2).tolist()}",
                    f"Duration: {config.ready_duration_s:.2f} s",
                ],
            )
            if not confirm_fn(summary):
                mark_stage_skipped(["ready"])
                return
            logger.info("Starting ready")
            client.move_joints_torque(
                profile.ready_rad,
                duration_s=config.ready_duration_s,
                preflight_check=True,
                tool_collision_box_m=tool_box,
                bare_flange=bare_flange,
                desk_load_mode=desk_load_mode,
                velocity_scale=config.velocity_scale,
                accel_scale=config.accel_scale,
            )
            mark_subrun_done("ready")

        elif stage == "step":
            step_cfg = profile.raw.get("latency_step", {})
            default_joints = tuple(int(j) for j in step_cfg.get("joint_indices", range(7)))
            joints = config.step_joints if config.step_joints is not None else default_joints
            amps = step_cfg.get("step_torque_Nm", [3.0, 3.0, 3.0, 3.0, 1.5, 1.5, 1.0])
            baseline_s = float(step_cfg.get("baseline_s", 0.5))
            step_duration_s = float(step_cfg.get("step_duration_s", 0.15))

            pending_specs: list[tuple[int, int, str]] = []
            for j in joints:
                if not 0 <= j < 7:
                    raise ValueError(f"Step joint index out of range: {j}")
                for pol in config.step_polarities:
                    pol_tag = "pos" if pol > 0 else "neg"
                    run_name = f"step_j{j + 1}_{pol_tag}"
                    if is_completed(run_name, run_name):
                        if run_name == "step_j4_pos" and not is_run_dir(session_dir / "step_j4"):
                            save_step_alias(Path(result.saved_runs[run_name]))
                        continue
                    pending_specs.append((j, pol, run_name))
            if not pending_specs:
                return

            snap, need_return, return_move = check_stage_entry()
            q_base = profile.ready_rad if need_return else snap.q

            sub_runs: list[_PlannedSubRun] = []
            for j, pol, run_name in pending_specs:
                torque_nm = float(pol) * abs(float(amps[j]))
                t_s, tau_ff = build_safe_step_profile(
                    j,
                    torque_nm,
                    baseline_s=baseline_s,
                    step_duration_s=step_duration_s,
                )
                q_hold = np.repeat(q_base[None, :], len(t_s), axis=0)
                dq_zero = np.zeros_like(q_hold)
                sub_runs.append(
                    _PlannedSubRun(
                        key=run_name,
                        run_name=run_name,
                        run_dir=session_dir / "steps" / run_name,
                        t_grid=t_s,
                        q_traj=q_hold,
                        dq_traj=dq_zero,
                        ddq_traj=None,
                        tau_ff_traj=tau_ff,
                        stiffness=kp_step,
                        damping=kd_step,
                        compensate_coriolis=False,
                        period_s=config.step_period_s,
                        meta={
                            "experiment_id": run_name,
                            "profile": profile.name,
                            "split": "training",
                            "role": "step",
                            "joint_index": int(j),
                            "step_torque_nm": torque_nm,
                            "closed_loop_hold": True,
                            "command_lpf_cutoff_hz": float(config.command_lpf_cutoff_hz),
                        },
                        stage_label=f"step ({run_name}, tau_ff={torque_nm:+.2f} N*m)",
                        hold_current_pose=True,
                        step_alias_j4=(j == 3 and pol == 1),
                    )
                )
            run_planned_stage(
                f"step ({len(sub_runs)} torque-step sub-runs)",
                sub_runs,
                snap=snap,
                need_return_to_ready=need_return,
                return_move=return_move,
            )

        elif stage == "dwells":
            run_name = "bare_dwells" if is_bare_load else "loaded_dwells"
            if is_completed("dwells", run_name):
                return
            dwell_src = config.dwell_profile if config.dwell_profile is not None else profile
            raw_dwells = dwell_src.raw.get("dwell_poses_deg", [])
            dwell_poses_deg = np.asarray(raw_dwells, dtype=np.float64)
            if (
                dwell_poses_deg.ndim != 2
                or dwell_poses_deg.shape[1] != 7
                or len(dwell_poses_deg) == 0
            ):
                raise ValueError(
                    f"Profile {dwell_src.name!r} has no dwell_poses_deg. "
                    "Pass --dwell-profile configs/dm4310_d435i.yaml when running bare dwells."
                )
            snap, need_return, return_move = check_stage_entry()
            q_start = profile.ready_rad if need_return else snap.q
            t_d, q_d, dq_d, ddq_d, windows = _build_dwell_schedule(
                profile.ready_rad,
                dwell_poses_deg,
                q_start=q_start,
                lower=lower,
                upper=upper,
                approach_offset_rad=config.dwell_approach_offset_rad,
                transition_s=config.dwell_transition_s,
                approach_s=config.dwell_approach_s,
                settle_s=config.dwell_settle_s,
                hold_s=config.dwell_hold_s,
            )
            sr = _PlannedSubRun(
                key="dwells",
                run_name=run_name,
                run_dir=session_dir / run_name,
                t_grid=t_d,
                q_traj=q_d,
                dq_traj=dq_d,
                ddq_traj=ddq_d,
                tau_ff_traj=None,
                stiffness=kp_hold,
                damping=kd_hold,
                compensate_coriolis=False,
                period_s=config.stream_period_s,
                meta={
                    "experiment_id": run_name,
                    "profile": profile.name,
                    "split": "training",
                    "role": "dwells",
                    "loaded": not is_bare_load,
                    "command_lpf_cutoff_hz": float(config.command_lpf_cutoff_hz),
                },
                stage_label=f"dwells ({run_name}, {len(dwell_poses_deg)} poses x +/-1)",
                timed_windows=windows,
            )
            run_planned_stage(
                sr.stage_label,
                [sr],
                snap=snap,
                need_return_to_ready=need_return,
                return_move=return_move,
                extra_summary=[
                    f"Total duration: {t_d[-1]:.1f} s ({len(windows)} timed hold windows)"
                ],
            )

        elif stage == "fourier":
            splits = profile.raw.get("fourier", {}).get("splits") or list(_DEFAULT_FOURIER_SPLITS)
            pending_splits = [
                (idx, sp, str(sp["name"]))
                for idx, sp in enumerate(splits)
                if not is_completed(str(sp["name"]), str(sp["name"]))
            ]
            if not pending_splits:
                return

            snap, need_return, return_move = check_stage_entry(preflight_leadin=True)

            sub_runs = []
            for idx, sp, name in pending_splits:
                split_tag = str(sp.get("split", "training"))
                role_tag = str(sp.get("role", "train"))
                stretch = float(sp.get("stretch", 1.0))
                duration_s = float(config.fourier_base_duration_s * max(0.75, stretch))
                t_f, q_f, dq_f, ddq_f = build_fourier_trajectory(
                    profile.ready_rad,
                    duration_s=duration_s,
                    amplitude=config.fourier_amplitude_rad,
                    window=config.fourier_window,
                    seed=101 + idx,
                    lower_limits=lower + 0.05,
                    upper_limits=upper - 0.05,
                )
                sub_runs.append(
                    _PlannedSubRun(
                        key=name,
                        run_name=name,
                        run_dir=session_dir / name,
                        t_grid=t_f,
                        q_traj=q_f,
                        dq_traj=dq_f,
                        ddq_traj=ddq_f,
                        tau_ff_traj=None,
                        stiffness=kp_hold,
                        damping=kd_hold,
                        compensate_coriolis=False,
                        period_s=config.stream_period_s,
                        meta={
                            "experiment_id": name,
                            "profile": profile.name,
                            "split": split_tag,
                            "role": role_tag,
                            "amplitude_rad": float(config.fourier_amplitude_rad),
                            "fourier_window": config.fourier_window,
                            "command_lpf_cutoff_hz": float(config.command_lpf_cutoff_hz),
                        },
                        stage_label=f"fourier ({name}, split={split_tag}, role={role_tag})",
                    )
                )
            run_planned_stage(
                f"fourier ({len(sub_runs)} splits, {config.fourier_window})",
                sub_runs,
                snap=snap,
                need_return_to_ready=need_return,
                return_move=return_move,
            )

        elif stage == "wrist":
            from franka_twin.ident.payload import build_inertia_wrist_trajectory

            wrist_specs = [
                (name, split_tag, seed)
                for name, split_tag, seed in (
                    ("inertia_wrist_train", "training", 201),
                    ("inertia_wrist_val", "validation", 202),
                )
                if not is_completed(name, name)
            ]
            if not wrist_specs:
                return

            snap, need_return, return_move = check_stage_entry(preflight_leadin=True)

            vel_lim, acc_lim = get_kinematic_limits(rb.robot_model)
            sub_runs = []
            for name, split_tag, seed in wrist_specs:
                t_w, q_w, dq_w, ddq_w = build_inertia_wrist_trajectory(
                    profile.ready_rad,
                    duration_s=config.wrist_duration_s,
                    seed=seed,
                    lower_limits=lower + 0.05,
                    upper_limits=upper - 0.05,
                )
                # Respect configured velocity_scale / accel_scale by scaling excursion around ready_rad.
                v_ratio = float(np.max(np.abs(dq_w) / (vel_lim * config.velocity_scale)))
                a_ratio = float(np.max(np.abs(ddq_w) / (acc_lim * config.accel_scale)))
                peak_ratio = max(v_ratio, a_ratio)
                if peak_ratio > 1.0:
                    alpha = 0.95 / peak_ratio
                    q_w = profile.ready_rad + alpha * (q_w - profile.ready_rad)
                    dq_w = alpha * dq_w
                    ddq_w = alpha * ddq_w
                sub_runs.append(
                    _PlannedSubRun(
                        key=name,
                        run_name=name,
                        run_dir=session_dir / name,
                        t_grid=t_w,
                        q_traj=q_w,
                        dq_traj=dq_w,
                        ddq_traj=ddq_w,
                        tau_ff_traj=None,
                        stiffness=kp_hold,
                        damping=kd_hold,
                        compensate_coriolis=False,
                        period_s=config.stream_period_s,
                        meta={
                            "experiment_id": name,
                            "profile": profile.name,
                            "split": split_tag,
                            "role": "inertia_wrist",
                            "command_lpf_cutoff_hz": float(config.command_lpf_cutoff_hz),
                        },
                        stage_label=f"wrist ({name}, duration={config.wrist_duration_s:.1f} s)",
                    )
                )
            run_planned_stage(
                f"wrist ({len(sub_runs)} splits)",
                sub_runs,
                snap=snap,
                need_return_to_ready=need_return,
                return_move=return_move,
            )

        elif stage == "chirp":
            run_name = f"chirp_j{config.chirp_joint_index + 1}"
            if is_completed("chirp", run_name):
                return
            snap, need_return, return_move = check_stage_entry()
            q_base = profile.ready_rad if need_return else snap.q
            t_c, tau_ff = build_chirp_torque_profile(
                config.chirp_joint_index,
                amplitude_nm=config.chirp_amplitude_nm,
                duration_s=config.chirp_duration_s,
            )
            q_hold = np.repeat(q_base[None, :], len(t_c), axis=0)
            dq_zero = np.zeros_like(q_hold)
            sr = _PlannedSubRun(
                key="chirp",
                run_name=run_name,
                run_dir=session_dir / run_name,
                t_grid=t_c,
                q_traj=q_hold,
                dq_traj=dq_zero,
                ddq_traj=None,
                tau_ff_traj=tau_ff,
                stiffness=kp_step,
                damping=kd_step,
                compensate_coriolis=False,
                period_s=config.step_period_s,
                meta={
                    "experiment_id": run_name,
                    "profile": profile.name,
                    "split": "training",
                    "role": "chirp",
                    "joint_index": int(config.chirp_joint_index),
                    "amplitude_nm": float(config.chirp_amplitude_nm),
                    "command_lpf_cutoff_hz": float(config.command_lpf_cutoff_hz),
                },
                stage_label=f"chirp ({run_name}, amp={config.chirp_amplitude_nm:.2f} N*m)",
                hold_current_pose=True,
            )
            run_planned_stage(
                sr.stage_label,
                [sr],
                snap=snap,
                need_return_to_ready=need_return,
                return_move=return_move,
            )

    for stage in config.stages:
        active = stage
        Console().rule(f"Stage · {stage}")
        logger.info("Stage %s", stage)
        try:
            execute_stage(stage)
        except Exception:
            status[active] = "failed"
            logger.exception("Campaign failed at %s", active)
            persist()
            raise
    persist()
    return result
