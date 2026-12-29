"""Live Intel RealSense D435i Eye-in-Hand capture and stationary ChArUco acquisition."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from franka_twin.core.profile import RobotProfile
from franka_twin.handeye.capture import (
    BoardSpec,
    CameraIntrinsics,
    HandEyeFrame,
    HandEyeSession,
    build_board_object_points,
    detect_charuco_corners_in_image,
    save_handeye_session,
    validate_handeye_session,
)
from franka_twin.handeye.solve import (
    compute_visual_joint_offset_observability,
    initialize_handeye_ax_xb,
    solve_pnp_board,
)
from franka_twin.robot.client import DeskLoadMode, FrankaClient
from franka_twin.robot.excite import quintic_blend
from franka_twin.robot.safety import get_kinematic_limits


@dataclass(frozen=True)
class CapturedImage:
    """Single color image paired with a host monotonic timestamp."""

    bgr: np.ndarray
    timestamp_s: float


class CameraBackend(Protocol):
    """Minimal camera abstraction so live RealSense and offline tests share capture logic."""

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def get_intrinsics(self) -> CameraIntrinsics: ...

    def capture_frame(self) -> CapturedImage: ...

    def __enter__(self) -> CameraBackend: ...

    def __exit__(self, exc_type, exc_value, traceback) -> None: ...


class RealSenseCameraBackend:
    """Lazy-imported Intel RealSense D435i color stream backend (`[handeye]` extra)."""

    def __init__(
        self,
        *,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        warmup_frames: int = 30,
        timeout_ms: int = 2000,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.warmup_frames = int(warmup_frames)
        self.timeout_ms = int(timeout_ms)
        self._pipeline = None
        self._profile = None
        self._intrinsics: CameraIntrinsics | None = None

    def start(self) -> None:
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise ImportError(
                "Install optional [handeye] extra (`uv sync --extra handeye`) for D435i capture."
            ) from exc

        ctx = rs.context()
        if len(ctx.query_devices()) == 0:
            raise RuntimeError(
                "No Intel RealSense USB camera detected. Connect the D435i over USB and retry."
            )

        pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        try:
            profile = pipeline.start(cfg)
        except RuntimeError as exc:
            if "No device connected" in str(exc):
                raise RuntimeError(
                    "No Intel RealSense USB camera detected. Connect the D435i over USB and retry."
                ) from exc
            raise
        try:
            color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
            intr = color_stream.get_intrinsics()
            K = np.array(
                [
                    [intr.fx, 0.0, intr.ppx],
                    [0.0, intr.fy, intr.ppy],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            dist = np.zeros(5, dtype=np.float64)
            coeffs = np.asarray(intr.coeffs, dtype=np.float64).ravel()
            dist[: min(5, coeffs.size)] = coeffs[:5]
            self._intrinsics = CameraIntrinsics(
                width=int(intr.width),
                height=int(intr.height),
                K=K,
                dist_coeffs=dist,
            )
            for _ in range(max(0, self.warmup_frames)):
                pipeline.wait_for_frames(self.timeout_ms)
        except Exception:
            pipeline.stop()
            raise
        self._pipeline = pipeline
        self._profile = profile

    def stop(self) -> None:
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None
            self._profile = None

    def get_intrinsics(self) -> CameraIntrinsics:
        if self._intrinsics is None:
            raise RuntimeError("RealSense camera has not been started")
        return self._intrinsics

    def capture_frame(self) -> CapturedImage:
        if self._pipeline is None:
            raise RuntimeError("RealSense camera has not been started")
        frames = self._pipeline.wait_for_frames(self.timeout_ms)
        t_mono = time.monotonic()
        color = frames.get_color_frame()
        if not color:
            raise RuntimeError("RealSense returned an empty color frame")
        bgr = np.asanyarray(color.get_data()).copy()
        return CapturedImage(bgr=bgr, timestamp_s=t_mono)

    def __enter__(self) -> RealSenseCameraBackend:
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.stop()


def board_spec_from_profile(profile: RobotProfile) -> BoardSpec:
    """Build a `BoardSpec` from `profile.raw['handeye']['charuco']` with DFOPTIX defaults."""
    charuco = profile.raw.get("handeye", {}).get("charuco", {})
    return BoardSpec(
        squares_x=int(charuco.get("squares_x", 12)),
        squares_y=int(charuco.get("squares_y", 9)),
        square_length_m=float(charuco.get("square_length_m", 0.015)),
        marker_length_m=float(charuco.get("marker_length_m", 0.01125)),
        dictionary=str(charuco.get("dictionary", "auto")),
    )


def _save_bgr_image(path: Path, bgr: np.ndarray) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), bgr):
        raise OSError(f"Failed to write captured image to {path}")


def capture_stationary_handeye_frame(
    client: FrankaClient,
    camera: CameraBackend,
    board: BoardSpec,
    *,
    session_id: str,
    frame_id: str,
    frozen_dictionary: str | None = None,
    settle_s: float = 0.5,
    sample_period_s: float = 0.02,
    max_vel_tol_rad_s: float = 0.003,
    max_ptp_rad: float = 1e-3,
    min_corners: int = 12,
    save_image_path: Path | None = None,
) -> tuple[HandEyeFrame, str]:
    """Capture one image strictly bracketed inside a verified stationary robot interval."""
    if settle_s <= 0.0 or sample_period_s <= 0.0:
        raise ValueError("settle_s and sample_period_s must be positive")
    intr = camera.get_intrinsics()
    t_start = time.monotonic()
    qs: list[np.ndarray] = []
    dqs: list[np.ndarray] = []

    def _poll_once() -> None:
        snap = client.read_snapshot()
        if snap.has_errors or snap.current_errors:
            raise RuntimeError(f"Robot has active errors during hand-eye capture: {snap.current_errors}")
        qs.append(snap.q.copy())
        dqs.append(snap.dq.copy())

    _poll_once()
    half_settle = 0.5 * settle_s
    while time.monotonic() - t_start < half_settle:
        time.sleep(min(sample_period_s, max(0.0, half_settle - (time.monotonic() - t_start))))
        _poll_once()

    captured = camera.capture_frame()
    _poll_once()
    while (time.monotonic() - t_start < settle_s) or (time.monotonic() <= captured.timestamp_s):
        remaining = max(0.0, settle_s - (time.monotonic() - t_start))
        time.sleep(min(sample_period_s, remaining if remaining > 0.0 else sample_period_s))
        _poll_once()
    t_end = time.monotonic()

    if not (t_start <= captured.timestamp_s <= t_end and t_start < t_end):
        raise RuntimeError(
            f"Captured exposure timestamp {captured.timestamp_s:.6f}s is outside "
            f"stationary interval [{t_start:.6f}, {t_end:.6f}]s"
        )

    q_arr = np.asarray(qs, dtype=np.float64)
    dq_arr = np.asarray(dqs, dtype=np.float64)
    # Real Panda state.dq has ~0.009 rad/s single-tick encoder differentiation noise even when
    # dead still (ptp(q) ~ 2e-5 rad). Measure true motion via window-mean velocity + q excursion rate.
    span_s = max(t_end - t_start, 1e-6)
    ptp_q = float(np.max(np.ptp(q_arr, axis=0)))
    mean_vel = float(np.max(np.abs(dq_arr.mean(axis=0))))
    effective_vel = max(mean_vel, ptp_q / span_s)
    if effective_vel > max_vel_tol_rad_s:
        raise RuntimeError(
            f"Arm not stationary during capture: effective_vel={effective_vel:.5f} > {max_vel_tol_rad_s:.5f} rad/s"
        )
    if ptp_q > max_ptp_rad:
        raise RuntimeError(
            f"Joint drift during capture: max_ptp(q)={ptp_q:.5f} > {max_ptp_rad:.5f} rad"
        )

    ids, pts, detected_dict = detect_charuco_corners_in_image(
        captured.bgr, board, frozen_dictionary=frozen_dictionary
    )
    if len(ids) < min_corners:
        raise ValueError(f"Detected only {len(ids)} ChArUco corners (minimum {min_corners})")

    if save_image_path is not None:
        _save_bgr_image(save_image_path, captured.bgr)

    frame = HandEyeFrame(
        frame_id=frame_id,
        session_id=session_id,
        q_raw=q_arr.mean(axis=0),
        corner_ids=ids,
        image_points_px=pts,
        exposure_t_s=float(captured.timestamp_s),
        stationary_interval_s=(float(t_start), float(t_end)),
        max_vel_rad_s=effective_vel,
        dictionary=detected_dict,
        image_width=intr.width,
        image_height=intr.height,
    )
    return frame, detected_dict


def _summarize_observability(
    frames: Sequence[HandEyeFrame],
    board: BoardSpec,
    intr: CameraIntrinsics,
    robot_model: str,
) -> str:
    if len(frames) < 6:
        return f"Captured {len(frames)} frames (need >= 6 for AX=XB & observability preview)."
    from franka_twin.sim.dynamics import RigidBodyModel

    rb = RigidBodyModel(robot_model)  # type: ignore[arg-type]
    obj_all = build_board_object_points(board)
    flange_poses: list[np.ndarray] = []
    cam_to_board_poses: list[np.ndarray] = []
    qs: list[np.ndarray] = []
    for f in frames:
        flange_poses.append(rb.flange_pose(f.q_raw))
        cam_to_board_poses.append(solve_pnp_board(obj_all[f.corner_ids], f.image_points_px, intr))
        qs.append(f.q_raw)
    X_init, _ = initialize_handeye_ax_xb(flange_poses, cam_to_board_poses)
    y_candidates = [T_f @ X_init @ T_cb for T_f, T_cb in zip(flange_poses, cam_to_board_poses)]
    # Use the first pose as a fast rank-preview reference (full mean is computed in BA).
    obs = compute_visual_joint_offset_observability(
        np.asarray(qs, dtype=np.float64),
        X_init,
        y_candidates[0],
        obj_all,
        intr,
        rb,
    )
    sv = ", ".join(f"{v:.2f}" for v in obs.singular_values[:5])
    return f"Frames={len(frames)} | observability rank={obs.rank} | top-5 SV=[{sv}] px/rad"


def _finalize_and_save(
    session_dir: Path,
    session_id: str,
    board: BoardSpec,
    intr: CameraIntrinsics,
    frames: list[HandEyeFrame],
    frozen_dict: str | None,
) -> HandEyeSession:
    if not frames:
        raise RuntimeError("No hand-eye frames were captured; nothing saved.")
    session = HandEyeSession(
        session_id=session_id,
        board=board,
        intrinsics=intr,
        frames=frames,
        frozen_dictionary=frozen_dict or frames[0].dictionary,
    )
    issues = validate_handeye_session(session)
    if issues:
        raise ValueError("Hand-eye session validation failed: " + "; ".join(issues))
    save_handeye_session(session_dir, session)
    return session


def run_interactive_handeye_capture(
    client: FrankaClient,
    camera: CameraBackend,
    board: BoardSpec,
    session_dir: str | Path,
    *,
    session_id: str | None = None,
    robot_model: str = "panda",
    settle_s: float = 0.5,
    min_corners: int = 12,
    save_images: bool = True,
    prompt_fn: Callable[[str], str] = input,
) -> HandEyeSession:
    """Zero-motion interactive capture: operator positions arm manually and triggers frames."""
    out_dir = Path(session_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sid = session_id or out_dir.name
    intr = camera.get_intrinsics()
    frames: list[HandEyeFrame] = []
    frozen_dict: str | None = None if board.dictionary == "auto" else board.dictionary
    counter = 0

    print(
        f"Interactive hand-eye capture ready (session={sid}, "
        f"board={board.squares_x}x{board.squares_y}, dict={frozen_dict or 'auto'})."
    )
    print("Commands: [Enter]=capture frame, [d]=drop last, [s]=status/observability, [q]=save & quit")

    while True:
        cmd = prompt_fn(f"[frames={len(frames)}, dict={frozen_dict or 'auto'}] > ").strip().lower()
        if cmd == "q":
            break
        if cmd == "d":
            if frames:
                removed = frames.pop()
                print(f"Dropped frame {removed.frame_id}.")
            else:
                print("No frames to drop.")
            continue
        if cmd == "s":
            try:
                print(_summarize_observability(frames, board, intr, robot_model))
            except Exception as exc:
                print(f"Observability preview failed: {exc}")
            continue
        if cmd != "":
            print(f"Unknown command {cmd!r}; use Enter, d, s, or q.")
            continue

        frame_id = f"frame_{counter:03d}"
        img_path = out_dir / "images" / f"{frame_id}.png" if save_images else None
        try:
            frame, detected = capture_stationary_handeye_frame(
                client,
                camera,
                board,
                session_id=sid,
                frame_id=frame_id,
                frozen_dictionary=frozen_dict,
                settle_s=settle_s,
                min_corners=min_corners,
                save_image_path=img_path,
            )
            if frozen_dict is None:
                frozen_dict = detected
                print(f"Locked ChArUco dictionary for this session: {frozen_dict}")
            frames.append(frame)
            counter += 1
            print(
                f"Captured {frame_id}: {len(frame.corner_ids)} corners, "
                f"max|dq|={frame.max_vel_rad_s:.5f} rad/s, dict={frame.dictionary}"
            )
        except Exception as exc:
            print(f"Capture rejected: {exc}")

    return _finalize_and_save(out_dir, sid, board, intr, frames, frozen_dict)


def run_automated_handeye_capture(
    client: FrankaClient,
    camera: CameraBackend,
    board: BoardSpec,
    poses_rad: np.ndarray,
    session_dir: str | Path,
    *,
    profile: RobotProfile,
    session_id: str | None = None,
    desk_load_mode: DeskLoadMode = "runtime",
    move_duration_s: float = 3.5,
    settle_s: float = 0.8,
    min_corners: int = 12,
    velocity_scale: float = 0.3,
    accel_scale: float = 0.3,
    save_images: bool = True,
    confirm_per_pose: bool = False,
    return_to_ready: bool = True,
    confirm_fn: Callable[[str], bool] | None = None,
) -> HandEyeSession:
    """Automated torque-mode hand-eye capture with full inter-pose preflight.

    Defaults to ``desk_load_mode="runtime"`` (allows zero, Desk-only ``m_ee``,
    or FCI-only ``m_load`` while still forbidding double load) and a single
    upfront ``RUN`` confirmation after full stride=1 preflight, saving
    incrementally after every captured frame.
    """
    from franka_twin.robot.campaign import default_interactive_confirm, resolve_tool_geometry
    from franka_twin.robot.safety import assert_bare_desk_load
    from franka_twin.sim.dynamics import RigidBodyModel

    if confirm_fn is None:
        confirm_fn = default_interactive_confirm
    if desk_load_mode not in ("bare-only", "explicit-nonzero", "runtime"):
        raise ValueError(f"Invalid desk_load_mode: {desk_load_mode!r}")
    poses = np.asarray(poses_rad, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] != 7 or len(poses) == 0 or not np.isfinite(poses).all():
        raise ValueError("poses_rad must be a non-empty finite (N, 7) array")
    tool_box, bare_flange = resolve_tool_geometry(profile)
    rb = RigidBodyModel(profile.robot_model, tool_collision_box_m=tool_box)  # type: ignore[arg-type]
    vel_lim, acc_lim = get_kinematic_limits(profile.robot_model)  # type: ignore[arg-type]
    max_vel = vel_lim * velocity_scale
    max_acc = acc_lim * accel_scale

    # Verify load invariants and preflight every pose and inter-pose transition before moving.
    snap = client.read_snapshot()
    if desk_load_mode == "runtime":
        snap.assert_runtime_load("none")
    else:
        assert_bare_desk_load(
            snap.m_ee,
            snap.m_load,
            snap.m_total,
            allow_nonzero=desk_load_mode == "explicit-nonzero",
        )
    def _preflight_quintic(q_start: np.ndarray, q_end: np.ndarray, label: str) -> None:
        hit, contacts = rb.check_self_collision(q_end)
        if hit:
            raise RuntimeError(f"{label} collides: {contacts}")
        t_grid = np.linspace(
            0.0, move_duration_s, max(101, int(np.ceil(move_duration_s * 1000)) + 1)
        )
        span = q_end - q_start
        q_path = np.empty((len(t_grid), 7), dtype=np.float64)
        dq_path = np.empty_like(q_path)
        ddq_path = np.empty_like(q_path)
        for k, t_val in enumerate(t_grid):
            s, sd, sdd = quintic_blend(float(t_val), move_duration_s)
            q_path[k] = q_start + s * span
            dq_path[k] = sd * span
            ddq_path[k] = sdd * span
        ok, issues = rb.check_trajectory_safety(
            q_path, dq_path, ddq_path, stride=1, max_vel=max_vel, max_acc=max_acc
        )
        if not ok:
            raise RuntimeError(f"{label} failed preflight: {issues[:3]}")

    prev_q = snap.q.copy()
    for i, target_q in enumerate(poses):
        _preflight_quintic(prev_q, target_q, f"Hand-eye pose {i}")
        prev_q = target_q.copy()
    if return_to_ready:
        _preflight_quintic(prev_q, profile.ready_rad, "Hand-eye return to ready")

    def _load_line(s) -> str:
        return f"Load ({desk_load_mode}): m_ee={s.m_ee:.4f}, m_load={s.m_load:.4f}, m_total={s.m_total:.4f} kg"

    if not confirm_per_pose:
        est_s = len(poses) * (move_duration_s + 0.3 + settle_s) + (
            move_duration_s if return_to_ready else 0.0
        )
        ready_line = (
            f"Return to ready: yes ({move_duration_s:.2f} s after final pose)\n"
            if return_to_ready
            else "Return to ready: no\n"
        )
        summary = (
            f"Hand-eye auto tour ({len(poses)} poses, incremental save)\n"
            f"{_load_line(snap)}\n"
            f"First target q (deg): {np.round(np.rad2deg(poses[0]), 2).tolist()}\n"
            f"Last target q (deg):  {np.round(np.rad2deg(poses[-1]), 2).tolist()}\n"
            f"Per pose: move {move_duration_s:.2f} s + settle {settle_s:.2f} s "
            f"(~{est_s:.0f} s total)\n"
            f"{ready_line}"
            f"Dense stride=1 preflight: CLEAR ({len(poses)}/{len(poses)} poses"
            f"{' + return to ready' if return_to_ready else ''})"
        )
        if not confirm_fn(summary):
            raise RuntimeError("Hand-eye auto capture declined by operator; nothing saved.")

    out_dir = Path(session_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sid = session_id or out_dir.name
    intr = camera.get_intrinsics()
    frames: list[HandEyeFrame] = []
    frozen_dict: str | None = None if board.dictionary == "auto" else board.dictionary
    saved_session: HandEyeSession | None = None
    moved = False

    for i, target_q in enumerate(poses):
        if confirm_per_pose:
            snap_pose = client.read_snapshot()
            summary = (
                f"Hand-eye auto pose {i + 1}/{len(poses)}\n"
                f"{_load_line(snap_pose)}\n"
                f"Target q (deg): {np.round(np.rad2deg(target_q), 2).tolist()}\n"
                f"Move duration: {move_duration_s:.2f} s, settle: {settle_s:.2f} s\n"
                "Stride=1 preflight: CLEAR"
            )
            if not confirm_fn(summary):
                print(f"Skipping pose {i}.")
                continue
        client.move_joints_torque(
            target_q,
            duration_s=move_duration_s,
            preflight_check=True,
            tool_collision_box_m=tool_box,
            bare_flange=bare_flange,
            desk_load_mode=desk_load_mode,
            velocity_scale=velocity_scale,
            accel_scale=accel_scale,
        )
        moved = True
        # Allow Panda Idle brake a brief moment to damp any residual stop velocity before capture.
        time.sleep(0.3)
        frame_id = f"frame_{i:03d}"
        img_path = out_dir / "images" / f"{frame_id}.png" if save_images else None
        try:
            frame, detected = capture_stationary_handeye_frame(
                client,
                camera,
                board,
                session_id=sid,
                frame_id=frame_id,
                frozen_dictionary=frozen_dict,
                settle_s=settle_s,
                min_corners=min_corners,
                save_image_path=img_path,
            )
            if frozen_dict is None:
                frozen_dict = detected
                print(f"  [LOCK] Frozen ChArUco dictionary: {frozen_dict}")
            frames.append(frame)
            saved_session = _finalize_and_save(out_dir, sid, board, intr, frames, frozen_dict)
            print(
                f"  [OK] {frame_id}: {len(frame.corner_ids)} corners, "
                f"vel={frame.max_vel_rad_s:.5f} rad/s (saved {len(frames)}/{len(poses)})"
            )
        except Exception as exc:
            print(f"  [WARN] Pose {i} capture rejected ({exc}); keeping prior {len(frames)} frames.")

    if return_to_ready and moved:
        should_return = True
        if confirm_per_pose:
            snap_ret = client.read_snapshot()
            ret_summary = (
                "Hand-eye auto: return to ready\n"
                f"{_load_line(snap_ret)}\n"
                f"Target ready q (deg): {np.round(np.rad2deg(profile.ready_rad), 2).tolist()}\n"
                f"Move duration: {move_duration_s:.2f} s\n"
                "Stride=1 preflight: CLEAR"
            )
            should_return = bool(confirm_fn(ret_summary))
        if should_return:
            client.move_joints_torque(
                profile.ready_rad,
                duration_s=move_duration_s,
                preflight_check=True,
                tool_collision_box_m=tool_box,
                bare_flange=bare_flange,
                desk_load_mode=desk_load_mode,
                velocity_scale=velocity_scale,
                accel_scale=accel_scale,
            )
            print("  [OK] Returned to ready pose.")

    if saved_session is not None:
        return saved_session
    return _finalize_and_save(out_dir, sid, board, intr, frames, frozen_dict)
