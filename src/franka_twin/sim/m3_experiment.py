"""Offline M3 Eye-in-Hand & joint zero-offset benchmark runner (`sim2sim --suite m3`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from franka_twin.core.profile import load_profile
from franka_twin.core.run import RunData
from franka_twin.handeye import (
    BoardSpec,
    CameraIntrinsics,
    HandEyeFrame,
    HandEyeSession,
    build_board_object_points,
    compute_visual_joint_offset_observability,
    project_points,
    solve_handeye_ba,
)
from franka_twin.robot.safety import PayloadSpec
from franka_twin.sim.dynamics import RigidBodyModel, rot_z

REPO_ROOT = Path(__file__).resolve().parents[3]


def _nominal_flange_to_cam(profile_raw: dict[str, Any]) -> np.ndarray:
    """Build ^F T_C = ^F T_G @ ^G T_C from YAML nominal quaternion (wxyz)."""
    yaw_deg = float(profile_raw.get("flange_yaw_deg", 45.0))
    t_f_g = np.eye(4, dtype=np.float64)
    t_f_g[:3, :3] = rot_z(yaw_deg)

    cam_cfg = profile_raw["handeye"]["nominal_frames_in_gripper"]["d435i_color_optical_frame"]
    pos = np.asarray(cam_cfg["pos_m"], dtype=np.float64)
    w, x, y, z = [float(v) for v in cam_cfg["quat_wxyz"]]
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    r_g_c = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    t_g_c = np.eye(4, dtype=np.float64)
    t_g_c[:3, :3] = r_g_c
    t_g_c[:3, 3] = pos
    return t_f_g @ t_g_c


def _make_pose_set(ready_rad: np.ndarray, span_deg: float = 2.0) -> list[np.ndarray]:
    """Build the 15-pose benchmark set (Ready + each axis +/- span_deg)."""
    span = np.deg2rad(span_deg)
    poses = [ready_rad.copy()]
    for j in range(7):
        for s in (1.0, -1.0):
            q = ready_rad.copy()
            q[j] += s * span
            poses.append(q)
    return poses


def _synth_handeye_session(
    session_id: str,
    poses_true: list[np.ndarray],
    delta_q_true: np.ndarray,
    x_f_c: np.ndarray,
    y_o_b: np.ndarray,
    board: BoardSpec,
    intrinsics: CameraIntrinsics,
    rb_bare: RigidBodyModel,
    *,
    noise_px: float,
    rng: np.random.Generator,
    prefix: str = "f",
) -> HandEyeSession:
    obj_pts = build_board_object_points(board)
    corner_ids = np.arange(len(obj_pts), dtype=np.int64)
    frames: list[HandEyeFrame] = []
    for i, q_true in enumerate(poses_true):
        t_o_f = rb_bare.flange_pose(q_true)
        t_c_b = np.linalg.inv(x_f_c) @ np.linalg.inv(t_o_f) @ y_o_b
        pts_c = (t_c_b[:3, :3] @ obj_pts.T).T + t_c_b[:3, 3]
        uv = project_points(pts_c, intrinsics.K, intrinsics.dist_coeffs)
        if noise_px > 0.0:
            uv = uv + rng.normal(0.0, noise_px, uv.shape)
        t0 = float(i)
        frames.append(
            HandEyeFrame(
                frame_id=f"{prefix}_{i:02d}",
                session_id=session_id,
                q_raw=q_true - delta_q_true,
                corner_ids=corner_ids.copy(),
                image_points_px=uv,
                exposure_t_s=t0 + 0.5,
                stationary_interval_s=(t0, t0 + 1.0),
                max_vel_rad_s=0.0005,
                dictionary="DICT_4X4_100",
                image_width=intrinsics.width,
                image_height=intrinsics.height,
            )
        )
    return HandEyeSession(
        session_id=session_id,
        board=board,
        intrinsics=intrinsics,
        frames=frames,
        frozen_dictionary="DICT_4X4_100",
    )


def _synth_dwell_run_with_offset(
    poses_deg: np.ndarray,
    ready_rad: np.ndarray,
    delta_q_true: np.ndarray,
    rb: RigidBodyModel,
    *,
    run_id: str,
    bias_nm: np.ndarray,
    noise_tau: float,
    rng: np.random.Generator,
) -> RunData:
    dt = 0.001
    dwell_len = 200
    t_list, q_list, dq_list, tau_list, segs = [], [], [], [], []
    cursor = 0
    for pid, off_deg in enumerate(poses_deg):
        q_target = ready_rad + np.deg2rad(off_deg)
        for approach_dir in (1, -1):
            q_raw = q_target.copy()
            q_true = q_raw + delta_q_true
            tau_true = rb.gravity(q_true) + bias_nm
            tau_blk = np.repeat(tau_true[None, :], dwell_len, axis=0)
            if noise_tau > 0.0:
                tau_blk = tau_blk + rng.normal(0.0, noise_tau, tau_blk.shape)
            t_blk = np.arange(cursor, cursor + dwell_len, dtype=np.float64) * dt
            t_list.append(t_blk)
            q_list.append(np.repeat(q_raw[None, :], dwell_len, axis=0))
            dq_list.append(np.zeros((dwell_len, 7), dtype=np.float64))
            tau_list.append(tau_blk)
            segs.append(
                {
                    "id": len(segs) + 1,
                    "role": "dwell",
                    "pair_id": f"pose_{pid:02d}",
                    "approach_dir": int(approach_dir),
                    "target_q": q_target.tolist(),
                    "start": cursor,
                    "end": cursor + dwell_len,
                    "contiguous_start": cursor,
                    "usable": True,
                }
            )
            cursor += dwell_len
    t_abs = np.concatenate(t_list)
    n = len(t_abs)
    return RunData(
        meta={"experiment_id": run_id, "source": "synthetic", "role": "dwells"},
        segments=segs,
        arrays={
            "t_abs": t_abs,
            "t_rel": t_abs.copy(),
            "dt": np.full(n, dt, dtype=np.float64),
            "t_robot_ms": np.rint(t_abs * 1000.0).astype(np.int64),
            "q": np.vstack(q_list),
            "dq": np.vstack(dq_list),
            "tau_J": np.vstack(tau_list),
            "tau_cmd": np.zeros((n, 7), dtype=np.float64),
            "m_ee": np.zeros(n, dtype=np.float64),
            "m_load": np.zeros(n, dtype=np.float64),
            "m_total": np.zeros(n, dtype=np.float64),
        },
    )


def run_m3_offline_experiment(
    output_dir: str | Path,
    *,
    seed: int = 42,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Run offline M3 visual observability, noise-free BA, and 4-way noisy fusion benchmarks."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    gripper = load_profile(REPO_ROOT / "configs" / "dm4310_d435i.yaml")
    rb_bare = RigidBodyModel("panda")
    x_true = _nominal_flange_to_cam(gripper.raw)
    board = BoardSpec()
    intrinsics = CameraIntrinsics(
        width=1280,
        height=720,
        K=np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64),
        dist_coeffs=np.zeros(5, dtype=np.float64),
    )

    # Board centered 0.42 m in front of camera at Ready, parallel to image plane
    t_o_c_ready = rb_bare.flange_pose(gripper.ready_rad) @ x_true
    t_c_b_ready = np.eye(4, dtype=np.float64)
    t_c_b_ready[2, 3] = 0.42
    y_true = t_o_c_ready @ t_c_b_ready

    # 1. Exact §5.4 15-pose visual observability check
    poses_15 = _make_pose_set(gripper.ready_rad, span_deg=2.0)
    obs_res = compute_visual_joint_offset_observability(
        poses_15, x_true, y_true, build_board_object_points(board), intrinsics, rb_bare
    )

    # 2. Noise-free J2-J6 recovery benchmark ([2, -1, 3, -2, 1.5] mrad)
    dq_true = np.array([0.0, 2.0, -1.0, 3.0, -2.0, 1.5, 0.0], dtype=np.float64) * 1e-3
    clean_session = _synth_handeye_session(
        "clean_15", poses_15, dq_true, x_true, y_true, board, intrinsics, rb_bare, noise_px=0.0, rng=rng, prefix="c"
    )
    clean_ba = solve_handeye_ba([clean_session], rb_bare, X_init=x_true)
    clean_max_err = float(np.max(np.abs(clean_ba.joint_offset.delta_q_rad[1:6] - dq_true[1:6])))

    # 3. Noisy 4-way comparison (none / gravity / handeye / fusion) with eccentric payload
    poses_train = _make_pose_set(gripper.ready_rad, span_deg=8.0)
    # Use a slightly different board pose for heldout localization + scoring frames
    y_held = y_true.copy()
    y_held[:3, 3] += np.array([0.03, -0.02, 0.04])
    y_held[:3, :3] = y_held[:3, :3] @ rot_z(12.0)
    poses_held_loc = [poses_train[i] + rng.normal(0.0, 0.02, 7) for i in range(0, 6)]
    poses_held_score = [poses_train[i] + rng.normal(0.0, 0.025, 7) for i in range(6, 12)]

    s_train = _synth_handeye_session(
        "train_he", poses_train, dq_true, x_true, y_true, board, intrinsics, rb_bare, noise_px=0.35, rng=rng, prefix="tr"
    )
    s_held = _synth_handeye_session(
        "held_he",
        poses_held_loc + poses_held_score,
        dq_true,
        x_true,
        y_held,
        board,
        intrinsics,
        rb_bare,
        noise_px=0.35,
        rng=rng,
        prefix="hl",
    )
    loc_ids = [f.frame_id for f in s_held.frames[:6]]
    score_ids = [f.frame_id for f in s_held.frames[6:]]

    ecc_payload = PayloadSpec(
        mass_kg=0.76,
        com_m=(0.015, -0.020, 0.055),
        inertia_col_major=tuple((np.eye(3) * 0.0015).ravel(order="F")),
    )
    rb_loaded = RigidBodyModel("panda", payload=ecc_payload)
    offsets_deg = np.asarray(gripper.raw["dwell_poses_deg"], dtype=np.float64)
    bias_nm = np.array([0.05, -0.08, 0.04, 0.06, -0.02, 0.03, -0.01], dtype=np.float64)
    bare_run = _synth_dwell_run_with_offset(
        offsets_deg, gripper.ready_rad, dq_true, rb_bare, run_id="m3_bare", bias_nm=bias_nm, noise_tau=0.015, rng=rng
    )
    loaded_run = _synth_dwell_run_with_offset(
        offsets_deg, gripper.ready_rad, dq_true, rb_loaded, run_id="m3_loaded", bias_nm=bias_nm, noise_tau=0.015, rng=rng
    )
    from franka_twin.ident.joint_offset import compare_joint_offset_modes
    from franka_twin.ident.payload import extract_dwell_observations

    bare_obs = extract_dwell_observations(bare_run)
    loaded_obs = extract_dwell_observations(loaded_run)

    modes = compare_joint_offset_modes(
        rb_bare,
        bare_dwells=bare_obs,
        loaded_dwells=loaded_obs,
        handeye_sessions=[s_train, s_held],
        localization_frame_ids=loc_ids,
        scoring_frame_ids=score_ids,
        X_init=x_true,
        train_count=8,
        sigma_tau_nm=0.015,
        sigma_px=0.35,
    )

    figures: list[str] = []
    if generate_plots:
        from franka_twin.sim.plotting import plot_m3_handeye_and_joint_offset

        figures.extend(
            plot_m3_handeye_and_joint_offset(
                obs_res.singular_values,
                modes,
                dq_true,
                out_base=out / "figures" / "fig6_m3_joint_offset_and_handeye",
            )
        )

    summary = {
        "output_dir": str(out),
        "observability": {
            "rank": int(obs_res.rank),
            "singular_values_px_per_rad": [float(v) for v in obs_res.singular_values],
            "observable_mask": [bool(v) for v in obs_res.observable_mask],
        },
        "clean_ba": {
            "true_delta_q_mrad": (dq_true * 1000.0).tolist(),
            "est_delta_q_mrad": (clean_ba.joint_offset.delta_q_rad * 1000.0).tolist(),
            "max_j2_j6_error_rad": clean_max_err,
            "train_reprojection_rms_px": float(clean_ba.train_reprojection_rms_px),
        },
        "modes": {
            name: {
                "reprojection_rms_px": float(entry["heldout_reprojection_rms_px"]),
                "gravity_rms_nm": float(entry["heldout_gravity_rms_nm"]),
                "delta_q_mrad": (entry["joint_offset"].delta_q_rad * 1000.0).tolist(),
                "j2_j6_rmse_mrad": float(
                    np.sqrt(np.mean((entry["joint_offset"].delta_q_rad[1:6] - dq_true[1:6]) ** 2)) * 1000.0
                ),
                "payload_mass_kg": entry["payload_mass_kg"],
                "payload_com_flange_m": (
                    entry["payload_com_flange_m"].tolist()
                    if entry["payload_com_flange_m"] is not None
                    else None
                ),
            }
            for name, entry in modes.items()
        },
        "figures": figures,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
