"""Offline M3 checks with a synthetic fixed board and known joint offsets."""

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from franka_twin.cli import main
from franka_twin.core import load_profile
from franka_twin.handeye import (
    BoardSpec,
    CameraIntrinsics,
    HandEyeFrame,
    HandEyeSession,
    build_board_object_points,
    compute_visual_joint_offset_observability,
    detect_charuco_corners_in_image,
    initialize_handeye_ax_xb,
    load_handeye_session,
    project_points,
    save_handeye_session,
    se3_exp,
    se3_log,
    solve_ax_xb_daniilidis,
    solve_ax_xb_park,
    solve_ax_xb_tsai,
    solve_handeye_ba,
    solve_pnp_board,
    validate_handeye_session,
)
from franka_twin.handeye.solve import render_handeye_report_md, split_handeye_holdout
from franka_twin.ident.joint_offset import (
    JointOffsetEstimate,
    compare_joint_offset_modes,
    identify_joint_offset_from_gravity,
    identify_joint_offset_fusion,
)
from franka_twin.ident.payload import DwellObservation
from franka_twin.sim import RigidBodyModel

PROFILE = load_profile(Path(__file__).resolve().parents[1] / "configs/dm4310_d435i.yaml")
READY = PROFILE.ready_rad
D = np.array([0, 2, -1, 3, -2, 1.5, 0]) * 1e-3
K = np.array([[900.0, 0, 640], [0, 900, 360], [0, 0, 1]])
CAM = CameraIntrinsics(1280, 720, K, np.zeros(5))
BOARD = BoardSpec()
POINTS = build_board_object_points(BOARD)
STEPS = np.deg2rad(2) * np.eye(7)
Q = READY + np.vstack((np.zeros(7), STEPS, -STEPS))
MASK = np.array([False, True, True, True, True, True, False])


@pytest.fixture(scope="module")
def rb():
    return RigidBodyModel()


@pytest.fixture(scope="module")
def poses(rb):
    cfg = PROFILE.raw["handeye"]
    mount = cfg["nominal_frames_in_gripper"][cfg["camera_frame"]]
    g = np.eye(4)
    g[:3, :3] = Rotation.from_quat(np.roll(mount["quat_wxyz"], -1)).as_matrix()
    g[:3, 3] = mount["pos_m"]
    x = se3_exp([0, 0, 0, 0, 0, np.deg2rad(PROFILE.flange_yaw_deg)]) @ g
    y = rb.flange_pose(READY) @ x @ se3_exp([0, 0, 0.42, 0, 0, 0])
    return x, y


def session(rb, x, y, sid="a", q=Q, delta=D, noise=0, seed=123, camera=CAM):
    rng = np.random.default_rng(seed)
    frames = []
    for i, qi in enumerate(q):
        z = np.linalg.solve(rb.flange_pose(qi + delta) @ x, y)
        ids = np.arange(len(POINTS))
        px = project_points(POINTS @ z[:3, :3].T + z[:3, 3], camera.K, camera.dist_coeffs)
        px += rng.normal(scale=noise, size=px.shape)
        frames.append(
            HandEyeFrame(
                f"{sid}{i}",
                sid,
                qi,
                ids,
                px,
                float(i),
                (i - 0.1, i + 0.1),
                0.001,
                "DICT_5X5_100",
                1280,
                720,
            )
        )
    return HandEyeSession(sid, BOARD, camera, frames)


def test_documented_spectrum_and_recovery(rb, poses):
    x, y = poses
    assert POINTS.shape == (88, 3)
    assert_allclose(POINTS.mean(axis=0), 0, atol=1e-15)
    assert_allclose(np.diff(POINTS[:11, 0]), 0.015)
    for h in (1e-5, 5e-6):
        obs = compute_visual_joint_offset_observability(
            Q, x, y, POINTS, CAM, rb, eps_rot=h, eps_trans=h
        )
        assert obs.rank == 5
        assert_allclose(obs.singular_values[:5], [637, 399, 269, 220, 71], atol=0.6)
        assert np.max(obs.singular_values[5:]) < 1e-5
        np.testing.assert_array_equal(obs.observable_mask, MASK)
    result = solve_handeye_ba([session(rb, x, y)], rb, X_init=x)
    assert result.train_reprojection_rms_px < 1e-8
    assert_allclose(result.joint_offset.delta_q_rad, D, atol=1e-8, rtol=0)
    assert_allclose(result.X_flange_to_cam, x, atol=1e-8)
    assert_allclose(result.board_poses_by_session["a"], y, atol=1e-8)


def test_se3_distortion_and_pnp(poses):
    x, _ = poses
    assert_allclose(se3_exp(se3_log(x)), x, atol=1e-14)
    xi = np.array([0.12, 0.03, -0.11, 0.5, -0.3, 0.18])
    assert_allclose(se3_log(se3_exp(xi)), xi, atol=1e-14)
    assert_allclose(se3_exp(-xi) @ se3_exp(xi), np.eye(4), atol=1e-14)
    cam = replace(CAM, dist_coeffs=np.array([-0.12, 0.04, 0.003, -0.008, 0.001]))
    z = se3_exp([0.03, -0.04, 0.44, 0.22, -0.1, 0.3])
    p = POINTS @ z[:3, :3].T + z[:3, 3]
    px = project_points(p, K, cam.dist_coeffs)
    assert_allclose(solve_pnp_board(POINTS, px, cam), z, atol=1e-12)
    ids = [0, 10, 77, 87]
    assert_allclose(solve_pnp_board(POINTS[ids], px[ids], cam), z, atol=1e-12)
    assert_allclose(solve_pnp_board(POINTS, px, cam, init_pose=z), z, atol=1e-12)
    with pytest.raises(ValueError):
        solve_pnp_board(POINTS[:8], px[:8], cam)


def test_ax_xb_multi_session(rb, poses):
    x, y = poses
    moved = y @ se3_exp([0.03, 0.02, 0.01, 0.02, -0.1, 0.03])
    p, z = {}, {}
    for sid, board, qs in (("a", y, Q), ("b", moved, Q[::-1])):
        p[sid] = np.stack([rb.flange_pose(q) for q in qs])
        z[sid] = np.linalg.inv(p[sid] @ x) @ board
        a = np.linalg.inv(p[sid][0]) @ p[sid][1:]
        b = z[sid][0] @ np.linalg.inv(z[sid][1:])
        for method in (solve_ax_xb_tsai, solve_ax_xb_park, solve_ax_xb_daniilidis):
            est = method(a, b)
            assert_allclose(a @ est, est @ b, atol=1e-12)
            assert_allclose(est, x, atol=1e-12)
    est, info = initialize_handeye_ax_xb(p, z)
    assert len(info["ranking"]) == 3
    assert_allclose(est, x, atol=1e-12)
    first = session(rb, x, y, delta=np.zeros(7))
    second = session(rb, x, moved, "b", delta=np.zeros(7))
    # Partial visibility changes both the residual and the rank calculation.
    frames = [
        replace(f, corner_ids=f.corner_ids[i::2], image_points_px=f.image_points_px[i::2])
        for f, i in zip(second.frames, np.arange(len(Q)) % 2)
    ]
    result = solve_handeye_ba([first, replace(second, frames=frames)], rb)
    assert_allclose(result.X_flange_to_cam, x, atol=1e-9)
    assert_allclose(result.board_poses_by_session["b"], moved, atol=1e-9)
    assert result.board_translation_disp_mm < 1e-8 and result.board_rotation_disp_deg < 1e-8


def test_degenerate_views(rb, poses):
    x, y = poses
    q = READY + np.linspace(-1, 1, 10)[:, None] * STEPS[3]
    s = session(rb, x, y, q=q)
    obs = compute_visual_joint_offset_observability(q, x, y, POINTS, CAM, rb)
    assert obs.rank < 5
    for init in (None, x):
        with pytest.raises(ValueError, match="Degenerate|rank"):
            solve_handeye_ba([s], rb, X_init=init)
    with pytest.raises(ValueError, match="six"):
        solve_handeye_ba([replace(s, frames=s.frames[:5])], rb, X_init=x)


def test_uncertainty_gate_and_fixed_offsets(rb, poses):
    x, y = poses
    views = [session(rb, x, y, noise=0.1)]
    gated = solve_handeye_ba(views, rb, X_init=x, max_std_rad=1e-9)
    fixed = solve_handeye_ba(views, rb, X_init=x, fit_joint_offsets=False)
    assert gated.warnings and not gated.joint_offset.observable_mask.any()
    assert_allclose(gated.joint_offset.deployable_delta_q(), 0)
    assert_allclose(gated.train_reprojection_rms_px, fixed.train_reprojection_rms_px, atol=1e-7)
    with pytest.raises(ValueError, match="Duplicate session"):
        solve_handeye_ba(views * 2, rb, X_init=x)


@pytest.fixture
def numbered_session(rb, poses):
    s = session(rb, *poses)
    return replace(s, frames=[replace(f, frame_id=i + 10) for i, f in enumerate(s.frames)])


def test_split_handeye_holdout(numbered_session):
    s = numbered_session
    for fraction, count in [(0.01, 2), (0.25, 4), (0.34, 5)]:
        loc, score = split_handeye_holdout(s, fraction, seed=42)
        assert (loc, score) == split_handeye_holdout(s, fraction, seed=42)
        assert loc == sorted(loc) and score == sorted(score)
        assert loc and score and abs(len(loc) - len(score)) <= 1
        assert set(loc).isdisjoint(score)
        assert len(set(loc + score)) == count
        assert set(loc + score) <= {f.frame_id for f in s.frames}
    assert split_handeye_holdout(s, 0.25) != split_handeye_holdout(s, 0.25, seed=42)
    for fraction in (-0.1, 0, 0.8, 1, np.nan):
        with pytest.raises(ValueError, match="holdout_fraction"):
            split_handeye_holdout(s, fraction)
    with pytest.raises(ValueError, match="six"):
        split_handeye_holdout(replace(s, frames=s.frames[:7]), 0.1)
    with pytest.raises(ValueError, match="six"):
        split_handeye_holdout(s, 0.7)


def test_handeye_solve_cli_holdout(tmp_path, numbered_session, capsys):
    s = numbered_session
    loc, score = split_handeye_holdout(s, 0.25, seed=7)
    # Only the scoring pixels are perturbed. Localization cannot absorb the shift.
    frames = [
        replace(f, image_points_px=f.image_points_px + [3, 4]) if f.frame_id in score else f
        for f in s.frames
    ]
    save_handeye_session(tmp_path, replace(s, frames=frames))
    args = ["handeye", "solve", "--session", str(tmp_path)]
    assert main([*args, "--holdout-fraction", "0.25", "--holdout-seed", "7"]) == 0
    stdout = capsys.readouterr().out
    for label in ("Hand-eye BA complete", "Held-out RMS", "Joint offsets", "Next steps"):
        assert label in stdout
    out = tmp_path / "solve_out"
    data = json.loads((out / "handeye_result.json").read_text())
    json.dumps(data, allow_nan=False)
    assert data["session_id"] == s.session_id
    assert data["fit_joint_offsets"] is True
    assert data["holdout_split"] == {
        "train_frame_ids": sorted(set(range(10, 25)) - set(loc + score)),
        "localization_frame_ids": loc,
        "scoring_frame_ids": score,
    }
    obs = data["observability"]
    assert obs["rank"] == 5 and len(obs["singular_values_px_per_rad"]) == 7
    assert obs["condition_number"] >= 1
    assert data["train_reprojection_rms_px"] < 1e-8
    assert data["heldout_reprojection_rms_px"] == pytest.approx(5)
    assert_allclose(data["joint_offset"]["delta_q_rad"], D, atol=1e-8)
    assert len(data["per_frame_rms_px"]) == len(frames)
    for fid, rms in data["per_frame_rms_px"].items():
        assert rms == pytest.approx(5 if int(fid) in score else 0, abs=1e-8)
    report = (out / "report.md").read_text()
    assert report == render_handeye_report_md(data)
    for label in ("px/rad", "RPY", "mm", "Held-out", "Scoring | **5**", "J1", "J7", "mrad"):
        assert label in report
    assert "nan" not in report.lower() and "inf" not in report.lower()
    assert not data["warnings"]
    data["warnings"] = ["Correction withheld"]
    assert "Correction withheld" in render_handeye_report_md(data)


def test_handeye_solve_cli_explicit_and_default(tmp_path, numbered_session):
    s = numbered_session
    frames = [replace(f, frame_id=f"frame_{f.frame_id:03d}") for f in s.frames]
    save_handeye_session(tmp_path, replace(s, frames=frames))
    out = tmp_path / "results"
    args = ["handeye", "solve", "--session", str(tmp_path), "--output", str(out)]
    assert main(args) == 0
    data = json.loads((out / "handeye_result.json").read_text())
    assert data["fit_joint_offsets"] is True and data["heldout_reprojection_rms_px"] is None
    assert data["holdout_split"]["train_frame_ids"] == [f.frame_id for f in frames]
    assert (
        main(
            [
                *args,
                "--localization-frames",
                "10, 11",
                "--scoring-frames",
                "12,13",
                "--no-fit-offsets",
            ]
        )
        == 0
    )
    data = json.loads((out / "handeye_result.json").read_text())
    json.dumps(data, allow_nan=False)
    split = data["holdout_split"]
    assert split["localization_frame_ids"] == ["frame_010", "frame_011"]
    assert split["scoring_frame_ids"] == ["frame_012", "frame_013"]
    assert data["fit_joint_offsets"] is False
    assert data["heldout_reprojection_rms_px"] > 0
    assert data["joint_offset"]["std_rad"] == [None] * 7
    assert_allclose(data["joint_offset"]["delta_q_rad"], 0)
    report = (out / "report.md").read_text().lower()
    assert "nan" not in report and "inf" not in report


def test_handeye_solve_cli_rejects_invalid_splits(tmp_path, numbered_session, capsys):
    save_handeye_session(tmp_path, numbered_session)
    args = ["handeye", "solve", "--session", str(tmp_path)]
    for flags in (
        "--localization-frames 10",
        "--scoring-frames 11",
        "--holdout-fraction 0.25 --localization-frames 10 --scoring-frames 11",
        "--holdout-fraction -0.1",
        "--holdout-fraction 0.8",
        "--holdout-fraction nan",
        "--holdout-fraction 0.7",
        "--localization-frames 10 --scoring-frames 10",
        "--localization-frames 10,10 --scoring-frames 11",
        "--localization-frames 10 --scoring-frames 99",
        "--localization-frames 10 --scoring-frames bad",
    ):
        assert main([*args, *flags.split()]) == 2
        assert "Hand-eye solve failed" in capsys.readouterr().err
    assert not (tmp_path / "solve_out").exists()


def test_session_roundtrip_and_rejection(tmp_path, rb, poses):
    s = session(rb, *poses)
    assert not validate_handeye_session(s)
    save_handeye_session(tmp_path, s)
    restored = load_handeye_session(tmp_path)
    assert restored.frozen_dictionary == s.frames[0].dictionary
    for a, b in zip(restored.frames, s.frames, strict=True):
        assert_allclose(a.image_points_px, b.image_points_px)
        assert_allclose(a.corner_ids, b.corner_ids)
        assert_allclose(a.q_raw, b.q_raw)
    f = s.frames[1]
    for bad in [
        dict(image_width=1279),
        dict(image_height=1080),
        dict(session_id="b"),
        dict(corner_ids=f.corner_ids + 1),
        dict(corner_ids=f.corner_ids - 1),
        dict(corner_ids=np.zeros(88, int)),
        dict(corner_ids=f.corner_ids.astype(float)),
        dict(corner_ids=f.corner_ids[:5], image_points_px=f.image_points_px[:5]),
        dict(exposure_t_s=1.5),
        dict(stationary_interval_s=(1, 1)),
        dict(max_vel_rad_s=0.0031),
        dict(frame_id="a0"),
        dict(exposure_t_s=0.0, stationary_interval_s=(-1, 1)),
        dict(dictionary="DICT_6X6_250"),
        dict(q_raw=np.full(7, np.nan)),
        dict(image_points_px=np.full((88, 2), np.inf)),
    ]:
        invalid = replace(s, frames=[s.frames[0], replace(f, **bad)])
        assert validate_handeye_session(invalid)
        with pytest.raises(ValueError):
            solve_handeye_ba([invalid], rb)
        with pytest.raises(ValueError):
            save_handeye_session(tmp_path, invalid)
    for kw in [dict(square_length_m=0), dict(marker_length_m=0.015), dict(squares_y=1)]:
        board = replace(BOARD, **kw)
        assert validate_handeye_session(replace(s, board=board))
        with pytest.raises(ValueError):
            build_board_object_points(board)
    meta = tmp_path / "session.json"
    m = json.loads(meta.read_text())
    m["frames"][0]["dictionary"] = "other"
    meta.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="dictionary"):
        load_handeye_session(tmp_path)
    save_handeye_session(tmp_path, s)
    (tmp_path / "session.npz").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="NPZ"):
        load_handeye_session(tmp_path)


def test_optional_detector(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    with pytest.raises(ImportError, match=r"Install optional \[handeye\] extra"):
        detect_charuco_corners_in_image(np.zeros((10, 10)), BOARD)


def test_auto_dictionary_is_frozen(monkeypatch):
    # Stand in for the optional detector. Different families have different support.
    tried = []

    class Detector:
        def __init__(self, target):
            self.count = target.count

        def detectBoard(self, image):
            tried.append(self.count)
            return np.zeros((self.count, 1, 2)), np.arange(self.count)[:, None], None, None

    aruco = SimpleNamespace(
        DICT_A=8,
        DICT_B=17,
        getPredefinedDictionary=lambda n: SimpleNamespace(bytesList=range(100), count=n),
        CharucoBoard=lambda size, square, marker, dictionary: dictionary,
        CharucoDetector=Detector,
    )
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(aruco=aruco))
    image = np.zeros((10, 10))
    ids, points, frozen = detect_charuco_corners_in_image(image, BOARD)
    assert frozen == "DICT_B" and ids.shape == (17,) and points.shape == (17, 2)
    tried.clear()
    detect_charuco_corners_in_image(image, BOARD, frozen_dictionary=frozen)
    assert tried == [17]
    with pytest.raises(ValueError, match="Conflicting"):
        detect_charuco_corners_in_image(
            image, replace(BOARD, dictionary="DICT_A"), frozen_dictionary=frozen
        )


MASS = 0.78
COM = np.array([0.037, -0.026, 0.081])
THETA = MASS * np.r_[1.0, COM]
BIAS = np.linspace(-0.1, 0.2, 7)


def dwells(rb, noise=0):
    rng = np.random.default_rng(845)
    bare, loaded = [], []
    for i, target in enumerate(READY + np.deg2rad(PROFILE.raw["dwell_poses_deg"])):
        for direction in (-1, 1):
            for obs, kind in ((bare, "bare"), (loaded, "loaded")):
                q = target + rng.normal(scale=0.0003, size=7)
                tau = rb.gravity(q + D) + BIAS + direction * 0.04 + rng.normal(scale=noise, size=7)
                if kind == "loaded":
                    tau += rb.payload_gravity_regressor(q + D) @ THETA
                obs.append(DwellObservation(kind, i, direction, target, q, tau))
    return bare, loaded


def assert_gauges(estimate):
    assert not estimate.observable_mask[[0, 6]].any()
    assert np.isposinf(estimate.std_rad[[0, 6]]).all()
    assert_allclose(estimate.delta_q_rad[[0, 6]], 0)
    assert_allclose(estimate.deployable_delta_q()[[0, 6]], 0)


def test_gravity_mask_and_json(rb):
    bare, loaded = dwells(rb)
    fit = identify_joint_offset_from_gravity(bare, rb, loaded_dwells=loaded)
    assert fit.gravity_residual_rms_nm < 1e-10
    assert_allclose(fit.delta_q_rad, D, atol=1e-10)
    assert_allclose(fit.observable_mask, MASK)
    assert_gauges(fit)
    encoded = json.dumps(fit.to_json_dict(), allow_nan=False)
    assert encoded.count("null") == 3
    restored = JointOffsetEstimate.from_json_dict(json.loads(encoded))
    assert_allclose(restored.std_rad, fit.std_rad)
    assert_allclose(restored.observable_mask, fit.observable_mask)
    assert_allclose(restored.deployable_delta_q(0), 0)
    assert_allclose(restored.deployable_delta_q(1), D, atol=1e-10)
    bad = json.loads(encoded)
    bad["std_rad"][3] = None
    with pytest.raises(ValueError):
        JointOffsetEstimate.from_json_dict(bad)
    repeated = [replace(o, q_mean=READY, tau_J_mean=rb.gravity(READY)) for o in bare]
    assert not identify_joint_offset_from_gravity(repeated, rb).observable_mask.any()
    with pytest.raises(ValueError, match="Rank deficient"):
        identify_joint_offset_fusion(rb, bare_dwells=repeated)
    with pytest.raises(ValueError, match="direction"):
        identify_joint_offset_from_gravity(bare[1:], rb)


def test_eccentric_payload_and_joint_fusion(rb, poses):
    x, y = poses
    bare, loaded = dwells(rb)
    fit = identify_joint_offset_fusion(
        rb,
        bare_dwells=bare[:16],
        loaded_dwells=loaded[:16],
        handeye_sessions=[session(rb, x, y)],
        X_init=x,
    )
    assert_gauges(fit.joint_offset)
    assert_allclose(fit.joint_offset.delta_q_rad, D, atol=1e-9, rtol=0)
    assert_allclose(fit.payload_com_flange_m, COM, atol=1e-9, rtol=0)
    assert_allclose(fit.payload_mass_kg, MASS, atol=1e-9, rtol=0)
    assert_allclose(fit.torque_bias_nm, BIAS, atol=1e-9, rtol=0)
    assert fit.joint_offset.gravity_residual_rms_nm < 1e-9
    assert fit.joint_offset.reprojection_rms_px < 1e-8
    assert fit.singular_values.shape == (5,) and fit.singular_values[-1] > 1.0


def test_fusion_optional_channels(rb, poses):
    bare, loaded = dwells(rb)
    gravity = identify_joint_offset_fusion(
        rb, bare_dwells=bare, loaded_dwells=loaded, fit_payload=False
    )
    assert gravity.payload_theta is None and gravity.X_flange_to_cam is None
    visual = identify_joint_offset_fusion(rb, handeye_sessions=[session(rb, *poses)])
    assert visual.torque_bias_nm is None
    for fit in (gravity, visual):
        assert_gauges(fit.joint_offset)
        assert_allclose(fit.joint_offset.delta_q_rad, D, atol=1e-9, rtol=0)
    with pytest.raises(ValueError, match="noise"):
        identify_joint_offset_fusion(rb, bare_dwells=bare, sigma_tau_nm=0)


@pytest.mark.integration
def test_noisy_comparison_and_scoring_isolation(rb, poses):
    x, y = poses
    bare, loaded = dwells(rb, 0.003)
    train = session(rb, x, y, noise=0.04)
    moved = y @ se3_exp([0.012, -0.02, 0.035, 0.1, 0.04, 0.03])
    held = session(rb, x, moved, "b", noise=0.04, seed=32, q=READY + 1.6 * (Q - READY))
    loc = [f.frame_id for f in held.frames[:4]]
    score = [f.frame_id for f in held.frames[4:]]
    kwargs = dict(X_init=x, localization_frame_ids=loc, scoring_frame_ids=score)
    modes = compare_joint_offset_modes(
        rb,
        bare_dwells=bare,
        loaded_dwells=loaded,
        handeye_sessions=[train, held],
        sigma_tau_nm=0.003,
        sigma_px=0.04,
        **kwargs,
    )
    assert set(modes) == {"none", "gravity", "handeye", "fusion"}
    for row in modes.values():
        assert_gauges(row["joint_offset"])
        assert np.isfinite(row["heldout_gravity_rms_nm"])
        assert np.isfinite(row["heldout_reprojection_rms_px"])
        independent = [row["frame_rms_px"]["b", fid] for fid in score]
        assert_allclose(
            row["heldout_reprojection_rms_px"], np.sqrt(np.mean(np.square(independent)))
        )
    for key in ("heldout_gravity_rms_nm", "heldout_reprojection_rms_px"):
        assert modes["fusion"][key] < modes["none"][key]
    fit = solve_handeye_ba([train, held], rb, **kwargs)
    assert_gauges(fit.joint_offset)
    modified = replace(
        held,
        frames=[
            replace(f, image_points_px=f.image_points_px + 5) if f.frame_id in score else f
            for f in held.frames
        ],
    )
    changed = solve_handeye_ba([train, modified], rb, **kwargs)
    assert_allclose(fit.X_flange_to_cam, changed.X_flange_to_cam, atol=1e-12)
    assert_allclose(
        fit.board_poses_by_session["b"], changed.board_poses_by_session["b"], atol=1e-12
    )
    assert changed.heldout_reprojection_rms_px > 6
    with pytest.raises(ValueError, match="disjoint"):
        solve_handeye_ba([train, held], rb, localization_frame_ids=loc, scoring_frame_ids=loc)
