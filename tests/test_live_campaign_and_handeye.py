"""Offline tests for live dynamics campaign orchestration and D435i hand-eye capture.

No real robot connection is ever attempted.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from franka_twin.cli import main as cli_main
from franka_twin.core.profile import load_profile
from franka_twin.core.run import load_run, validate_run
from franka_twin.handeye import (
    BoardSpec,
    CameraIntrinsics,
    CapturedImage,
    board_spec_from_profile,
    capture_stationary_handeye_frame,
    load_handeye_session,
    run_automated_handeye_capture,
    run_interactive_handeye_capture,
    solve_handeye_ba,
)
from franka_twin.ident.friction import assert_disjoint_splits
from franka_twin.ident.payload import extract_dwell_observations
from franka_twin.robot import (
    CampaignConfig,
    FrankaClient,
    resolve_tool_geometry,
    run_acquisition_campaign,
)
from franka_twin.sim import RigidBodyModel

REPO_ROOT = Path(__file__).resolve().parents[1]
GRIPPER_PROFILE = REPO_ROOT / "configs" / "dm4310_d435i.yaml"
BARE_PROFILE = REPO_ROOT / "configs" / "bare.yaml"


# ---------------------------------------------------------------------------
# Fake 1 kHz franky module + robot harness
# ---------------------------------------------------------------------------


class _FakeTime:
    def __init__(self, ms: int) -> None:
        self._ms = int(ms)

    def to_msec(self) -> int:
        return self._ms

    def to_sec(self) -> float:
        return self._ms / 1000.0


class _FakeAffine:
    def __init__(self, matrix: np.ndarray) -> None:
        self.matrix = np.asarray(matrix, dtype=np.float64)


class _FakeState:
    def __init__(self, rb: RigidBodyModel, q: np.ndarray, *, m_ee: float = 0.0, t_ms: int = 0) -> None:
        self.q = np.asarray(q, dtype=np.float64).copy()
        self.dq = np.zeros(7, dtype=np.float64)
        self.tau_J = rb.gravity(self.q)
        self.tau_J_d = self.tau_J.copy()
        self.dtau_J = np.zeros(7, dtype=np.float64)
        self.tau_ext_hat_filtered = np.zeros(7, dtype=np.float64)
        self.O_T_EE = _FakeAffine(rb.flange_pose(self.q))
        self.m_ee = float(m_ee)
        self.m_load = 0.0
        self.m_total = float(m_ee)
        self.control_command_success_rate = 1.0
        self.robot_mode = 1  # Idle
        self.current_errors = types.SimpleNamespace()
        self.last_motion_errors = types.SimpleNamespace()
        self.time = _FakeTime(t_ms)


class _FakeMotion:
    def __init__(self, *args, **kwargs) -> None:
        self.args = args
        self.kwargs = kwargs
        self.callbacks = []
        self.last_ref = None

    def register_callback(self, cb) -> None:
        self.callbacks.append(cb)

    def set_reference(self, ref) -> None:
        self.last_ref = ref


class _FakeRobot:
    def __init__(
        self,
        rb: RigidBodyModel,
        q0: np.ndarray,
        *,
        m_ee: float = 0.0,
        fail_on_move_index: int | None = None,
    ) -> None:
        self.rb = rb
        self.state = _FakeState(rb, q0, m_ee=m_ee, t_ms=100)
        self.is_in_control = False
        self.has_errors = False
        self.recover_calls = 0
        self.move_calls: list[_FakeMotion] = []
        self._active_motion: _FakeMotion | None = None
        self._t_ms = 100
        self._rel_ms = 0
        self._abs_ms = 0
        self._fail_on_move_index = fail_on_move_index

    def _emit_tick(self, motion: _FakeMotion, *, finished: bool) -> None:
        dt_ms = 0 if self._abs_ms == 0 else 1
        ref = motion.last_ref
        if ref is not None:
            q_next = np.asarray(ref.q, dtype=np.float64)
            self.state.q = q_next.copy()
            self.state.dq = np.zeros(7, dtype=np.float64)
            self.state.tau_J = self.rb.gravity(q_next)
            self.state.tau_J_d = self.state.tau_J.copy()
            self.state.O_T_EE = _FakeAffine(self.rb.flange_pose(q_next))
            tau_cmd = np.asarray(ref.tau_ff, dtype=np.float64) + self.state.tau_J
        else:
            tau_cmd = self.state.tau_J.copy()
        self.state.time = _FakeTime(self._t_ms)
        self.state.robot_mode = 2  # Move
        cmd = types.SimpleNamespace(tau_J=tau_cmd, motion_finished=finished)
        for cb in motion.callbacks:
            cb(self.state, _FakeTime(dt_ms), _FakeTime(self._rel_ms), _FakeTime(self._abs_ms), cmd)
        self._t_ms += 1
        self._rel_ms += 1
        self._abs_ms += 1

    def move(self, motion: _FakeMotion, asynchronous: bool = True) -> None:
        assert asynchronous is True
        self.move_calls.append(motion)
        if self._fail_on_move_index is not None and len(self.move_calls) - 1 == self._fail_on_move_index:
            self.has_errors = True
            self.state.current_errors = types.SimpleNamespace(joint_reflex=True)
            raise RuntimeError("Injected joint_reflex")
        if motion.kwargs.get("_is_stop"):
            # Emit 2 stop ticks ending with motion_finished=True
            assert self._active_motion is not None
            self._emit_tick(motion, finished=False)
            self._emit_tick(motion, finished=True)
            self.is_in_control = False
            self.state.robot_mode = 1
            self._active_motion = None
        else:
            self._active_motion = motion
            self.is_in_control = True
            self._rel_ms = 0
            self._abs_ms = 0
            # Emit initial tick at t_rel=0, abs=0, dt=0
            self._emit_tick(motion, finished=False)

    def step_ticks(self, n: int) -> None:
        if self._active_motion is not None:
            for _ in range(n):
                self._emit_tick(self._active_motion, finished=False)

    def join_motion(self, timeout: float = 3.0) -> bool:
        return not self.is_in_control

    def recover_from_errors(self) -> bool:
        self.recover_calls += 1
        return False


def _install_fake_franky(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Tracking(_FakeMotion):
        pass

    class _Stop(_FakeMotion):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, _is_stop=True, **kwargs)

    class _Ref:
        def __init__(self, q, dq, tau_ff) -> None:
            self.q = np.asarray(q, dtype=np.float64).copy()
            self.dq = np.asarray(dq, dtype=np.float64).copy()
            self.tau_ff = np.asarray(tau_ff, dtype=np.float64).copy()

    fake_mod = types.ModuleType("franky")
    fake_mod.JointImpedanceTrackingMotion = _Tracking  # type: ignore[attr-defined]
    fake_mod.TorqueStopMotion = _Stop  # type: ignore[attr-defined]
    fake_mod.JointReference = _Ref  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "franky", fake_mod)


# ---------------------------------------------------------------------------
# Campaign & CLI safety tests
# ---------------------------------------------------------------------------


def test_resolve_tool_geometry() -> None:
    gripper = load_profile(GRIPPER_PROFILE)
    box, bare = resolve_tool_geometry(gripper)
    assert box == (0.14, 0.12, 0.18) and bare is False

    bare_prof = load_profile(BARE_PROFILE)
    box2, bare2 = resolve_tool_geometry(bare_prof)
    assert box2 is None and bare2 is True


def test_cli_collect_execute_safety_gates(tmp_path: Path) -> None:
    # Missing --session
    assert cli_main(["collect", "--profile", str(GRIPPER_PROFILE), "--execute"]) == 2
    # Live --yes refused
    assert (
        cli_main(
            [
                "collect",
                "--profile",
                str(GRIPPER_PROFILE),
                "--execute",
                "--session",
                str(tmp_path / "s"),
                "--approve-collision-behavior",
                "--yes",
            ]
        )
        == 2
    )
    # Missing --approve-collision-behavior on live hardware
    assert (
        cli_main(
            [
                "collect",
                "--profile",
                str(GRIPPER_PROFILE),
                "--execute",
                "--session",
                str(tmp_path / "s"),
            ]
        )
        == 2
    )
    # Non-loopback host rejected under --sim
    assert (
        cli_main(
            [
                "collect",
                "--profile",
                str(GRIPPER_PROFILE),
                "--sim",
                "--host",
                "172.16.1.2",
                "--execute",
                "--session",
                str(tmp_path / "s"),
            ]
        )
        == 2
    )


@pytest.mark.integration
def test_campaign_all_stages_and_dwell_extraction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_franky(monkeypatch)
    gripper = load_profile(GRIPPER_PROFILE)
    bare_prof = load_profile(BARE_PROFILE)
    rb = RigidBodyModel("panda")
    fake_robot = _FakeRobot(rb, gripper.ready_rad)

    # Make every sleep emit 5 fake 1 kHz ticks and advance fake monotonic time by 0.005 s.
    fake_clock = [100.0]
    real_sleep = __import__("time").sleep

    def _fake_monotonic() -> float:
        return fake_clock[0]

    def _fake_sleep(secs: float) -> None:
        _ = real_sleep
        step_s = max(0.001, float(secs))
        ticks = max(1, int(round(step_s * 1000.0)))
        fake_robot.step_ticks(ticks)
        fake_clock[0] += ticks * 0.001

    monkeypatch.setattr("franka_twin.robot.campaign.time.monotonic", _fake_monotonic)
    monkeypatch.setattr("franka_twin.robot.campaign.time.sleep", _fake_sleep)
    monkeypatch.setattr("franka_twin.robot.client.time.monotonic", _fake_monotonic)
    monkeypatch.setattr("franka_twin.robot.client.time.sleep", _fake_sleep)

    client = FrankaClient(model="panda", robot=fake_robot)
    session_dir = tmp_path / "loaded_session"
    cfg = CampaignConfig(
        profile=gripper,
        session_dir=session_dir,
        stages=("ready", "step", "dwells", "fourier", "wrist", "chirp"),
        load_state="loaded",
        step_joints=(3,),
        step_polarities=(1,),
        fourier_amplitude_rad=0.12,
        fourier_base_duration_s=5.0,
        wrist_duration_s=12.0,
        chirp_duration_s=1.0,
        dwell_transition_s=3.5,
        dwell_approach_s=0.5,
        dwell_settle_s=0.1,
        dwell_hold_s=0.2,
        ready_duration_s=0.8,
        stream_period_s=0.02,
        step_period_s=0.02,
    )
    res = run_acquisition_campaign(client, cfg, confirm_fn=lambda _s: True)
    assert res.executed_stages == ["ready", "step", "dwells", "fourier", "wrist", "chirp"]
    assert res.manifest_path is not None and res.manifest_path.is_file()
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert manifest["command_lpf_cutoff_hz"] == 100.0

    # Canonical step_j4 exists and validates strictly.
    step_run = load_run(session_dir / "step_j4", strict=True)
    assert validate_run(step_run, check_schema_version=False, check_continuity=True).ok

    # All 11 bidirectional dwell poses extract cleanly.
    loaded_dwells = load_run(session_dir / "loaded_dwells", strict=True)
    obs = extract_dwell_observations(loaded_dwells)
    assert len(obs) == 22

    # All 4 Fourier splits are strictly disjoint.
    f_train = [
        load_run(session_dir / "03_fourier_train_slow", strict=True),
        load_run(session_dir / "04_fourier_train_fast", strict=True),
    ]
    f_val = [load_run(session_dir / "05_fourier_val_select", strict=True)]
    f_test = [load_run(session_dir / "06_fourier_test_final", strict=True)]
    assert_disjoint_splits(f_train, f_val, f_test)

    # Also verify bare profile accepts --dwell-profile and writes bare_dwells.
    bare_dir = tmp_path / "bare_session"
    bare_cfg = CampaignConfig(
        profile=bare_prof,
        dwell_profile=gripper,
        session_dir=bare_dir,
        stages=("dwells",),
        dwell_transition_s=3.5,
        dwell_approach_s=0.5,
        dwell_settle_s=0.1,
        dwell_hold_s=0.2,
        stream_period_s=0.02,
    )
    bare_res = run_acquisition_campaign(client, bare_cfg, confirm_fn=lambda _s: True)
    assert "bare_dwells" in bare_res.saved_runs
    assert len(extract_dwell_observations(load_run(bare_dir / "bare_dwells", strict=True))) == 22


def test_campaign_safety_refusals_and_no_auto_recovery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_franky(monkeypatch)
    gripper = load_profile(GRIPPER_PROFILE)
    rb = RigidBodyModel("panda")

    # 1. Non-zero m_ee is refused before any move.
    robot_nonzero = _FakeRobot(rb, gripper.ready_rad, m_ee=0.5)
    client_nz = FrankaClient(model="panda", robot=robot_nonzero)
    with pytest.raises(RuntimeError, match="m_ee|bare|zero"):
        run_acquisition_campaign(
            client_nz,
            CampaignConfig(profile=gripper, session_dir=tmp_path / "nz", stages=("ready",)),
            confirm_fn=lambda _s: True,
        )
    assert robot_nonzero.move_calls == []

    # 2. Operator declining confirmation triggers zero moves.
    robot_decl = _FakeRobot(rb, gripper.ready_rad)
    client_decl = FrankaClient(model="panda", robot=robot_decl)
    res_decl = run_acquisition_campaign(
        client_decl,
        CampaignConfig(profile=gripper, session_dir=tmp_path / "decl", stages=("ready",)),
        confirm_fn=lambda _s: False,
    )
    assert robot_decl.move_calls == []
    assert res_decl.skipped_stages == ["ready"]

    # 3. Fault during move aborts immediately without calling recover_from_errors().
    robot_fail = _FakeRobot(rb, gripper.ready_rad, fail_on_move_index=0)
    client_fail = FrankaClient(model="panda", robot=robot_fail)
    with pytest.raises(RuntimeError, match="Injected joint_reflex"):
        run_acquisition_campaign(
            client_fail,
            CampaignConfig(
                profile=gripper,
                session_dir=tmp_path / "fail",
                stages=("ready", "chirp"),
            ),
            confirm_fn=lambda _s: True,
        )
    assert robot_fail.recover_calls == 0
    assert len(robot_fail.move_calls) == 1


# ---------------------------------------------------------------------------
# Hand-eye live capture tests (real OpenCV ChArUco detection on warped boards)
# ---------------------------------------------------------------------------


def _render_warped_charuco_views(
    board: BoardSpec,
    intr: CameraIntrinsics,
    n_views: int = 8,
    dict_name: str = "DICT_5X5_100",
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Render synthetic BGR ChArUco images seen from distinct Panda flange poses."""
    import cv2

    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(getattr(aruco, dict_name))
    cv_board = aruco.CharucoBoard(
        (board.squares_x, board.squares_y),
        board.square_length_m,
        board.marker_length_m,
        dictionary,
    )
    # Render with proper aspect ratio & white border for reliable border detection.
    px_per_m = 4000.0
    board_w_m = board.squares_x * board.square_length_m
    board_h_m = board.squares_y * board.square_length_m
    img_w = int(round(board_w_m * px_per_m))
    img_h = int(round(board_h_m * px_per_m))
    board_tex = cv_board.generateImage((img_w, img_h), marginSize=0, borderBits=1)
    board_bgr = cv2.cvtColor(board_tex, cv2.COLOR_GRAY2BGR)

    # Known camera-to-flange and board-in-world geometry for clean BA convergence.
    rb = RigidBodyModel("panda")
    X_fc = np.eye(4, dtype=np.float64)
    X_fc[:3, 3] = np.array([0.02, -0.05, 0.04])

    base_q = np.array([0.0, -0.6, 0.0, -2.2, 0.0, 1.6, 0.8], dtype=np.float64)
    T_f0 = rb.flange_pose(base_q)
    T_cb0 = np.eye(4, dtype=np.float64)
    T_cb0[:3, 3] = np.array([0.0, 0.0, 0.40])
    Y_board = T_f0 @ X_fc @ T_cb0

    # Board texture corners in centred board coordinates (x right, y down, z=0).
    src_tex = np.array(
        [[0.0, 0.0], [img_w - 1, 0.0], [img_w - 1, img_h - 1], [0.0, img_h - 1]],
        dtype=np.float32,
    )
    obj_corners = np.array(
        [
            [-board_w_m / 2, -board_h_m / 2, 0.0],
            [board_w_m / 2, -board_h_m / 2, 0.0],
            [board_w_m / 2, board_h_m / 2, 0.0],
            [-board_w_m / 2, board_h_m / 2, 0.0],
        ],
        dtype=np.float64,
    )

    rng = np.random.default_rng(7)
    offsets = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.10, -0.08, 0.05, 0.06, -0.10, 0.08, -0.12],
            [-0.10, 0.07, -0.06, -0.05, 0.12, -0.08, 0.14],
            [0.06, 0.08, -0.08, 0.08, -0.07, 0.10, 0.09],
            [-0.08, -0.06, 0.08, -0.07, 0.09, -0.09, -0.08],
            [0.05, -0.04, 0.10, 0.04, 0.11, 0.05, 0.16],
            [-0.05, 0.05, -0.10, -0.04, -0.12, -0.06, -0.15],
            [0.08, -0.05, -0.05, 0.05, 0.08, -0.07, 0.10],
        ],
        dtype=np.float64,
    )
    views: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_views):
        q = base_q + offsets[k % len(offsets)] + (0.0 if k < len(offsets) else rng.uniform(-0.03, 0.03, 7))
        T_cam_board = np.linalg.inv(rb.flange_pose(q) @ X_fc) @ Y_board
        pts_cam = (T_cam_board[:3, :3] @ obj_corners.T).T + T_cam_board[:3, 3]
        proj = (intr.K @ pts_cam.T).T
        dst_px = (proj[:, :2] / proj[:, 2:3]).astype(np.float32)
        H = cv2.getPerspectiveTransform(src_tex, dst_px)
        warped = cv2.warpPerspective(
            board_bgr,
            H,
            (intr.width, intr.height),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(245, 245, 245),
        )
        views.append((q, warped))
    return views


class _MockCamera:
    def __init__(self, intr: CameraIntrinsics, images: list[np.ndarray], clock_fn) -> None:
        self._intr = intr
        self._images = images
        self._idx = 0
        self._clock_fn = clock_fn

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def get_intrinsics(self) -> CameraIntrinsics:
        return self._intr

    def capture_frame(self) -> CapturedImage:
        img = self._images[self._idx % len(self._images)]
        self._idx += 1
        return CapturedImage(bgr=img, timestamp_s=self._clock_fn())

    def __enter__(self) -> _MockCamera:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        pass


@pytest.mark.integration
def test_handeye_live_capture(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    _install_fake_franky(monkeypatch)
    gripper = load_profile(GRIPPER_PROFILE)
    board = board_spec_from_profile(gripper)
    assert board.dictionary == "auto"

    intr = CameraIntrinsics(
        width=1280,
        height=720,
        K=np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64),
        dist_coeffs=np.zeros(5, dtype=np.float64),
    )
    views = _render_warped_charuco_views(board, intr, n_views=8, dict_name="DICT_5X5_100")
    rb = RigidBodyModel("panda")
    fake_robot = _FakeRobot(rb, views[0][0])

    clock = [10.0]

    def _mono() -> float:
        return clock[0]

    def _sleep(secs: float) -> None:
        clock[0] += max(0.005, float(secs))

    monkeypatch.setattr("franka_twin.handeye.live_capture.time.monotonic", _mono)
    monkeypatch.setattr("franka_twin.handeye.live_capture.time.sleep", _sleep)
    client = FrankaClient(model="panda", robot=fake_robot)

    # 1. Stationary capture auto-detects and freezes dictionary.
    cam = _MockCamera(intr, [views[0][1]], _mono)
    frame0, detected = capture_stationary_handeye_frame(
        client,
        cam,
        board,
        session_id="test_he",
        frame_id="frame_000",
        settle_s=0.1,
        sample_period_s=0.02,
        min_corners=12,
    )
    assert detected == "DICT_5X5_100"
    assert len(frame0.corner_ids) >= 12
    assert frame0.stationary_interval_s[0] <= frame0.exposure_t_s <= frame0.stationary_interval_s[1]

    # 2. Moving arm is rejected.
    fake_robot.state.dq[:] = 0.01
    with pytest.raises(RuntimeError, match="not stationary"):
        capture_stationary_handeye_frame(
            client,
            cam,
            board,
            session_id="test_he",
            frame_id="frame_bad",
            frozen_dictionary=detected,
            settle_s=0.1,
            sample_period_s=0.02,
        )
    fake_robot.state.dq[:] = 0.0

    # 3. Interactive capture: capture, drop, status, capture 8 frames, quit -> save -> load -> solve.
    idx = [0]
    cam_seq = _MockCamera(intr, [v[1] for v in views], _mono)
    actions = iter(["", "d", "", "", "", "", "", "", "", "", "s", "q"])

    def _prompt(_text: str) -> str:
        cmd = next(actions)
        if cmd == "":
            fake_robot.state.q = views[idx[0] % len(views)][0].copy()
            idx[0] += 1
        return cmd

    he_dir = tmp_path / "handeye_session"
    sess = run_interactive_handeye_capture(
        client,
        cam_seq,
        board,
        he_dir,
        settle_s=0.06,
        min_corners=12,
        save_images=False,
        prompt_fn=_prompt,
    )
    assert sess.frozen_dictionary == "DICT_5X5_100"
    assert len(sess.frames) == 8
    reloaded = load_handeye_session(he_dir)
    ba = solve_handeye_ba([reloaded], rb)
    assert ba.train_reprojection_rms_px < 1.5

    # 4. Automated capture with pose list (simulated fast clock) works.
    monkeypatch.setattr("franka_twin.robot.client.time.monotonic", _mono)
    monkeypatch.setattr("franka_twin.robot.client.time.sleep", _sleep)
    monkeypatch.setattr("franka_twin.robot.campaign.time.monotonic", _mono)
    monkeypatch.setattr("franka_twin.robot.campaign.time.sleep", _sleep)
    orig_sleep = _sleep

    def _sleep_tick(secs: float) -> None:
        fake_robot.step_ticks(2)
        orig_sleep(secs)

    monkeypatch.setattr("franka_twin.robot.client.time.sleep", _sleep_tick)
    auto_dir = tmp_path / "auto_he"
    auto_cam = _MockCamera(intr, [views[0][1], views[1][1]], _mono)
    auto_summaries: list[str] = []

    def _confirm_once(summary: str) -> bool:
        auto_summaries.append(summary)
        return True

    # Single-source Desk load (m_ee > 0, m_load = 0) works under default desk_load_mode="runtime".
    fake_robot.state.m_ee = 0.77
    fake_robot.state.m_load = 0.0
    fake_robot.state.m_total = 0.77
    auto_sess = run_automated_handeye_capture(
        client,
        auto_cam,
        board,
        np.asarray([views[0][0], views[1][0]], dtype=np.float64),
        auto_dir,
        profile=gripper,
        move_duration_s=1.5,
        settle_s=0.06,
        save_images=False,
        confirm_fn=_confirm_once,
    )
    assert len(auto_sess.frames) == 2
    assert len(auto_summaries) == 1
    assert "m_ee=0.7700" in auto_summaries[0]
    assert "m_load=0.0000" in auto_summaries[0]
    assert "m_total=0.7700" in auto_summaries[0]
    assert "Return to ready: yes" in auto_summaries[0]
    # Returned smoothly to ready pose after capturing all frames.
    np.testing.assert_allclose(fake_robot.state.q, gripper.ready_rad, atol=1e-2)

    # Single-source FCI load (m_load > 0, m_ee = 0) and confirm_per_pose=True (2 poses + 1 return).
    fake_robot.state.m_ee = 0.0
    fake_robot.state.m_load = 0.77
    fake_robot.state.m_total = 0.77
    per_pose_summaries: list[str] = []
    auto_cam_pp = _MockCamera(intr, [views[0][1], views[1][1]], _mono)
    auto_sess_pp = run_automated_handeye_capture(
        client,
        auto_cam_pp,
        board,
        np.asarray([views[0][0], views[1][0]], dtype=np.float64),
        tmp_path / "auto_he_per_pose",
        profile=gripper,
        move_duration_s=1.5,
        settle_s=0.06,
        save_images=False,
        confirm_per_pose=True,
        confirm_fn=lambda s: (per_pose_summaries.append(s), True)[1],
    )
    assert len(auto_sess_pp.frames) == 2
    assert len(per_pose_summaries) == 3
    assert "return to ready" in per_pose_summaries[-1].lower()
    assert all("m_load=0.7700" in s for s in per_pose_summaries)

    # Incremental save persists frame 0 even if pose 1 capture fails.
    inc_dir = tmp_path / "auto_he_incremental"
    blank = np.zeros_like(views[0][1])
    inc_cam = _MockCamera(intr, [views[0][1], blank], _mono)
    inc_sess = run_automated_handeye_capture(
        client,
        inc_cam,
        board,
        np.asarray([views[0][0], views[1][0]], dtype=np.float64),
        inc_dir,
        profile=gripper,
        move_duration_s=1.5,
        settle_s=0.06,
        save_images=False,
        confirm_fn=lambda _s: True,
    )
    assert len(inc_sess.frames) == 1
    assert len(load_handeye_session(inc_dir).frames) == 1

    # Declining upfront confirmation moves nothing and writes no session.
    declined_dir = tmp_path / "auto_he_declined"
    with pytest.raises(RuntimeError, match="declined"):
        run_automated_handeye_capture(
            client,
            _MockCamera(intr, [views[0][1]], _mono),
            board,
            np.asarray([views[0][0]], dtype=np.float64),
            declined_dir,
            profile=gripper,
            move_duration_s=1.5,
            settle_s=0.06,
            save_images=False,
            confirm_fn=lambda _s: False,
        )
    assert not (declined_dir / "session.json").exists()

    # Double load (m_ee > 0 and m_load > 0) and mismatched m_total are strictly blocked.
    fake_robot.state.m_ee = 0.5
    fake_robot.state.m_load = 0.5
    fake_robot.state.m_total = 1.0
    with pytest.raises(RuntimeError, match="Double load"):
        run_automated_handeye_capture(
            client,
            _MockCamera(intr, [views[0][1]], _mono),
            board,
            np.asarray([views[0][0]], dtype=np.float64),
            tmp_path / "auto_he_double",
            profile=gripper,
            move_duration_s=1.5,
            settle_s=0.06,
            save_images=False,
            confirm_fn=lambda _s: True,
        )
    fake_robot.state.m_ee = 0.5
    fake_robot.state.m_load = 0.0
    fake_robot.state.m_total = 0.9
    with pytest.raises(RuntimeError, match="Load mismatch"):
        run_automated_handeye_capture(
            client,
            _MockCamera(intr, [views[0][1]], _mono),
            board,
            np.asarray([views[0][0]], dtype=np.float64),
            tmp_path / "auto_he_bad_total",
            profile=gripper,
            move_duration_s=1.5,
            settle_s=0.06,
            save_images=False,
            confirm_fn=lambda _s: True,
        )
    fake_robot.state.m_ee = fake_robot.state.m_load = fake_robot.state.m_total = 0.0


def test_handeye_cli_safety_gates(tmp_path: Path) -> None:
    from franka_twin.cli import build_parser

    parser = build_parser()
    ns_default = parser.parse_args(
        ["handeye", "auto", "--session", str(tmp_path / "s"), "--poses", "configs/handeye_auto_poses.yaml"]
    )
    assert ns_default.desk_load_mode == "runtime"
    assert ns_default.confirm_per_pose is False
    assert ns_default.no_return_to_ready is False
    ns_custom = parser.parse_args(
        [
            "handeye",
            "auto",
            "--session",
            str(tmp_path / "s"),
            "--poses",
            "configs/handeye_auto_poses.yaml",
            "--desk-load-mode",
            "bare-only",
            "--confirm-per-pose",
            "--no-return-to-ready",
        ]
    )
    assert ns_custom.desk_load_mode == "bare-only"
    assert ns_custom.confirm_per_pose is True
    assert ns_custom.no_return_to_ready is True


def test_handeye_missing_usb_camera_exits_cleanly_before_robot_connect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import types

    fake_rs = types.SimpleNamespace(context=lambda: types.SimpleNamespace(query_devices=lambda: []))
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake_rs)

    def _forbid_robot(*args, **kwargs):
        raise AssertionError("FrankaClient must not be constructed when USB camera is absent")

    monkeypatch.setattr("franka_twin.robot.FrankaClient", _forbid_robot)
    rc = cli_main(
        [
            "handeye",
            "auto",
            "--session",
            str(tmp_path / "no_cam"),
            "--poses",
            "configs/handeye_auto_poses.yaml",
            "--approve-collision-behavior",
        ]
    )
    assert rc == 2
    assert "No Intel RealSense USB camera detected" in caplog.text

    assert cli_main(["handeye", "capture", "--session", str(tmp_path / "he_cli")]) == 2
    assert (
        cli_main(
            [
                "handeye",
                "capture",
                "--session",
                str(tmp_path / "he_cli"),
                "--sim",
                "--host",
                "172.16.1.2",
            ]
        )
        == 2
    )
    assert (
        cli_main(
            [
                "handeye",
                "auto",
                "--session",
                str(tmp_path / "he_cli"),
                "--approve-collision-behavior",
            ]
        )
        == 2
    )
