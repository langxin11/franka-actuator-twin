"""Offline checks for the preview command, including a deliberately slow viewer."""

import io
import socket
import sys
from contextlib import nullcontext
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest
from rich.console import Console

from franka_twin import cli
from franka_twin.core import load_profile
from franka_twin.robot import get_joint_limits
from franka_twin.sim import (
    ActuatorPlant,
    PlantConfig,
    PreviewSegment,
    RigidBodyModel,
    add_visual_board_to_spec,
    audit_preview_segments,
    build_collect_preview_segments,
    build_handeye_preview_segments,
    build_preview_spec,
    discover_host_ipv4s,
    find_free_port,
    live_plant_preview,
    preview,
    print_clearance_table,
    print_viewer_banner,
)

PROFILE = "configs/dm4310_d435i.yaml"
POSES = "configs/handeye_auto_poses.yaml"


@pytest.fixture(scope="module")
def profile():
    return load_profile(PROFILE)


def test_find_free_port():
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        with pytest.raises(OSError):
            find_free_port("127.0.0.1", port, strict_port=True)
        with pytest.raises(OSError):
            find_free_port("127.0.0.1", port, max_attempts=1)
        assert find_free_port("127.0.0.1", port) == find_free_port("127.0.0.1", port + 1)
    assert find_free_port("127.0.0.1", port) == port
    assert find_free_port("127.0.0.1", 0) == find_free_port("127.0.0.1", 8765)


def test_discover_and_banner(monkeypatch):
    def interfaces(cmd, **kwargs):
        assert cmd == ["ip", "-br", "-4", "addr", "show"]
        return SimpleNamespace(
            stdout=(
                "lo UNKNOWN 127.0.0.1/8\n"
                "docker0 UP 172.17.0.1/16\n"
                "br-1234abcd UP 172.18.0.1/16\n"
                "veth9a8b@if5 UP 10.0.0.5/24\n"
                "tun0 UNKNOWN 10.8.0.2/24\n"
                "tailscale0 UNKNOWN 100.64.0.1/32\n"
                "enp4s0 DOWN 192.0.2.50/24\n"
                "eth0 UP 192.0.2.90/24 192.0.2.91/24\n"
                "wlan0 UP 192.0.2.90/24 invalid\n"
            )
        )

    monkeypatch.setattr(preview.subprocess, "run", interfaces)
    assert discover_host_ipv4s() == [("eth0", "192.0.2.90"), ("eth0", "192.0.2.91")]
    console = Console(record=True, file=io.StringIO(), width=120)
    print_viewer_banner(8770, title="Test viewer", console=console)
    banner = console.export_text().strip()
    assert len(banner.splitlines()) == 1
    assert banner.startswith("LAN:")
    assert "http://192.0.2.90:8770/ (eth0)" in banner
    assert "http://192.0.2.91:8770/ (eth0)" in banner
    assert "Local:" not in banner
    assert "docker0" not in banner and "tun0" not in banner

    local_console = Console(record=True, file=io.StringIO(), width=120)
    print_viewer_banner(8770, title="Local", host="127.0.0.1", console=local_console)
    assert local_console.export_text() == ""

    empty_console = Console(record=True, file=io.StringIO(), width=120)
    monkeypatch.setattr(preview, "discover_host_ipv4s", lambda: [])
    print_viewer_banner(8770, title="No LAN", console=empty_console)
    assert empty_console.export_text() == ""


def test_discover_without_ip(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(preview.subprocess, "run", missing)
    route = SimpleNamespace(connect=lambda addr: None, getsockname=lambda: ("192.0.2.3", 0))
    monkeypatch.setattr(socket, "socket", lambda *args: nullcontext(route))
    assert discover_host_ipv4s() == [("default", "192.0.2.3")]
    monkeypatch.setattr(socket, "socket", missing)
    assert discover_host_ipv4s() == []


def test_visual_board_and_tool(profile):
    pose = np.eye(4)
    pose[:3, 3] = [0.5, 0.1, 0.01]
    pose[:2, :2] = [[0, -1], [1, 0]]
    kwargs = dict(squares_x=12, squares_y=9, square_length_m=0.015, T_base_board=pose)
    base = mj.MjSpec()
    scene = add_visual_board_to_spec(base, **kwargs)
    assert not base.geoms
    assert scene.geom("handeye_board").mass == 0
    model = scene.compile()
    assert isinstance(model, mj.MjModel) and model.ngeom == 1
    board = model.geom("handeye_board")
    assert board.contype[0] == board.conaffinity[0] == 0
    assert board.matid[0] >= 0 and model.ntex == 1
    np.testing.assert_allclose(board.size, [0.09, 0.0675, 0.0015])
    np.testing.assert_allclose(board.pos, pose[:3, 3])
    rot = np.empty(9)
    mj.mju_quat2Mat(rot, board.quat)
    np.testing.assert_allclose(rot.reshape(3, 3), pose[:3, :3], atol=1e-14)
    for name in ("panda", "fr3"):
        spec = build_preview_spec(replace(profile, robot_model=name), board_spec=kwargs)
        model = spec.compile()
        assert model.nq == 7
        np.testing.assert_allclose(model.geom("tool_box").size, [0.07, 0.06, 0.09])
        table = model.geom("preview_table")
        assert table.type[0] == int(mj.mjtGeom.mjGEOM_PLANE)
        assert table.contype[0] == table.conaffinity[0] == 0
        np.testing.assert_allclose(table.pos, [0.0, 0.0, 0.0])
        assert table.matid[0] >= 0
        mat = model.material("preview_ground_mat")
        np.testing.assert_allclose(mat.texrepeat, [5.0, 5.0])
        assert bool(mat.texuniform[0]) is True
        assert mat.reflectance[0] == pytest.approx(0.2)
        np.testing.assert_allclose(model.vis.headlight.diffuse, [0.6, 0.6, 0.6])
        np.testing.assert_allclose(model.vis.headlight.ambient, [0.3, 0.3, 0.3])
        np.testing.assert_allclose(model.vis.headlight.specular, [0.0, 0.0, 0.0])
        np.testing.assert_allclose(model.vis.rgba.haze, [0.15, 0.25, 0.35, 1.0])
        top = model.light("preview_top_light")
        assert top.type[0] == int(mj.mjtLightType.mjLIGHT_POINT)
        np.testing.assert_allclose(top.pos, [0.0, 0.0, 2.0])
        direct = model.light("preview_dir_light")
        assert direct.type[0] == int(mj.mjtLightType.mjLIGHT_DIRECTIONAL)
        np.testing.assert_allclose(direct.pos, [0.0, 0.0, 1.5])
        np.testing.assert_allclose(direct.dir, [0.0, 0.0, -1.0])
        assert mj.mj_name2id(model, mj.mjtObj.mjOBJ_TEXTURE, "preview_skybox") >= 0
        assert mj.mj_name2id(model, mj.mjtObj.mjOBJ_TEXTURE, "preview_ground_tex") >= 0
        # Visual stage must not alter dynamics or introduce contacts on RigidBodyModel.
        rb_model = RigidBodyModel(name, tool_collision_box_m=(0.14, 0.12, 0.18)).model
        assert mj.mj_name2id(rb_model, mj.mjtObj.mjOBJ_GEOM, "preview_table") == -1
        data = mj.MjData(model)
        data.qpos[:] = profile.ready_rad
        mj.mj_forward(model, data)
        assert all(
            c.geom1 != table.id and c.geom2 != table.id for c in data.contact
        )
    assert build_preview_spec(load_profile("configs/bare.yaml")).geom("tool_box") is None


def test_collect_stage_order_and_holds(profile):
    segments = build_collect_preview_segments(profile, stages=("ready", "step", "chirp", "fourier"))
    assert [s.name for s in segments[:3]] == ["ready", "step_j1_pos", "step_j1_neg"]
    assert segments[14].name == "step_j7_neg"
    assert segments[15].name == "chirp_j4"
    for s in segments[:16]:
        assert np.all(s.q == profile.ready_rad)
        assert not np.any(s.dq) and not np.any(s.ddq)
    assert [s.t[-1] for s in segments[16:]] == [16, 8, 12, 8]
    for s in segments[16:]:
        assert np.all(s.q[[0, -1]] == profile.ready_rad)
        assert np.max(np.abs(s.q - profile.ready_rad)) <= 0.25
        assert s.q.shape == s.dq.shape == s.ddq.shape == (len(s.t), 7)


def test_dwell_fallback_and_bidirectional_approach(profile):
    bare = load_profile("configs/bare.yaml")
    assert [s.stage for s in build_collect_preview_segments(bare, stages=("dwells", "ready"))] == [
        "ready"
    ]
    with pytest.raises(ValueError, match="dwell_poses_deg"):
        build_collect_preview_segments(bare, stages=("dwells",))
    source = replace(profile, raw={"dwell_poses_deg": [[5] * 7]})
    (seg,) = build_collect_preview_segments(bare, stages=("dwells",), dwell_profile=source)
    target = bare.ready_rad + np.deg2rad(5)
    np.testing.assert_allclose(seg.q[3500], target - 0.03)
    np.testing.assert_allclose(seg.q[10500], target + 0.03)
    np.testing.assert_allclose(seg.q[6000], target)
    np.testing.assert_allclose(seg.q[-1], bare.ready_rad)
    assert seg.t[-1] == 17.5


def test_handeye_quintic_and_audit(profile):
    poses = np.array([profile.ready_rad + 0.02, profile.ready_rad - 0.01])
    (seg,) = build_handeye_preview_segments(profile, poses, transition_s=1, hold_s=0.1)
    np.testing.assert_allclose(np.diff(seg.t), 0.001)
    assert seg.t[-1] == pytest.approx(3.2)
    np.testing.assert_allclose(
        seg.q[[0, 1000, 1100, 2100, 2200, -1]],
        [profile.ready_rad, poses[0], poses[0], poses[1], poses[1], profile.ready_rad],
    )
    assert np.all(seg.dq[1000:1101] == 0)
    assert np.all(seg.ddq[2100:2201] == 0)
    rb = RigidBodyModel()
    (report,) = audit_preview_segments(rb, [seg])
    assert report.passed and report.issues == () and report.collision_frames == 0
    assert report.duration_s == pytest.approx(3.2)
    lo, hi = get_joint_limits()
    assert report.min_limit_margin_deg == pytest.approx(
        np.rad2deg(min((seg.q - lo).min(), (hi - seg.q).min()))
    )
    assert report.max_speed_rad_s == pytest.approx(0.03 * 1.875)
    assert report.max_accel_rad_s2 == pytest.approx(np.abs(seg.ddq).max())
    (failed,) = audit_preview_segments(rb, [seg], velocity_scale=0.01)
    assert not failed.passed and "velocity" in failed.issues[0]
    console = Console(record=True, file=io.StringIO(), width=100)
    assert print_clearance_table([report], label="Tour", console=console)
    assert not print_clearance_table([failed], label="Too fast", console=console)
    output = console.export_text()
    assert "Pass" in output and "Fail" in output and failed.issues[0] in output


@pytest.mark.parametrize("bad", [[], [1] * 7, [[np.nan] * 7], [[1] * 6]])
def test_invalid_poses(profile, bad):
    with pytest.raises(ValueError, match="poses_rad"):
        build_handeye_preview_segments(profile, np.asarray(bad))


def test_count_colliding_frames_even_after_first_failure(profile, monkeypatch):
    rb = RigidBodyModel()

    def contacts(q):
        pairs = [("arm", "tool", -0.1), ("arm", "tool", -0.2)] if q[0] else []
        return bool(pairs), pairs

    monkeypatch.setattr(rb, "check_self_collision", contacts)
    q = np.tile(profile.ready_rad, (6, 1))
    q[[1, 3, 5], 0] = 0.1
    segment = PreviewSegment("hits", "test", np.arange(6), q, np.zeros_like(q), np.zeros_like(q))
    (report,) = audit_preview_segments(rb, [segment])
    assert not report.passed and report.collision_frames == 3
    assert "sample 1" in report.issues[0]
    segment.ddq[0, 0] = 100
    (report,) = audit_preview_segments(rb, [segment])
    assert "acceleration" in report.issues[0] and report.collision_frames == 3


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["--stages", "fourier", "wrist"], "inertia_wrist_train"),
        (["--poses", POSES, "--board-pos", "0.5,0.0,0.01"], "Hand-eye tour"),
    ],
)
def test_cli_check_only(args, expected, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "mujoco.studio", None)
    assert cli.main(["preview", "--profile", PROFILE, *args, "--check-only"]) == 0
    out = capsys.readouterr().out
    assert "Clearance" in out and "Pass" in out and expected in out


def test_preview_parser_and_rejection():
    parser = cli.build_parser()
    ns = parser.parse_args(["panda-server", "--preview", "--preview-port", "8770"])
    assert ns.preview and ns.preview_port == 8770
    assert not parser.parse_args(["panda-server"]).preview
    assert parser.parse_args(["preview"]).port == 8765
    assert cli.main(["preview", "--stages", "ready", "--board-pos", "1,2", "--check-only"]) == 2
    assert (
        cli.main(["preview", "--stages", "fourier", "--velocity-scale", "0.001", "--check-only"])
        == 1
    )


def test_live_observer_is_one_way_and_rate_limited(monkeypatch):
    plant = ActuatorPlant(PlantConfig(friction_model="M0"))
    sent = []
    started, release, received = Event(), Event(), Event()

    def send(snapshot):
        sent.append(snapshot)
        if len(sent) == 1:
            started.set()
            release.wait(3)
        else:
            received.set()

    studio = SimpleNamespace(messages=SimpleNamespace(StateSnapshot=SimpleNamespace))
    monkeypatch.setitem(sys.modules, "mujoco.studio", studio)
    handle = SimpleNamespace(send_to_viewer=send)
    monkeypatch.setattr(preview, "_web_viewer", lambda *args: nullcontext(handle))
    clock = SimpleNamespace(monotonic=lambda: now)
    monkeypatch.setattr(preview, "time", clock)
    now = 0.0
    sig = int(mj.mjtState.mjSTATE_INTEGRATION)

    def state():
        buf = np.empty(mj.mj_stateSize(plant.model, sig))
        mj.mj_getState(plant.model, plant.data, buf, sig)
        return buf

    initial = state()
    with live_plant_preview(plant) as observe:
        assert started.wait(2)
        np.testing.assert_array_equal(state(), initial)
        for now in (0.01, 0.04, 0.08, 0.09):
            plant.step(np.ones(7))
            before = state()
            observe(plant)
            np.testing.assert_array_equal(state(), before)
        assert not release.is_set()
        release.set()
        assert received.wait(2)
    assert len(sent) == 2
    assert sent[1].state_sig == int(
        mj.mjtState.mjSTATE_TIME | mj.mjtState.mjSTATE_QPOS | mj.mjtState.mjSTATE_QVEL
    )
    assert sent[1].state[0] == pytest.approx(0.003)
    assert not np.shares_memory(sent[1].state, plant.data.qpos)


def test_server_observes_only_completed_steps(monkeypatch):
    pytest.importorskip("franky_sim")
    from franka_twin.sim.fci import server

    plant = ActuatorPlant(PlantConfig(friction_model="M0"))
    monkeypatch.setattr(server, "build_client_library", lambda model: b"")
    calls = []
    endpoint = server.PandaServer(plant, on_step=lambda p: calls.append(("observe", p.data.time)))
    endpoint.current_motion_id = 1
    endpoint.send_state = lambda: calls.append(("send", plant.data.time))
    wire = server.PROTOCOL.udp_command_struct
    endpoint.udp = SimpleNamespace(
        recv=lambda size: wire.pack(0, *([0.0] * 38), False, False, *([0.5] * 7))
    )
    endpoint.sequence = 1
    endpoint._process_udp_commands()
    assert calls == []
    endpoint.sequence = 0
    endpoint._process_udp_commands()
    assert calls == [("observe", 0.001), ("send", 0.001)]
