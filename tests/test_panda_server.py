"""Panda MJCF, command-clocked FCI and installed Server 5 client interoperability."""

import json
import socket
import struct
import threading
import xml.etree.ElementTree as ET
from contextlib import contextmanager

import numpy as np
import pytest
from numpy.testing import assert_allclose

from franka_twin.sim import ActuatorPlant, PlantConfig, resolve_menagerie_xml
from franka_twin.sim.fci.model import panda_config


@pytest.fixture
def custom(tmp_path):
    src = resolve_menagerie_xml("panda")
    root = ET.parse(src)
    root.find("compiler").set("meshdir", str(src.parent / "assets"))
    link = root.find(".//body[@name='link7']")
    link.find("inertial").set("mass", "1.1")
    ET.SubElement(link, "site", name="flange", pos="0.01 0 0.13", euler="0 0 0.3")
    xml = tmp_path / "custom.xml"
    root.write(xml)
    return xml


@pytest.fixture
def params(tmp_path):
    path = tmp_path / "calibrated_params.json"
    path.write_text(
        json.dumps(
            dict(
                robot_model="panda",
                friction_model="M1",
                friction_params={"coulomb": [0.02] * 7, "viscous": [0.05] * 7},
                armature=[0.1] * 7,
                joint_offset_rad=[0.0] * 7,
                delay_steps=2,
                command_lpf_cutoff_hz=100.0,
                payload=dict(
                    mass_kg=0.4,
                    com_m=[0.01, 0, 0.08],
                    inertia_col_major=(np.eye(3) * 0.001).ravel().tolist(),
                    inertia_source="cad",
                ),
                warnings=[],
            )
        )
    )
    return path


def test_custom_panda_and_replay(custom, params):
    plant = ActuatorPlant(panda_config(custom, params))
    for rb in [plant.true_rb, plant.reg_rb, plant.bare_rb]:
        assert rb.model.body("link7").mass[0] == pytest.approx(1.1)
        assert_allclose(rb.model.site("flange").pos, [0.01, 0, 0.13])
    assert_allclose(plant.model.dof_armature, 0.1)
    assert_allclose(plant.model.dof_damping, 0.05)
    assert_allclose(plant.model.dof_frictionloss, 0.02)
    q = plant.q_raw
    assert_allclose(plant.true_rb.gravity(q), plant.reg_rb.gravity(q))
    assert not np.allclose(plant.true_rb.gravity(q), plant.bare_rb.gravity(q))
    for tick in range(3):
        for _ in range(4):
            assert plant.observe()["t_robot_ms"] == tick
        frame = plant.step(np.ones(7))
        assert frame["t_robot_ms"] == tick
        assert_allclose(plant.data.ctrl, 0 if tick < 2 else plant.filter_alpha)
    assert 0 < plant.filter_alpha < 1
    assert plant.observe()["m_load"] == 0.4
    before = plant.data.qpos.copy()
    plant.set_registered_payload(None)
    assert plant.observe()["m_load"] == 0
    assert_allclose(plant.data.qpos, before)
    assert_allclose(plant.reg_rb.gravity(q), plant.bare_rb.gravity(q))
    assert plant.true_rb.has_payload


def test_invalid_model_and_parameters(tmp_path, params):
    xml = tmp_path / "bad.xml"
    xml.write_text("<mujoco><worldbody/></mujoco>")
    with pytest.raises(ValueError, match="seven"):
        ActuatorPlant(panda_config(xml))
    data = json.loads(params.read_text())
    data.update(payload=None, joint_offset_rad=[0.01] * 7, observable_mask=[False] + [True] * 6)
    params.write_text(json.dumps(data))
    cfg = panda_config(params=params)
    assert cfg.payload is None and cfg.registered_payload is None
    assert_allclose(cfg.joint_offset_rad, [0] + [0.01] * 6)
    for key, val in (("robot_model", "fr3"), ("delay_steps", -1), ("friction_model", "M5")):
        params.write_text(json.dumps({**data, key: val}))
        with pytest.raises(ValueError):
            ActuatorPlant(panda_config(params=params))


@pytest.fixture
def fci():
    pytest.importorskip("franky_sim")
    from franka_twin.sim.fci import server

    return server


@pytest.mark.integration
def test_only_fresh_datagrams_step_the_plant(fci):
    from franky_sim.franka_server import Command, MessageHeader

    plant = ActuatorPlant(PlantConfig(friction_model="M0"))
    server = fci.PandaServer(plant)
    with running_server(server), socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as peer:
        peer.bind((fci.HOST, 0))
        peer.settimeout(2)
        with socket.create_connection((fci.HOST, 1337), timeout=2) as tcp:

            def request(command, seq, payload):
                header = MessageHeader(command, seq, len(payload))
                tcp.sendall(header.to_bytes(fci.PROTOCOL.encode_command(command)) + payload)
                reply = tcp.recv(12, socket.MSG_WAITALL)
                assert len(reply) == 12
                _, reply_seq, size = struct.unpack("<III", reply)
                assert reply_seq == seq
                return tcp.recv(size - 12, socket.MSG_WAITALL)[0]

            assert request(Command.kConnect, 0, struct.pack("<HH", 5, peer.getsockname()[1])) == 0
            move = fci.RobotCommand.kMove
            # Reject native impedance control without advancing the model.
            rejected = fci.PROTOCOL.encode_status(fci.MoveStatus.kCommandNotPossibleRejected)
            assert request(move, 1, fci.MoveCommand.STRUCT.pack(0, 0, *([0.0] * 6))) == rejected
            assert request(move, 2, fci.MoveCommand.STRUCT.pack(2, 1, *([0.0] * 6))) == 1

            # Drain idle states, then read the mode transition and first control state.
            for _ in range(2):
                while True:
                    packet, addr = peer.recvfrom(4096)
                    if packet[-9] == int(fci.RobotMode.kMove):
                        break
            seq = struct.unpack_from("<Q", packet)[0]
            assert addr[0] == "127.0.0.1"

            def send(key):
                # The v5 velocity placeholder can be nonzero in external torque mode.
                fields = [0.0] * 38
                fields[7:14] = [0.025] * 7
                msg = fci.PROTOCOL.udp_command_struct.pack(key, *fields, False, False, *([0.5] * 7))
                peer.sendto(msg, addr)

            for offset in (-1, 1, 0, 0, 0):
                send(seq + offset)
            reply = peer.recv(4096)
            assert struct.unpack_from("<Q", reply)[0] == seq + 1
            peer.settimeout(0.03)
            with pytest.raises(socket.timeout):
                peer.recv(4096)
            assert plant.data.time == pytest.approx(0.001)
            assert_allclose(plant.tau_J_d, 0.5)
            reference = ActuatorPlant(plant.config)
            reference.step(np.full(7, 0.5))
            assert_allclose(plant.dq, reference.dq, atol=1e-12)
            peer.settimeout(2)
            send(seq + 1)
            assert struct.unpack_from("<Q", peer.recv(4096))[0] == seq + 2
            assert plant.data.time == pytest.approx(0.002)
            assert request(fci.RobotCommand.kStopMove, 3, b"") == 0
            assert peer.recv(4096)[-9] == int(fci.RobotMode.kIdle)
            assert plant.data.time == pytest.approx(0.002)


@contextmanager
def running_server(server):
    server.init()  # Bind before connecting. Never connect to an unrelated process.
    stop = threading.Event()
    thread = threading.Thread(target=server.run, args=(stop,), daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=3)
        assert not thread.is_alive()


@pytest.mark.integration
def test_franky_server5_model_and_clock(fci, custom, params):
    import franky as f

    from franka_twin.core.profile import detect_installed_franky_server_version

    if detect_installed_franky_server_version()[1] != 5:
        pytest.skip("Requires the Panda Server 5 wheel")
    plant = ActuatorPlant(panda_config(custom, params))
    with running_server(fci.PandaServer(plant)):
        robot = f.Robot(fci.HOST, realtime_config=f.RealtimeConfig.Ignore)
        state = robot.state
        assert state.m_ee == 0 and state.m_total == pytest.approx(0.4)
        rb = plant.reg_rb
        assert_allclose(robot.model.gravity(state), rb.gravity(state.q), atol=1e-7)
        assert_allclose(robot.model.mass(state), rb.mass_matrix(state.q), atol=1e-7)
        assert_allclose(
            robot.model.pose(f.Frame.Flange, state).matrix, rb.flange_pose(state.q), atol=1e-7
        )
        assert_allclose(state.O_T_EE.matrix, rb.flange_pose(state.q), atol=1e-7)
        q = state.q + np.linspace(-0.2, 0.15, 7)
        dq = np.linspace(0.4, -0.25, 7)
        assert_allclose(
            robot.model.coriolis(q, dq, state.I_total, state.m_total, state.F_x_Ctotal),
            rb.coriolis(q, dq),
            atol=1e-7,
        )
        assert plant.data.time == 0
        for _ in range(2):
            rows, done = [], threading.Event()

            def record(state, dt, rel_time, abs_time, next_command):
                rows.append(
                    (
                        state.time.to_msec(),
                        dt.to_msec(),
                        rel_time.to_msec(),
                        abs_time.to_msec(),
                        len(next_command.tau_J),
                    )
                )
                if next_command.motion_finished:
                    done.set()

            start = plant.data.time
            motion = f.TorqueStopMotion()
            motion.register_callback(record)
            robot.move(motion)
            assert done.wait(3)
            assert len(rows) > 1
            assert rows[0][1:] == (0, 0, 0, 7)
            assert_allclose(np.diff(np.asarray(rows)[:, [0, 2, 3]], axis=0), 1)
            assert_allclose(np.asarray(rows)[1:, 1], 1)
            assert plant.data.time - start == pytest.approx(len(rows) * 0.001)
            assert robot.state.robot_mode == f.RobotMode.Idle
        assert robot.state.m_ee == 0
        robot.set_load(0.0, [0.0] * 3, [0.0] * 9)
        assert robot.state.m_total == 0
        assert plant.true_rb.has_payload
        del robot
