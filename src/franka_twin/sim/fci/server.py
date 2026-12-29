"""Torque-only, command-clocked Panda FCI v5 endpoint on IPv4 loopback."""

from __future__ import annotations

import logging
import platform
import select
import socket
import struct
import time
from collections.abc import Callable
from threading import Event

import numpy as np
from franky_sim.franka_robot_protocol import (
    ROBOT_PROTOCOL_VERSIONS,
    AutomaticErrorRecoveryCommand,
    LoadModelLibraryCommand,
    LoadModelLibraryStatus,
    MoveCommand,
    MoveCommandControllerMode,
    MoveCommandMotionGeneratorMode,
    MoveStatus,
    RobotCommand,
    RobotMode,
    SetCollisionBehaviorCommand,
    SetLoadCommand,
    StateControllerMode,
    StateMotionGeneratorMode,
    StopMoveCommand,
    UDPCommand,
)
from franky_sim.franka_robot_state import FrankaRobotState
from franky_sim.franka_server import FrankaServer
from franky_sim.model_library import Architecture, System

from franka_twin.robot.safety import PayloadSpec
from franka_twin.sim.fci.model import build_client_library
from franka_twin.sim.plant import ActuatorPlant

logger = logging.getLogger(__name__)

HOST = "127.0.0.1"
PROTOCOL = ROBOT_PROTOCOL_VERSIONS[5]


class _Model(LoadModelLibraryCommand):
    def handle(self, server):
        if self.architecture != Architecture.kX64 or self.system != System.kLinux:
            self.reply(server, LoadModelLibraryStatus.kError)
            return
        self.reply(server, LoadModelLibraryStatus.kSuccess, server.library)


class _Load(SetLoadCommand):
    def handle(self, server):
        if server.current_motion_id is not None:
            self.reply(server, 1)
            return
        try:
            load = PayloadSpec(self.m_load, self.F_x_Cload, self.I_load)
            load.validate()
            server.plant.set_registered_payload(load if load.mass_kg else None)
        except ValueError:
            self.reply(server, 1)
            return
        self.reply(server, 0)


class _Move(MoveCommand):
    def handle(self, server):
        # Server 5 pairs external torque control with a velocity placeholder.
        # libfranka may populate dq_c during tracking. Only tau_J_d drives the plant.
        if (
            server.current_motion_id is not None
            or self.controller_mode != MoveCommandControllerMode.kExternalController
            or self.motion_generator_mode != MoveCommandMotionGeneratorMode.kJointVelocity
        ):
            self.reply(server, MoveStatus.kCommandNotPossibleRejected)
            return
        server.current_motion_id = self.command_id
        self.reply(server, MoveStatus.kMotionStarted)
        # libfranka first reads the mode transition, then reads the first control sample.
        server.send_state()
        server.first_sample_due = time.monotonic() + 0.003


class PandaServer(FrankaServer):
    """Reuse franky-sim TCP framing/dispatch, with a dedicated lockstep UDP transport."""

    def __init__(
        self, plant: ActuatorPlant, on_step: Callable[[ActuatorPlant], None] | None = None
    ):
        if platform.system() != "Linux" or platform.machine() != "x86_64":
            raise RuntimeError("The local FCI model library requires Linux x86-64")
        if plant.config.robot_model != "panda" or plant.config.dt != 0.001:
            raise ValueError("Panda Server 5 requires a 1 ms Panda plant")
        self.plant = plant
        self.on_step = on_step
        self.library = build_client_library(plant.bare_rb.model)
        self.udp = None
        self.current_motion_id = None
        self.first_sample_due = None
        self.sequence = 0
        handlers = (
            _Move,
            StopMoveCommand,
            _Load,
            _Model,
            SetCollisionBehaviorCommand,
            AutomaticErrorRecoveryCommand,
        )
        super().__init__([HOST], 1337, {c.command_type: c for c in handlers}, 5)

    def _decode_command(self, wire_command):
        return PROTOCOL.decode_command(wire_command)

    def _encode_command(self, command):
        return PROTOCOL.encode_command(command)

    def _encode_status(self, status):
        return PROTOCOL.encode_status(status)

    @property
    def udp_connected(self):
        return self.udp is not None

    def _setup_udp_connection(self, network_udp_port):
        # Filter datagrams by the exact local peer negotiated over TCP.
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp.bind((HOST, 0))
        self.udp.connect((HOST, network_udp_port))
        self.udp.setblocking(False)

    def _reset_state(self):
        if self.udp is not None:
            self.udp.close()
            self.udp = None
        self.current_motion_id = self.first_sample_due = None
        self.sequence = 0

    def cleanup(self):
        self.reset_state()
        super().cleanup()

    def stop_motion(self, status=MoveStatus.kPreempted):
        if self.current_motion_id is not None:
            self.send_response(RobotCommand.kMove, self.current_motion_id, status)
        self.current_motion_id = self.first_sample_due = None

    def _get_state_bytes(self):
        frame = self.plant.observe()
        load = self.plant.config.registered_payload
        q, dq, pose = (tuple(frame[k]) for k in ("q", "dq", "O_T_EE"))
        state = FrankaRobotState(
            q=q,
            q_d=q,
            theta=q,
            dq=dq,
            dq_d=dq,
            dtheta=dq,
            tau_J=tuple(frame["tau_J"]),
            tau_J_d=tuple(frame["tau_J_d"]),
            dtau_J=tuple(frame["dtau_J"]),
            O_T_EE=pose,
            O_T_EE_d=pose,
            O_T_EE_c=pose,
            m_load=frame["m_load"],
            F_x_Cload=tuple(load.com_m) if load else (0.0,) * 3,
            I_load=tuple(load.inertia_col_major) if load else (0.0,) * 9,
            control_command_success_rate=1.0,
        )
        if self.current_motion_id is not None:
            state = state.replace(
                robot_mode=RobotMode.kMove,
                controller_mode=StateControllerMode.kExternalController,
                motion_generator_mode=StateMotionGeneratorMode.kJointVelocity,
            )
        return state.pack_state(PROTOCOL)

    def send_state(self):
        if self.udp is not None:
            # Wire IDs must increase even for idle reads. Only a torque steps physics.
            self.sequence += 1
            self.udp.send(struct.pack("<Q", self.sequence) + self._get_state_bytes())

    def _process_udp_commands(self):
        if not self.udp_connected:
            return
        try:
            packet = self.udp.recv(65536)
        except BlockingIOError:
            return
        if (
            self.current_motion_id is None
            or self.first_sample_due is not None
            or len(packet) != PROTOCOL.udp_command_struct.size
        ):
            return
        command = UDPCommand.from_bytes(packet, PROTOCOL)
        if command.message_id != self.sequence:
            return
        if not np.isfinite(command.tau_J_d).all():
            self.stop_motion(MoveStatus.kInputErrorAborted)
        else:
            self.plant.step(command.tau_J_d)
            if self.on_step is not None:
                self.on_step(self.plant)
            if command.motion_generation_finished:
                self.stop_motion(MoveStatus.kSuccess)
        # The idle branch of run() publishes the final state after a stop.
        if self.current_motion_id is not None:
            self.send_state()

    def run(self, stop: Event | None = None):
        """Serve one controller at a time. No wall-clock fallback during motion."""
        self.init()
        print(f"Panda FCI Server 5 ready at {HOST}:1337 (lockstep)", flush=True)
        try:
            while stop is None or not stop.is_set():
                try:
                    self.process_commands()
                    if not self.udp_connected:
                        time.sleep(0.001)
                        continue
                    if self.current_motion_id is None:
                        self.send_state()
                        timeout = 0.001
                    elif self.first_sample_due is not None:
                        timeout = self.first_sample_due - time.monotonic()
                        if timeout <= 0:
                            self.first_sample_due = None
                            self.send_state()
                            continue
                    else:
                        timeout = 0.05
                    select.select([self._tcp_socket, self.udp], [], [], timeout)
                except (ConnectionError, struct.error, ValueError) as exc:
                    logger.warning("Closing FCI session: %s", exc)
                    self.reset_state()
        finally:
            self.cleanup()
