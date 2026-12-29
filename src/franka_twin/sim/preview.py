"""Offline trajectory audits and optional, one-way MuJoCo Studio previews."""

import errno
import importlib
import logging
import socket
import subprocess
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from ipaddress import IPv4Address
from pathlib import Path
from threading import Event, Thread
from typing import Literal

import mujoco as mj
import numpy as np
from rich.console import Console
from rich.table import Table
from rich.text import Text

from franka_twin.core.profile import RobotProfile
from franka_twin.core.term import fmt_duration
from franka_twin.robot.campaign import (
    _DEFAULT_FOURIER_SPLITS,
    CampaignConfig,
    _build_dwell_schedule,
)
from franka_twin.robot.excite import (
    build_chirp_torque_profile,
    build_fourier_trajectory,
    build_safe_step_profile,
    quintic_blend,
    validate_joint_trajectory,
)
from franka_twin.robot.safety import get_joint_limits, get_kinematic_limits
from franka_twin.sim.dynamics import RigidBodyModel, _rigid_body_spec
from franka_twin.sim.plant import ActuatorPlant

logger = logging.getLogger(__name__)


def find_free_port(
    host: str, preferred_port: int, *, strict_port: bool = False, max_attempts: int = 100
) -> int:
    """Probe sequential TCP ports without keeping a listening socket open."""
    if not 0 <= preferred_port <= 65535 or max_attempts < 1:
        raise ValueError("Expected port in 0..65535 and positive max_attempts")
    first = preferred_port or 8765
    stop = min(65536, first + (1 if strict_port else max_attempts))
    for port in range(first, stop):
        with socket.socket() as sock:
            try:
                sock.bind((host, port))
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE:
                    raise
            else:
                return port
    span = str(first) if stop == first + 1 else f"{first}..{stop - 1}"
    raise OSError(errno.EADDRINUSE, f"Viewer port {span} in use on {host}")


_VIRTUAL_IFACE_PREFIXES = (
    "lo",
    "docker",
    "br-",
    "veth",
    "virbr",
    "tun",
    "tap",
    "wg",
    "tailscale",
    "utun",
    "zt",
    "cni",
    "flannel",
    "kube",
    "podman",
    "vmnet",
    "vboxnet",
    "dummy",
)


def _is_virtual_interface(interface: str) -> bool:
    name = interface.partition("@")[0].lower()
    return name.startswith(_VIRTUAL_IFACE_PREFIXES)


def discover_host_ipv4s() -> list[tuple[str, str]]:
    """Return physical LAN (interface, address) pairs, falling back to default route."""
    found = {}

    def add(interface: str, address: str) -> None:
        if _is_virtual_interface(interface):
            return
        try:
            ip = IPv4Address(address.partition("/")[0])
        except ValueError:
            return
        if not (ip.is_loopback or ip.is_unspecified or ip.is_multicast):
            found.setdefault(str(ip), interface)

    try:
        result = subprocess.run(
            ["ip", "-br", "-4", "addr", "show"],
            capture_output=True,
            text=True,
            check=True,
            timeout=2,
        )
        for line in result.stdout.splitlines():
            fields = line.split()
            if len(fields) < 3 or fields[1].upper() == "DOWN":
                continue
            for address in fields[2:]:
                add(fields[0], address)
    except (OSError, subprocess.SubprocessError):
        pass
    if not found:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                # Route lookup only. No datagram is sent.
                sock.connect(("192.0.2.1", 9))
                add("default", sock.getsockname()[0])
        except OSError:
            pass
    return [(interface, address) for address, interface in found.items()]


def print_viewer_banner(
    port: int, *, title: str, host: str = "0.0.0.0", console: Console | None = None
) -> None:
    """Print one concise physical LAN hint without duplicating Studio's Local/Remote banner."""
    _ = title
    if host not in ("0.0.0.0", "::"):
        return
    addrs = discover_host_ipv4s()
    if not addrs:
        return
    out = console or Console()
    links = Text("LAN: ", style="bold")
    for idx, (interface, address) in enumerate(addrs):
        if idx:
            links.append(" · ", style="dim")
        links.append(f"http://{address}:{port}/", style="cyan")
        links.append(f" ({interface})", style="dim")
    out.print(links)


@dataclass(frozen=True)
class PreviewSegment:
    name: str
    stage: str
    t: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    ddq: np.ndarray


@dataclass(frozen=True)
class ClearanceReport:
    segment_name: str
    stage: str
    duration_s: float
    collision_frames: int
    min_limit_margin_deg: float
    max_speed_rad_s: float
    max_accel_rad_s2: float
    passed: bool
    issues: tuple[str, ...]


def _margin_deg(q, lower, upper) -> float:
    return float(np.rad2deg(np.minimum(q - lower, upper - q).min()))


def _state_templates(
    model: mj.MjModel, tool_qpos: Mapping[str, float] | None
) -> tuple[np.ndarray, np.ndarray]:
    # Preserve MJCF reference positions, including quaternions, for unspecified joints.
    qpos = model.qpos0.copy()
    for name, value in (tool_qpos or {}).items():
        j = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name)
        if j < 7 or int(model.jnt_type[j]) not in (
            mj.mjtJoint.mjJNT_HINGE,
            mj.mjtJoint.mjJNT_SLIDE,
        ):
            raise ValueError(f"Expected a scalar tool joint, got {name!r}")
        if not np.isfinite(value):
            raise ValueError(f"Non-finite position for {name!r}")
        qpos[model.jnt_qposadr[j]] = value
    return qpos, np.zeros(model.nv)


def _scene_collision_checker(model: mj.MjModel, tool_qpos: Mapping[str, float] | None):
    data = mj.MjData(model)
    data.qpos[:], data.qvel[:] = _state_templates(model, tool_qpos)

    def check(q):
        # Position-only forward passes leave the static tool coordinates intact.
        data.qpos[:7] = q
        mj.mj_fwdPosition(model, data)
        contacts = []
        for contact in data.contact:
            if contact.dist <= 0:
                a, b = model.geom_bodyid[contact.geom]
                contacts.append((model.body(a).name, model.body(b).name, contact.dist))
        return bool(contacts), contacts

    return check


def audit_preview_segments(
    rb: RigidBodyModel,
    segments: Sequence[PreviewSegment],
    *,
    velocity_scale: float = 0.35,
    accel_scale: float = 0.35,
    margin_rad: float = 0.02,
    collision_model: mj.MjModel | None = None,
    tool_qpos: Mapping[str, float] | None = None,
) -> list[ClearanceReport]:
    """Run campaign preflight at every sample, counting frames rather than contact pairs."""
    if not (0 < velocity_scale <= 1 and 0 < accel_scale <= 1):
        raise ValueError("velocity_scale and accel_scale must lie in (0, 1]")
    lower, upper = get_joint_limits(rb.robot_model)
    vel, acc = get_kinematic_limits(rb.robot_model)
    check_collision = (
        rb.check_self_collision
        if collision_model is None
        else _scene_collision_checker(collision_model, tool_qpos)
    )
    reports = []
    for seg in segments:
        ok, issues = validate_joint_trajectory(
            seg.q,
            seg.dq,
            model=rb.robot_model,
            margin_rad=margin_rad,
            max_vel_rad_s=velocity_scale * vel,
        )
        if ok:
            if seg.ddq.shape != seg.q.shape or not np.isfinite(seg.ddq).all():
                issues.append("ddq_traj must be finite and match q_traj")
            elif len(violations := np.argwhere(np.abs(seg.ddq) > accel_scale * acc)):
                i, j = violations[0]
                issues.append(f"J{j + 1} acceleration limit at sample {i}")
        # Count every colliding frame even when a kinematic limit already failed.
        hits = 0
        for i, q in enumerate(seg.q):
            if not np.isfinite(q).all():
                continue
            hit, contacts = check_collision(q)
            if hit:
                hits += 1
                if not issues:
                    a, b, dist = min(contacts, key=lambda pair: pair[2])
                    issues.append(f"Self-collision at sample {i}: {a} / {b}, dist={dist:.6g} m")
        reports.append(
            ClearanceReport(
                segment_name=seg.name,
                stage=seg.stage,
                duration_s=float(seg.t[-1] - seg.t[0]),
                collision_frames=hits,
                min_limit_margin_deg=_margin_deg(seg.q, lower, upper),
                max_speed_rad_s=float(np.abs(seg.dq).max()),
                max_accel_rad_s2=float(np.abs(seg.ddq).max()),
                passed=not issues,
                issues=tuple(issues),
            )
        )
    return reports


def print_clearance_table(
    reports: Sequence[ClearanceReport], *, label: str, console: Console | None = None
) -> bool:
    out = console or Console()
    table = Table(title=Text(f"Clearance · {label}"), header_style="bold cyan")
    table.add_column("Segment")
    for name in ("Duration", "Margin", "|dq|\nrad/s", "|ddq|\nrad/s²", "Hits"):
        table.add_column(name, justify="right")
    table.add_column("Result")
    for r in reports:
        table.add_row(
            Text(r.segment_name),
            fmt_duration(r.duration_s),
            f"{r.min_limit_margin_deg:.2f}°",
            f"{r.max_speed_rad_s:.3f}",
            f"{r.max_accel_rad_s2:.3f}",
            str(r.collision_frames),
            Text("Pass", style="bold green") if r.passed else Text("Fail", style="bold red"),
        )
    out.print(table)
    for r in reports:
        if r.issues:
            out.print(Text(f"{r.segment_name} · " + ", ".join(r.issues), style="red"))
    return all(r.passed for r in reports)


def build_collect_preview_segments(
    profile: RobotProfile,
    *,
    stages: Sequence[str] = ("dwells", "fourier", "wrist"),
    dwell_profile: RobotProfile | None = None,
    fourier_amplitude_rad: float = 0.25,
    fourier_window: Literal["sin4", "flat_top"] = "sin4",
    velocity_scale: float = 0.35,
    accel_scale: float = 0.35,
    wrist_duration_s: float = 8.0,
) -> list[PreviewSegment]:
    """Reproduce the campaign references assuming a stationary start at ready."""
    from franka_twin.ident.payload import build_inertia_wrist_trajectory

    cfg = CampaignConfig(
        profile=profile,
        session_dir=Path("."),
        stages=tuple(stages),
        dwell_profile=dwell_profile,
        fourier_amplitude_rad=fourier_amplitude_rad,
        fourier_window=fourier_window,
        wrist_duration_s=wrist_duration_s,
        velocity_scale=velocity_scale,
        accel_scale=accel_scale,
    )
    ready = profile.ready_rad
    lower, upper = get_joint_limits(profile.robot_model)
    vel, acc = get_kinematic_limits(profile.robot_model)
    segments = []

    def hold(name: str, stage: str, t: np.ndarray) -> None:
        # Step and chirp excite feedforward torque while the joint reference stays fixed.
        q = np.repeat(ready[None, :], len(t), axis=0)
        segments.append(PreviewSegment(name, stage, t, q, np.zeros_like(q), np.zeros_like(q)))

    for stage in stages:
        if stage == "ready":
            hold("ready", stage, np.arange(round(cfg.ready_duration_s * 1000) + 1) / 1000)
        elif stage == "step":
            step = profile.raw.get("latency_step", {})
            amps = step.get("step_torque_Nm", [3, 3, 3, 3, 1.5, 1.5, 1])
            for j in step.get("joint_indices", range(7)):
                if not 0 <= j < 7 or j >= len(amps):
                    raise ValueError(f"Invalid step joint or missing torque for index {j}")
                for sign in cfg.step_polarities:
                    t, _ = build_safe_step_profile(
                        j,
                        sign * abs(amps[j]),
                        baseline_s=step.get("baseline_s", 0.5),
                        step_duration_s=step.get("step_duration_s", 0.15),
                    )
                    hold(f"step_j{j + 1}_{'pos' if sign > 0 else 'neg'}", stage, t)
        elif stage == "dwells":
            source = dwell_profile or profile
            poses = np.asarray(source.raw.get("dwell_poses_deg", []), dtype=float)
            if not poses.size and dwell_profile is None and len(stages) > 1:
                logger.warning("Skipping dwells for %s without dwell_poses_deg", source.name)
                continue
            if (
                not poses.size
                or poses.ndim != 2
                or poses.shape[1] != 7
                or not np.isfinite(poses).all()
            ):
                raise ValueError(
                    f"{source.name} needs finite N x 7 dwell_poses_deg. Pass --dwell-profile."
                )
            t, q, dq, ddq, _ = _build_dwell_schedule(
                ready,
                poses,
                lower=lower,
                upper=upper,
                approach_offset_rad=cfg.dwell_approach_offset_rad,
                transition_s=cfg.dwell_transition_s,
                approach_s=cfg.dwell_approach_s,
                settle_s=cfg.dwell_settle_s,
                hold_s=cfg.dwell_hold_s,
            )
            name = "bare_dwells" if profile.name == "bare" else "loaded_dwells"
            segments.append(PreviewSegment(name, stage, t, q, dq, ddq))
        elif stage == "fourier":
            splits = profile.raw.get("fourier", {}).get("splits") or _DEFAULT_FOURIER_SPLITS
            for i, split in enumerate(splits):
                duration = cfg.fourier_base_duration_s * max(0.75, float(split.get("stretch", 1)))
                trajectory = build_fourier_trajectory(
                    ready,
                    duration_s=duration,
                    amplitude=fourier_amplitude_rad,
                    seed=101 + i,
                    lower_limits=lower + 0.05,
                    upper_limits=upper - 0.05,
                    window=fourier_window,
                )
                segments.append(PreviewSegment(str(split["name"]), stage, *trajectory))
        elif stage == "wrist":
            for name, seed in (("inertia_wrist_train", 201), ("inertia_wrist_val", 202)):
                t, q, dq, ddq = build_inertia_wrist_trajectory(
                    ready,
                    duration_s=wrist_duration_s,
                    seed=seed,
                    lower_limits=lower + 0.05,
                    upper_limits=upper - 0.05,
                )
                ratio = max(
                    np.max(np.abs(dq) / (vel * velocity_scale)),
                    np.max(np.abs(ddq) / (acc * accel_scale)),
                )
                if ratio > 1:
                    alpha = 0.95 / ratio
                    q, dq, ddq = ready + alpha * (q - ready), alpha * dq, alpha * ddq
                segments.append(PreviewSegment(name, stage, t, q, dq, ddq))
        elif stage == "chirp":
            t, _ = build_chirp_torque_profile(
                cfg.chirp_joint_index,
                amplitude_nm=cfg.chirp_amplitude_nm,
                duration_s=cfg.chirp_duration_s,
            )
            hold(f"chirp_j{cfg.chirp_joint_index + 1}", stage, t)
    if not segments:
        raise ValueError("No preview segments for the requested stages")
    return segments


def build_handeye_preview_segments(
    profile: RobotProfile,
    poses_rad: np.ndarray,
    *,
    transition_s: float = 2.0,
    hold_s: float = 0.5,
) -> list[PreviewSegment]:
    """Build a continuous, endpoint-inclusive tour with a stationary hold at each pose."""
    poses = np.asarray(poses_rad, dtype=float)
    if poses.ndim != 2 or poses.shape[1] != 7 or not len(poses) or not np.isfinite(poses).all():
        raise ValueError("poses_rad must be a non-empty finite (N, 7) array")
    if not np.isfinite([transition_s, hold_s]).all() or transition_s <= 0 or hold_s < 0:
        raise ValueError("Expected positive transition_s and nonnegative hold_s")
    n, hold = int(np.ceil(transition_s * 1000)), int(np.ceil(hold_s * 1000))
    t_move = np.linspace(0, transition_s, n + 1)
    s, sd, sdd = np.array([quintic_blend(t, transition_s) for t in t_move]).T[:, :, None]
    t_hold = np.linspace(0, hold_s, hold + 1)[1:]
    t = np.empty(1 + (len(poses) + 1) * n + len(poses) * hold)
    q = np.empty((len(t), 7))
    dq, ddq = np.zeros_like(q), np.zeros_like(q)
    t[0], q[0] = 0, profile.ready_rad
    start = 0
    for i, target in enumerate([*poses, profile.ready_rad]):
        move = slice(start, start + n + 1)
        span = target - q[start]
        t[move] = t[start] + t_move
        q[move], dq[move], ddq[move] = q[start] + s * span, sd * span, sdd * span
        start += n
        q[start] = target
        if i < len(poses):
            rest = slice(start + 1, start + 1 + hold)
            t[rest], q[rest] = t[start] + t_hold, target
            start += hold
    return [PreviewSegment("Hand-eye tour", "handeye", t, q, dq, ddq)]


def add_visual_board_to_spec(
    spec: mj.MjSpec,
    *,
    squares_x: int,
    squares_y: int,
    square_length_m: float,
    T_base_board: np.ndarray,
    thickness_m: float = 0.003,
) -> mj.MjSpec:
    """Place a massless checkerboard at the centred hand-eye grid frame."""
    transform = np.asarray(T_base_board, dtype=float)
    if (
        transform.shape != (4, 4)
        or not np.isfinite(transform).all()
        or not np.allclose(transform[3], [0, 0, 0, 1])
        or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6)
        or np.linalg.det(transform[:3, :3]) < 0
    ):
        raise ValueError("T_base_board must be a rigid 4 x 4 transform")
    if (
        not np.isfinite([square_length_m, thickness_m]).all()
        or min(square_length_m, thickness_m) <= 0
        or any(not isinstance(n, (int, np.integer)) or n < 1 for n in (squares_x, squares_y))
    ):
        raise ValueError("Expected positive checkerboard dimensions and square counts")
    scene = spec.copy()
    scene.add_texture(
        name="checker",
        type=mj.mjtTexture.mjTEXTURE_2D,
        builtin=mj.mjtBuiltin.mjBUILTIN_CHECKER,
        width=128,
        height=128,
        rgb1=[0.97] * 3,
        rgb2=[0.04] * 3,
    )
    # One repeat of the built-in checker contains two squares per side.
    material = scene.add_material(name="board", texrepeat=[squares_x / 2, squares_y / 2])
    material.textures[int(mj.mjtTextureRole.mjTEXROLE_RGB)] = "checker"
    quat = np.empty(4)
    mj.mju_mat2Quat(quat, transform[:3, :3].flatten())
    scene.worldbody.add_geom(
        name="handeye_board",
        type=mj.mjtGeom.mjGEOM_BOX,
        material=material.name,
        size=[squares_x * square_length_m / 2, squares_y * square_length_m / 2, thickness_m / 2],
        pos=transform[:3, 3],
        quat=quat,
        contype=0,
        conaffinity=0,
        mass=0.0,
    )
    return scene


def _add_preview_stage(spec: mj.MjSpec) -> None:
    """Add visual-only classic Menagerie deep-blue checker stage (zero collision impact)."""
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.visual.headlight.ambient = [0.3, 0.3, 0.3]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    spec.visual.rgba.haze = [0.15, 0.25, 0.35, 1.0]

    spec.add_texture(
        name="preview_skybox",
        type=mj.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.3, 0.5, 0.7],
        rgb2=[0.0, 0.0, 0.0],
        width=512,
        height=3072,
    )
    spec.add_texture(
        name="preview_ground_tex",
        type=mj.mjtTexture.mjTEXTURE_2D,
        builtin=mj.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.2, 0.3, 0.4],
        rgb2=[0.1, 0.2, 0.3],
        mark=mj.mjtMark.mjMARK_EDGE,
        markrgb=[0.8, 0.8, 0.8],
        width=300,
        height=300,
    )
    ground_mat = spec.add_material(
        name="preview_ground_mat",
        texrepeat=[5.0, 5.0],
        texuniform=True,
        reflectance=0.2,
    )
    ground_mat.textures[int(mj.mjtTextureRole.mjTEXROLE_RGB)] = "preview_ground_tex"
    spec.worldbody.add_geom(
        name="preview_table",
        type=mj.mjtGeom.mjGEOM_PLANE,
        pos=[0.0, 0.0, 0.0],
        size=[0.0, 0.0, 0.05],
        material=ground_mat.name,
        contype=0,
        conaffinity=0,
    )
    spec.worldbody.add_light(
        name="preview_top_light",
        pos=[0.0, 0.0, 2.0],
        type=mj.mjtLightType.mjLIGHT_POINT,
        castshadow=False,
    )
    spec.worldbody.add_light(
        name="preview_dir_light",
        pos=[0.0, 0.0, 1.5],
        dir=[0.0, 0.0, -1.0],
        type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,
        castshadow=False,
    )


_GRIPPER_PACKAGE = "adaptive_tactile_gripper_description"


def _mount_tool(spec: mj.MjSpec, tool: mj.MjSpec, profile: RobotProfile) -> None:
    # The arm builder has already removed the seven-axis home keyframe.
    link6, link7 = (joint.parent for joint in spec.joints[-2:])
    half_yaw = np.deg2rad(float(profile.raw.get("flange_yaw_deg", 0.0))) / 2
    flange = link7.add_frame(
        pos=[0.0, 0.0, float(profile.raw.get("flange_z_offset_m", 0.107))],
        quat=[np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)],
    )
    # Tool keyframes can still include the floating base coordinates.
    for key in tool.keys:
        tool.delete(key)
    roots = set()
    for i, body in enumerate(tool.worldbody.bodies):
        for joint in body.joints:
            if joint.type == mj.mjtJoint.mjJNT_FREE:
                tool.delete(joint)
        if not body.name:
            name = f"root_{i}"
            while tool.body(name) is not None:
                name += "_"
            body.name = name
        roots.add(body.name)
    if tool.body("cam_camera_assembly") is not None:
        roots.add("cam_camera_assembly")
    spec.attach(tool, prefix="tool/", frame=flange)
    for name in sorted(roots):
        for link in (link7, link6):
            spec.add_exclude(bodyname1=link.name, bodyname2=f"tool/{name}")


def build_preview_scene(
    profile: RobotProfile, *, board_spec: dict | None = None, tool_mjcf: str | Path | None = None
) -> tuple[mj.MjSpec, dict[str, float], str]:
    """Resolve geometry and static tool coordinates once for both audit and playback."""
    raw = profile.raw
    box = raw.get("fallback_collision_box_m")
    mode = "box" if box is not None else "bare"
    tool = None
    tool_qpos = {}
    if tool_mjcf is not None:
        tool = mj.MjSpec.from_file(str(tool_mjcf))
        mode = "custom"
    elif raw.get("companion_repo") == _GRIPPER_PACKAGE:
        try:
            pkg = importlib.import_module(_GRIPPER_PACKAGE)
        except ImportError:
            if box is not None:
                mode = "fallback"
        else:
            tool = pkg.build_gripper_spec(
                left_sensor=raw.get("left_sensor"),
                right_sensor=raw.get("right_sensor"),
                with_camera=raw.get("with_camera", False),
                fixed_base=True,
            )
            positions = pkg.get_joint_positions(float(raw.get("reference_opening_rad", 0.0)))
            tool_qpos = {f"tool/{name}": float(value) for name, value in positions.items()}
            mode = "gripper"

    spec = _rigid_body_spec(profile.robot_model, None, box if tool is None else None)
    if tool is not None:
        _mount_tool(spec, tool, profile)
    elif box is not None:
        spec.geom("tool_box").rgba = [0.13, 0.58, 0.93, 0.48]
    _add_preview_stage(spec)
    if board_spec is not None:
        spec = add_visual_board_to_spec(spec, **board_spec)
    return spec, tool_qpos, mode


def build_preview_spec(
    profile: RobotProfile, *, board_spec: dict | None = None, tool_mjcf: str | Path | None = None
) -> mj.MjSpec:
    """Build the preview geometry. Use build_preview_scene for static joint positions."""
    spec, _, mode = build_preview_scene(profile, board_spec=board_spec, tool_mjcf=tool_mjcf)
    if mode == "fallback":
        logger.info("Using fallback_collision_box_m. Install [gripper] for the detailed mesh.")
    return spec


@contextmanager
def _web_viewer(model, port, strict_port, title, plugins=()):
    """Publish the scene once. Never process simulation edits from a browser."""
    from mujoco.studio import launch_web, messages, plugin, viewer_protocol

    ready = Event()

    class Scene(plugin.ViewerPlugin):
        @messages.handler
        def on_model(self, event: messages.PostModelEvent) -> None:
            self.viewer.vis_options.geomgroup[3] = 0
            camera = self.viewer.camera
            # Frame the arm to the right of the playback panel, centred for the observer.
            camera.lookat[:] = [-0.10, -0.22, 0.4] if plugins else [0.22, 0, 0.4]
            camera.azimuth, camera.elevation, camera.distance = 125, -24, 1.65
            ready.set()

    port = find_free_port("0.0.0.0", port, strict_port=strict_port)
    config = viewer_protocol.ViewerConfig(gfx="web", title=title, http_port=port)
    with launch_web.launch(config, plugins=[Scene(), *plugins]) as handle:
        handle.set_model(model)
        while not ready.wait(0.05):
            if not handle.is_running():
                raise RuntimeError("Studio closed before loading the preview")
        print_viewer_banner(port, title=title)
        yield handle


def run_trajectory_web_preview(
    spec: mj.MjSpec | mj.MjModel,
    segments: Sequence[PreviewSegment],
    reports: Sequence[ClearanceReport],
    *,
    port: int = 8765,
    strict_port: bool = False,
    title: str = "Franka Trajectory Preview",
    tool_qpos: Mapping[str, float] | None = None,
) -> None:
    """Play on the viewer's private model and data. No dynamics are stepped."""
    from mujoco.studio import messages, plugin
    from mujoco.studio.dear_imgui import dear_imgui as gui
    from mujoco.studio.implot import implot

    if not segments or len(segments) != len(reports):
        raise ValueError("Expected a clearance report for each preview segment")
    names = [seg.name for seg in segments]
    speeds = (0.25, 0.5, 1, 2, 4)
    model = spec.compile() if isinstance(spec, mj.MjSpec) else spec
    link7 = model.body(model.jnt_bodyid[6]).name
    lower, upper = get_joint_limits("fr3" if link7 == "fr3_link7" else "panda")
    qpos_template, qvel_template = _state_templates(model, tool_qpos)

    def show_frame(model, data, seg, i):
        data.time = seg.t[i]
        data.qpos[:7], data.qvel[:7] = seg.q[i], seg.dq[i]
        data.qpos[7:], data.qvel[7:] = qpos_template[7:], qvel_template[7:]
        mj.mj_forward(model, data)

    class Playback(plugin.ViewerPlugin):
        index = 0
        elapsed = 0.0
        playing = False
        loop = True
        speed = 2
        joint = 0

        @messages.handler
        def on_model(self, event: messages.PostModelEvent) -> None:
            show_frame(event.model, event.data, segments[0], 0)

        def controls(self, seg, duration):
            gui.SetNextItemWidth(-1)
            changed, self.index = gui.Combo("##segment", self.index, names)
            if changed:
                seg = segments[self.index]
                duration = float(seg.t[-1] - seg.t[0])
                self.elapsed = 0.0
            gui.ProgressBar(self.elapsed / duration if duration else 1.0, gui.Vec2(-1, 6), "")
            gui.SetNextItemWidth(-1)
            moved, ms = gui.SliderInt(
                "##timeline", round(self.elapsed * 1000), 0, round(duration * 1000), "%d ms"
            )
            if moved:
                self.elapsed = min(ms / 1000, duration)
            if gui.Button("Pause" if self.playing else "Play"):
                if self.elapsed >= duration:
                    self.elapsed = 0.0
                self.playing = not self.playing
            gui.SameLine()
            gui.SetNextItemWidth(86)
            _, self.speed = gui.Combo("##speed", self.speed, [f"{speed}x" for speed in speeds])
            gui.SameLine()
            _, self.loop = gui.Checkbox("Loop", self.loop)
            gui.SameLine()
            gui.Text(f"{self.elapsed:.2f} / {duration:g} s")
            return seg

        def telemetry(self, seg, i):
            report = reports[self.index]
            margin = _margin_deg(seg.q[i], lower, upper)
            collision = any(contact.dist <= 0 for contact in self.viewer.data.contact)
            clear = report.passed and not collision
            color = gui.Vec4(0.1, 0.63, 0.39, 1) if clear else gui.Vec4(0.92, 0.25, 0.18, 1)
            status = "COLLISION" if collision else ("PASS" if clear else "FAIL")
            gui.TextColored(
                color,
                f"{status}   Margin {margin:.2f} deg   Min {report.min_limit_margin_deg:.2f} deg",
            )
            if report.issues:
                gui.TextWrapped(report.issues[0])
            if gui.BeginTable("Joints", 3):
                for label in ("Joint", "q (deg)", "dq (rad/s)"):
                    gui.TableSetupColumn(label)
                gui.TableHeadersRow()
                for j in range(7):
                    gui.TableNextRow()
                    gui.TableNextColumn()
                    if gui.RadioButton(f"J{j + 1}", self.joint == j):
                        self.joint = j
                    gui.TableNextColumn()
                    gui.Text(f"{np.rad2deg(seg.q[i, j]): .2f}")
                    gui.TableNextColumn()
                    gui.Text(f"{seg.dq[i, j]: .3f}")
                gui.EndTable()
            if implot.BeginPlot("##history", gui.Vec2(-1, 170)):
                end = seg.t[i]
                window = slice(np.searchsorted(seg.t, end - 2), i + 1)
                implot.SetupAxes("Time (s)", "q (deg)", 0, implot.AxisFlags.AutoFit)
                implot.SetupAxisLimits(implot.Axis.X1, end - 2, end, implot.Cond.Always)
                implot.PlotLine(
                    f"J{self.joint + 1}", seg.t[window], np.rad2deg(seg.q[window, self.joint])
                )
                implot.EndPlot()

        @messages.handler
        def draw(self, event: messages.BuildGuiEvent) -> None:
            seg = segments[self.index]
            duration = float(seg.t[-1] - seg.t[0])
            if self.playing:
                self.elapsed += gui.GetIO().DeltaTime * speeds[self.speed]
                if self.elapsed >= duration:
                    if self.loop and duration:
                        self.elapsed %= duration
                    else:
                        self.elapsed, self.playing = duration, False
            gui.SetNextWindowPos(gui.Vec2(16, 16), gui.Cond.Once)
            gui.SetNextWindowSize(gui.Vec2(390, 530), gui.Cond.Once)
            visible, _ = gui.Begin(title)
            try:
                if visible:
                    seg = self.controls(seg, duration)
                i = min(int(np.searchsorted(seg.t, seg.t[0] + self.elapsed)), len(seg.t) - 1)
                show_frame(self.viewer.model, self.viewer.data, seg, i)
                if visible:
                    self.telemetry(seg, i)
            finally:
                gui.End()

    with _web_viewer(model, port, strict_port, title, [Playback()]) as handle:
        while handle.is_running():
            time.sleep(0.1)


_KINEMATICS = int(mj.mjtState.mjSTATE_TIME | mj.mjtState.mjSTATE_QPOS | mj.mjtState.mjSTATE_QVEL)


@contextmanager
def live_plant_preview(
    plant: ActuatorPlant,
    *,
    port: int = 8766,
    strict_port: bool = False,
    title: str = "Panda FCI Server Preview",
) -> Iterator[Callable[[ActuatorPlant], None]]:
    """Copy only time, q and dq. A slow viewer drops frames without pacing lockstep."""
    from mujoco.studio import messages

    pending = deque(maxlen=1)
    size = mj.mj_stateSize(plant.model, _KINEMATICS)
    next_frame = 0.0
    stop = Event()

    def observe(source: ActuatorPlant) -> None:
        nonlocal next_frame
        now = time.monotonic()
        if now >= next_frame:
            next_frame = now + 1 / 30
            state = np.empty(size)
            mj.mj_getState(source.model, source.data, state, _KINEMATICS)
            pending.append(state)

    def publish() -> None:
        # Only the publisher touches Studio's channels and their locks.
        while not stop.is_set():
            if pending:
                handle.send_to_viewer(
                    messages.StateSnapshot(state=pending.pop(), state_sig=_KINEMATICS)
                )
            stop.wait(1 / 30)

    with _web_viewer(plant.model, port, strict_port, title) as handle:
        observe(plant)
        worker = Thread(target=publish, name="plant-preview", daemon=True)
        worker.start()
        try:
            yield observe
        finally:
            stop.set()
            worker.join()
