"""Hardware profile loader (`configs/*.yaml`)."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass(frozen=True)
class RobotProfile:
    """Validated hardware & identification profile."""

    name: str
    description: str
    robot_model: str
    robot_host: str
    server_version: int
    control_mode: str
    ready_rad: np.ndarray
    desk_load_mode: str
    flange_frame: str
    flange_z_offset_m: float
    attachment_frame: str
    attachment_to_flange_z_deg: float
    flange_yaw_deg: float
    nominal_mass_kg: float
    with_camera: bool
    raw: dict[str, Any]

    def __post_init__(self) -> None:
        from franka_twin.robot.safety import get_joint_limits

        lower, upper = get_joint_limits(self.robot_model)
        if self.control_mode != "torque_only":
            raise ValueError("control_mode must be torque_only")
        q = np.asarray(self.ready_rad, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all() or np.any((q < lower) | (q > upper)):
            raise ValueError("ready_rad must contain seven finite angles within joint limits")
        if self.desk_load_mode not in ("bare-only", "explicit-nonzero"):
            raise ValueError(f"Invalid desk_load_mode: {self.desk_load_mode!r}")
        if not np.isfinite(self.nominal_mass_kg) or self.nominal_mass_kg < 0:
            raise ValueError("nominal_mass_kg must be finite and nonnegative")
        if not isinstance(self.server_version, int) or self.server_version < 5:
            raise ValueError("server_version must be an integer >= 5")


_LIBFRANKA_SERVERS = {
    "0.9.2": 5,
    "0.12.1": 6,
    "0.13.3": 7,
    "0.14.2": 8,
    "0.17.0": 9,
    "0.21.3": 10,
}


def detect_installed_franky_server_version() -> tuple[str | None, int | None]:
    """Return the installed wheel version and its linked server protocol, if known."""
    try:
        version = metadata.version("franky-control")
    except metadata.PackageNotFoundError:
        return None, None
    return version, _LIBFRANKA_SERVERS.get(version.partition("+libfranka.")[2])


def check_profile_wheel_compatibility(profile: RobotProfile) -> tuple[bool, str]:
    model, server = profile.robot_model, profile.server_version
    if (model == "panda" and server != 5) or (model == "fr3" and server < 6):
        return False, f"{model} is incompatible with server {server}"
    version, installed = detect_installed_franky_server_version()
    if installed != server:
        return False, f"franky-control {version} targets server {installed}, expected {server}"
    return True, f"franky-control {version} matches {model} server {server}"


def load_profile(path: str | Path) -> RobotProfile:
    """Load a YAML profile from disk and enforce torque-only control invariants."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("robot", {}), dict):
        raise ValueError("Expected profile and robot configuration mappings")
    robot_cfg = raw.get("robot", {})
    control_mode = str(robot_cfg.get("control_mode", "torque_only"))
    ready_deg = np.asarray(raw.get("ready_deg"), dtype=np.float64)
    if ready_deg.shape != (7,):
        raise ValueError(f"ready_deg must have 7 entries, got shape {ready_deg.shape}")

    return RobotProfile(
        name=str(raw["name"]),
        description=str(raw.get("description", "")),
        robot_model=str(robot_cfg.get("model", "panda")).lower(),
        robot_host=str(robot_cfg.get("host", "172.16.1.2")),
        server_version=robot_cfg.get("server_version", 5),
        control_mode=control_mode,
        ready_rad=np.deg2rad(ready_deg),
        desk_load_mode=str(raw.get("desk_load_mode", "bare-only")),
        flange_frame=str(raw.get("flange_frame", "panda_link8")),
        flange_z_offset_m=float(raw.get("flange_z_offset_m", 0.107)),
        attachment_frame=str(raw.get("attachment_frame", "attachment")),
        attachment_to_flange_z_deg=float(raw.get("attachment_to_flange_z_deg", 135.0)),
        flange_yaw_deg=float(raw.get("flange_yaw_deg", 0.0)),
        nominal_mass_kg=float(raw.get("nominal_mass_kg", 0.0)),
        with_camera=bool(raw.get("with_camera", False)),
        raw=raw,
    )
