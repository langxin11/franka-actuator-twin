"""Derive the Server 5 client model from the same bare MJCF used by the plant."""

from __future__ import annotations

import json
import logging
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from franka_twin.robot.runtime import CalibratedParameters
from franka_twin.robot.safety import PayloadSpec
from franka_twin.sim.plant import PlantConfig

logger = logging.getLogger(__name__)


def panda_config(
    mjcf: Path | None = None, params: Path | None = None, *, register_payload: bool = True
) -> PlantConfig:
    """Load the offline calibration export, including its replay-only settings."""
    if params is None:
        return PlantConfig(mjcf=mjcf, friction_model="M0", halt_on_violation=True)
    data = json.loads(params.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("robot_model") != "panda":
        raise ValueError("Expected a Panda calibrated_params.json")
    for warning in data.get("warnings", []):
        logger.warning("Calibration: %s", warning)
    try:
        load = data["payload"]
        payload = (
            None
            if load is None
            else PayloadSpec(
                load["mass_kg"], tuple(load["com_m"]), tuple(load["inertia_col_major"])
            )
        )
        # Runtime validation requires an explicit load even for an unloaded arm.
        bundle = CalibratedParameters(
            delay_steps=data["delay_steps"],
            payload=payload or PayloadSpec(0.0, (0.0,) * 3, (0.0,) * 9),
            joint_offset_rad=data["joint_offset_rad"],
            observable_mask=data.get("observable_mask"),
            armature=data.get("armature"),
            friction_model=data["friction_model"],
            friction_params=data["friction_params"],
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid calibration bundle: {exc}") from exc
    if not isinstance(bundle.friction_model, str) or not isinstance(bundle.friction_params, dict):
        raise ValueError("Expected a friction_model name and a friction_params object")
    offsets = bundle.joint_offset_rad
    if bundle.observable_mask is not None:
        offsets = np.where(bundle.observable_mask, offsets, 0.0)
    return PlantConfig(
        mjcf=mjcf,
        halt_on_violation=True,
        delay_steps=bundle.delay_steps,
        armature=bundle.armature,
        payload=payload,
        registered_payload=payload if register_payload else None,
        joint_offset_rad=offsets,
        friction_model=bundle.friction_model,
        friction_params=bundle.friction_params,
        bias_torque_nm=data.get("bias_torque_nm"),
        command_lpf_cutoff_hz=data.get("command_lpf_cutoff_hz"),
    )


def _xyz(v):
    return " ".join(str(float(x)) for x in v)


def _inertia(link, model, data, body, origin, rotation):
    """Combine welded bodies in the corresponding joint's local frame."""
    ids = np.flatnonzero(model.body_weldid == body)
    masses = model.body_mass[ids]
    mass = masses.sum()
    centers = (data.xipos[ids] - origin) @ rotation
    com = masses @ centers / mass
    tensor = np.zeros((3, 3))
    for i, delta in zip(ids, centers - com, strict=True):
        axes = rotation.T @ data.ximat[i].reshape(3, 3)
        tensor += (axes * model.body_inertia[i]) @ axes.T
        tensor += model.body_mass[i] * (np.eye(3) * (delta @ delta) - np.outer(delta, delta))
    inertia = ET.SubElement(link, "inertial")
    ET.SubElement(inertia, "origin", xyz=_xyz(com))
    ET.SubElement(inertia, "mass", value=str(mass))
    ET.SubElement(
        inertia,
        "inertia",
        **{
            "i" + a + b: str(tensor[i, j])
            for i, a in enumerate("xyz")
            for j, b in enumerate("xyz")
            if i <= j
        },
    )


def model_urdf(model: mj.MjModel) -> str:
    """Minimal inertial chain for franky-sim's model compiler, with local Z axes."""
    data = mj.MjData(model)
    data.qpos[:] = 0
    mj.mj_forward(model, data)
    root = ET.Element("robot", name="panda")
    ET.SubElement(root, "link", name="link0")
    prev_p, prev_r = np.zeros(3), np.eye(3)
    for i in range(8):
        link = ET.SubElement(root, "link", name=f"link{i + 1}")
        joint = ET.SubElement(
            root, "joint", name=f"j{i + 1}", type="fixed" if i == 7 else "revolute"
        )
        ET.SubElement(joint, "parent", link=f"link{i}")
        ET.SubElement(joint, "child", link=f"link{i + 1}")
        if i == 7:
            site = data.site("flange")
            p, r = site.xpos, site.xmat.reshape(3, 3)
        else:
            body = model.jnt_bodyid[i]
            p = data.xanchor[i]
            quat = np.empty(4)
            mj.mju_quatZ2Vec(quat, model.jnt_axis[i])
            r = data.xmat[body].reshape(3, 3) @ Rotation.from_quat(np.roll(quat, -1)).as_matrix()
            ET.SubElement(joint, "axis", xyz="0 0 1")
            _inertia(link, model, data, body, p, r)
        rpy = Rotation.from_matrix(prev_r.T @ r).as_euler("xyz")
        ET.SubElement(joint, "origin", xyz=_xyz(prev_r.T @ (p - prev_p)), rpy=_xyz(rpy))
        prev_p, prev_r = p, r
    return ET.tostring(root, encoding="unicode")


def build_client_library(model: mj.MjModel) -> bytes:
    from franky_sim.model_library import build_model_library

    with tempfile.TemporaryDirectory() as tmp:
        try:
            path = build_model_library(Path(tmp) / "panda.so", urdf=model_urdf(model))
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Failed to compile Panda model library: {exc.stderr}") from exc
        return path.read_bytes()
