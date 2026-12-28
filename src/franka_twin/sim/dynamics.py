"""Link-side rigid-body dynamics and flange geometry in SI units."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import mujoco as mj
import mujoco_menagerie
import numpy as np

from franka_twin.robot.excite import validate_joint_trajectory
from franka_twin.robot.safety import PayloadSpec, RobotModel

PANDA_TORQUE_LIMITS = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])
FR3_TORQUE_LIMITS = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])
PANDA_ATTACHMENT_TO_FLANGE_Z_DEG = 135.0
DM4310_D435I_CAD_REF_MASS_KG = 0.776955178


def rot_z(deg: float) -> np.ndarray:
    angle = np.deg2rad(deg)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def inertia_3x3_to_mj_fullinertia(I_3x3: np.ndarray) -> tuple[float, ...]:
    """Pack a symmetric COM tensor as xx, yy, zz, xy, xz, yz."""
    mat = np.asarray(I_3x3, dtype=float)
    if mat.shape != (3, 3) or not np.allclose(mat, mat.T, atol=1e-9, rtol=0):
        raise ValueError("Expected a symmetric 3x3 inertia tensor")
    return tuple(float(mat[i, j]) for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)))


def resolve_menagerie_xml(robot_model: RobotModel) -> Path:
    if robot_model == "panda":
        return mujoco_menagerie.get("franka_emika_panda").path() / "panda_nohand.xml"
    if robot_model == "fr3":
        return mujoco_menagerie.get("franka_fr3").path() / "fr3.xml"
    raise ValueError(f"Unknown robot model {robot_model!r}")


def _rigid_body_spec(
    robot_model: RobotModel,
    payload: PayloadSpec | None,
    tool_collision_box_m: tuple[float, float, float] | None = None,
    *,
    mjcf: Path | None = None,
) -> mj.MjSpec:
    if payload is not None:
        payload.validate()
    spec = mj.MjSpec.from_file(str(mjcf or resolve_menagerie_xml(robot_model)))
    if mjcf is not None:
        if (
            robot_model != "panda"
            or len(spec.joints) != 7
            or any(j.type != mj.mjtJoint.mjJNT_HINGE or not j.name for j in spec.joints)
        ):
            raise ValueError("Panda MJCF requires seven named hinge joints, ordered J1..J7")
        if not np.allclose(spec.option.gravity, [0, 0, -9.81]):
            raise ValueError("Panda FCI requires gravity [0, 0, -9.81]")
        if spec.body("payload") is not None and payload and payload.mass_kg:
            raise ValueError("MJCF already has a payload body, cannot add a calibrated payload")
    # The home keyframes include controls for the removed position servos.
    for element in [*spec.keys, *spec.actuators]:
        spec.delete(element)
    for joint in spec.joints:
        joint.armature = joint.frictionloss = 0.0
        joint.damping[:] = 0.0
    for body in spec.bodies:
        body.gravcomp = 0.0

    link = spec.joints[-1].parent
    flange = dict(pos=[0, 0, 0.107], quat=[1, 0, 0, 0])
    if spec.site("flange") is None:
        link.add_site(name="flange", **flange)
    if mjcf is not None:
        # Resolve MJCF frames and includes before attaching a flange-relative payload.
        model = spec.compile()
        site = model.site("flange")
        if (
            model.nv != 7
            or not model.jnt_limited.all()
            or model.body_weldid[site.bodyid[0]] != model.jnt_bodyid[-1]
        ):
            raise ValueError("Expected seven limited hinges and flange fixed to J7")
        if not np.array_equal(
            model.body_weldid[model.body_parentid[model.jnt_bodyid]],
            np.r_[0, model.jnt_bodyid[:-1]],
        ):
            raise ValueError("Expected a serial J1..J7 chain")
        if payload and payload.mass_kg:
            link = spec.body(model.body(site.bodyid[0]).name)
            if link is None:
                raise ValueError("The flange body must be named to attach a payload")
            flange = dict(pos=site.pos, quat=site.quat)
    if tool_collision_box_m is not None:
        box = np.asarray(tool_collision_box_m, dtype=float)
        if box.shape != (3,) or not np.isfinite(box).all() or np.any(box <= 0):
            raise ValueError("tool_collision_box_m requires three finite positive lengths")
        tool = link.add_body(name="tool_collision", **flange)
        tool.add_geom(
            name="tool_box",
            type=mj.mjtGeom.mjGEOM_BOX,
            size=box / 2,
            pos=[0, 0, box[2] / 2],
            mass=0,
        )
        for adjacent in (link.name, link.name[:-1] + "6"):
            spec.add_exclude(bodyname1=adjacent, bodyname2=tool.name)
    if robot_model == "panda" and mjcf is None:
        # Remove the rounding of the fixed quaternion in the Menagerie XML.
        half = np.deg2rad(PANDA_ATTACHMENT_TO_FLANGE_Z_DEG) / 2
        spec.body("attachment").quat = [np.cos(half), 0, 0, np.sin(half)]
    if payload is not None and payload.mass_kg > 0:
        mat = np.asarray(payload.inertia_col_major).reshape(3, 3, order="F")
        link.add_body(
            name="payload",
            **flange,
            explicitinertial=True,
            mass=payload.mass_kg,
            ipos=payload.com_m,
            fullinertia=inertia_3x3_to_mj_fullinertia(mat),
        )
    return spec


def _central_difference(func: Callable, q: np.ndarray, eps: float) -> np.ndarray:
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be positive")
    q = _vector(q, "q")
    cols = [func(q + step) - func(q - step) for step in eps * np.eye(7)]
    return np.stack(cols, axis=-1) / (2 * eps)


def _pose(position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3] = rotation.reshape(3, 3)
    pose[:3, 3] = position
    return pose


class RigidBodyModel:
    """Unactuated arm with optional fixed tool. Each instance owns its query workspace."""

    def __init__(
        self,
        robot_model: RobotModel = "panda",
        *,
        payload: PayloadSpec | None = None,
        tool_collision_box_m: tuple[float, float, float] | None = None,
        mjcf: Path | None = None,
    ):
        self.robot_model = robot_model
        self._has_payload = bool(payload is not None and payload.mass_kg > 0)
        self.model = model = _rigid_body_spec(
            robot_model, payload, tool_collision_box_m, mjcf=mjcf
        ).compile()
        model.dof_armature[:] = model.dof_damping[:] = model.dof_frictionloss[:] = 0
        if hasattr(model, "dof_dampingpoly"):
            model.dof_dampingpoly[:] = 0
        model.body_gravcomp[:] = 0
        self.data = mj.MjData(model)
        self._flange = model.site("flange").id

    @property
    def has_payload(self) -> bool:
        return self._has_payload

    def _forward(self, q: np.ndarray, dq: np.ndarray | None = None) -> None:
        self.data.qpos[:] = q
        self.data.qvel[:] = 0 if dq is None else dq
        mj.mj_forward(self.model, self.data)

    def mass_matrix(self, q: np.ndarray) -> np.ndarray:
        self._forward(q)
        return self._mass_matrix()

    def _mass_matrix(self) -> np.ndarray:
        mass = np.empty((7, 7))
        mj.mj_fullM(self.model, self.data, mass)
        return mass

    def bias_forces(self, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        self._forward(q, dq)
        return self.data.qfrc_bias.copy()

    def gravity(self, q: np.ndarray) -> np.ndarray:
        self._forward(q)
        return self.data.qfrc_bias.copy()

    def coriolis(self, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        return self.bias_forces(q, dq) - self.gravity(q)

    def inverse_dynamics(self, q: np.ndarray, dq: np.ndarray, ddq: np.ndarray) -> np.ndarray:
        self._forward(q, dq)
        self.data.qacc[:] = ddq
        torque = np.empty(7)
        mj.mj_rne(self.model, self.data, 1, torque)
        return torque

    def kinetic_energy_grad_q(self, q: np.ndarray, dq: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        v = _vector(dq, "dq")

        def energy(x):
            return 0.5 * v @ self.mass_matrix(x) @ v

        return _central_difference(energy, q, eps)

    def flange_pose(self, q: np.ndarray) -> np.ndarray:
        self._forward(q)
        return self._flange_pose()

    def _flange_pose(self) -> np.ndarray:
        return _pose(self.data.site_xpos[self._flange], self.data.site_xmat[self._flange])

    def _step_terms(self, q, dq, ddq):
        """Read all link-side terms from a single pre-step forward pass."""
        tau = self.inverse_dynamics(q, dq, ddq)
        return tau, self._flange_pose(), self._mass_matrix(), self.data.qfrc_bias.copy()

    def attachment_pose(self, q: np.ndarray) -> np.ndarray:
        if self.robot_model == "fr3":
            return self.flange_pose(q)
        self._forward(q)
        body = self.data.body("attachment")
        return _pose(body.xpos, body.xmat)

    def flange_jacobian(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Linear and angular Jacobians at the flange origin, expressed in the base."""
        self._forward(q)
        jp, jw = np.empty((3, 7)), np.empty((3, 7))
        mj.mj_jacSite(self.model, self.data, jp, jw, self._flange)
        return jp, jw

    def gravity_jacobian(self, q: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        return _central_difference(self.gravity, q, eps)

    def payload_gravity_regressor(self, q: np.ndarray) -> np.ndarray:
        """Map [mass, mass * com_F] to the tool's gravity support torque."""
        jp, jw = self.flange_jacobian(q)
        rotation = self.data.site_xmat[self._flange].reshape(3, 3)
        wg = -self.model.opt.gravity
        return np.column_stack((jp.T @ wg, jw.T @ np.cross(rotation.T, wg).T))

    def check_self_collision(self, q: np.ndarray) -> tuple[bool, list[tuple[str, str, float]]]:
        """Return touching or penetrating arm body pairs and signed distances in m."""
        self._forward(q)
        contacts = []
        for contact in self.data.contact:
            if contact.dist <= 0:
                a, b = self.model.geom_bodyid[contact.geom]
                contacts.append(
                    (self.model.body(a).name, self.model.body(b).name, float(contact.dist))
                )
        return bool(contacts), contacts

    def check_trajectory_safety(
        self,
        q_traj,
        dq_traj=None,
        ddq_traj=None,
        *,
        stride=1,
        margin_rad=0.02,
        max_vel=None,
        max_acc=None,
    ) -> tuple[bool, list[str]]:
        """Check all kinematic limits and sample collisions, always including the endpoint."""
        if not isinstance(stride, (int, np.integer)) or stride < 1:
            return False, ["stride must be a positive integer"]
        ok, issues = validate_joint_trajectory(
            q_traj, dq_traj, model=self.robot_model, margin_rad=margin_rad, max_vel_rad_s=max_vel
        )
        if not ok:
            return False, issues
        q = np.asarray(q_traj, dtype=float)
        if ddq_traj is not None or max_acc is not None:
            try:
                acc = np.asarray(ddq_traj, dtype=float)
                if acc.shape != q.shape or not np.isfinite(acc).all():
                    return False, ["ddq_traj must be finite and match q_traj"]
                if max_acc is not None:
                    limit = _vector(max_acc, "max_acc")
                    if np.any(limit <= 0):
                        return False, ["Acceleration limits must be positive"]
                    violations = np.argwhere(np.abs(acc) > limit)
                    if len(violations):
                        i, j = violations[0]
                        return False, [f"J{j + 1} acceleration limit at sample {i}"]
            except (TypeError, ValueError) as exc:
                return False, [str(exc)]
        for i in [*range(0, len(q) - 1, stride), len(q) - 1]:
            hit, contacts = self.check_self_collision(q[i])
            if hit:
                a, b, dist = min(contacts, key=lambda pair: pair[2])
                return False, [f"Self-collision at sample {i}: {a} / {b}, dist={dist:.6g} m"]
        return True, []


def _vector(value, name: str, *, nonnegative: bool = False) -> np.ndarray:
    """Copy a seven-axis parameter, broadcasting scalar gains and coefficients."""
    vec = np.asarray(value, dtype=float)
    if vec.ndim == 0:
        vec = np.full(7, vec)
    if vec.shape != (7,) or not np.isfinite(vec).all():
        raise ValueError(f"{name} must be a finite scalar or seven-vector")
    if nonnegative and np.any(vec < 0):
        raise ValueError(f"{name} must be nonnegative")
    return vec.copy()
