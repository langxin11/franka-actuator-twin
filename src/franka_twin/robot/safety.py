"""Hardware safety limits, anti-double-load checks, and torque-only guards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

RobotModel = Literal["panda", "fr3"]

# Joint limits in radians (from Franka Robotics specifications).
FER_JOINT_LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
FER_JOINT_UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])

FR3_JOINT_LOWER = np.array([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159])
FR3_JOINT_UPPER = np.array([2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159])

# Joint velocity (rad/s) and acceleration (rad/s²) ceilings for trajectory preflight.
FER_JOINT_VEL_LIMIT = np.array([2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100])
FER_JOINT_ACC_LIMIT = np.array([15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0])
FR3_JOINT_VEL_LIMIT = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])
FR3_JOINT_ACC_LIMIT = np.full(7, 10.0)

# Conservative torque-mode identification safety defaults.
DEFAULT_JOINT_STIFFNESS = np.array([600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0])
DEFAULT_JOINT_DAMPING = np.array([50.0, 50.0, 50.0, 20.0, 20.0, 20.0, 10.0])
MAX_SAFE_PAYLOAD_KG = 3.0
ZERO_LOAD_TOL_KG = 1e-4
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

ALLOWED_TORQUE_MOTIONS = frozenset(
    {
        "JointImpedanceTracker",
        "JointImpedanceTrackingMotion",
        "CartesianImpedanceTracker",
        "CRISPTracker",
        "SimpleTorqueMotion",
        "TorqueStopMotion",
    }
)

# Forbidden franky motion classes on real Panda hardware (native position/velocity servo).
FORBIDDEN_NATIVE_MOTIONS = frozenset(
    {
        "JointMotion",
        "CartesianMotion",
        "JointWaypointMotion",
        "CartesianWaypointMotion",
        "JointVelocityMotion",
        "CartesianVelocityMotion",
    }
)


@dataclass(frozen=True)
class PayloadSpec:
    """Flange-frame (`panda_link8`) rigid-body payload parameters."""

    mass_kg: float
    com_m: tuple[float, float, float]
    inertia_col_major: tuple[float, ...]  # 9-element column-major matrix

    def validate(self) -> None:
        if (
            not np.isfinite(self.mass_kg)
            or self.mass_kg < 0.0
            or self.mass_kg > MAX_SAFE_PAYLOAD_KG
        ):
            raise ValueError(
                f"Invalid payload mass_kg={self.mass_kg}; must be in [0, {MAX_SAFE_PAYLOAD_KG}]"
            )
        com = np.asarray(self.com_m, dtype=np.float64)
        if com.shape != (3,) or not np.all(np.isfinite(com)):
            raise ValueError(f"Invalid COM vector: {self.com_m}")
        inertia = np.asarray(self.inertia_col_major, dtype=np.float64)
        if inertia.shape != (9,) or not np.all(np.isfinite(inertia)):
            raise ValueError("inertia_col_major must contain 9 finite floats")
        mat = inertia.reshape(3, 3, order="F")
        if np.max(np.abs(mat - mat.T)) > 1e-9:
            raise ValueError("Inertia tensor must be symmetric")
        if self.mass_kg > 0.0:
            if np.linalg.eigvalsh(mat).min() <= 0.0:
                raise ValueError("Inertia tensor must be positive definite for positive mass")
            second_moment = 0.5 * np.trace(mat) * np.eye(3) - mat
            if not np.isfinite(second_moment).all() or np.linalg.eigvalsh(second_moment).min() <= 0:
                raise ValueError("Principal moments must satisfy strict triangle inequalities")


def get_joint_limits(model: RobotModel = "panda") -> tuple[np.ndarray, np.ndarray]:
    if model == "panda":
        return FER_JOINT_LOWER.copy(), FER_JOINT_UPPER.copy()
    if model == "fr3":
        return FR3_JOINT_LOWER.copy(), FR3_JOINT_UPPER.copy()
    raise ValueError(f"Unknown robot model: {model!r}")


def get_kinematic_limits(model: RobotModel = "panda") -> tuple[np.ndarray, np.ndarray]:
    if model == "panda":
        return FER_JOINT_VEL_LIMIT.copy(), FER_JOINT_ACC_LIMIT.copy()
    if model == "fr3":
        return FR3_JOINT_VEL_LIMIT.copy(), FR3_JOINT_ACC_LIMIT.copy()
    raise ValueError(f"Unknown robot model: {model!r}")


def assert_bare_desk_load(
    m_ee: float, m_load: float, m_total: float, *, allow_nonzero: bool = False
) -> None:
    """Guard payload identification runs against non-zero Desk/FCI mass."""
    if not all(np.isfinite([m_ee, m_load, m_total])) or min(m_ee, m_load, m_total) < 0.0:
        raise ValueError(f"Corrupt load state: m_ee={m_ee}, m_load={m_load}, m_total={m_total}")
    if abs(m_total - (m_ee + m_load)) > ZERO_LOAD_TOL_KG:
        raise RuntimeError("Load mismatch: expected m_total = m_ee + m_load")
    if allow_nonzero:
        return
    if max(m_ee, m_load, m_total) > ZERO_LOAD_TOL_KG:
        raise RuntimeError(
            f"Refusing bare-only identification with non-zero load "
            f"(m_ee={m_ee:.4f}, m_load={m_load:.4f}, m_total={m_total:.4f} kg). "
            "Set Desk load to 0 kg or pass allow_nonzero=True explicitly."
        )


def assert_no_double_load(m_ee: float, target_mass_kg: float) -> None:
    """Prevent Franka from summing Desk `m_ee` with FCI `set_load(target_mass_kg)`."""
    if not np.isfinite([m_ee, target_mass_kg]).all() or min(m_ee, target_mass_kg) < 0:
        raise ValueError("Desk and target masses must be finite and nonnegative")
    if m_ee > ZERO_LOAD_TOL_KG:
        raise RuntimeError(
            f"Anti-double-load guard triggered: Desk m_ee={m_ee:.4f} kg is already non-zero "
            f"while attempting set_load({target_mass_kg:.4f} kg)."
        )


def assert_loopback_host(host: str) -> None:
    if host not in LOOPBACK_HOSTS:
        raise ValueError(f"Simulation requires a loopback host, got {host!r}")


def assert_load_readback_matches(
    expected: PayloadSpec,
    m_load: float,
    com_load: np.ndarray,
    inertia_load: np.ndarray,
    m_ee: float,
    m_total: float,
    *,
    mass_tol: float = 1e-4,
    com_tol: float = 1e-4,
    inertia_tol: float = 1e-5,
) -> None:
    """Check independently reported Desk, FCI and combined masses and FCI parameters."""
    expected.validate()
    tolerances = (mass_tol, com_tol, inertia_tol)
    if not np.isfinite(tolerances).all() or min(tolerances) < 0:
        raise ValueError("Readback tolerances must be finite and nonnegative")
    assert_bare_desk_load(m_ee, m_load, m_total, allow_nonzero=True)
    assert_no_double_load(m_ee, expected.mass_kg)
    if (
        m_ee > mass_tol
        or abs(m_load - expected.mass_kg) > mass_tol
        or abs(m_total - expected.mass_kg) > mass_tol
    ):
        raise RuntimeError(
            f"Payload mass readback mismatch: expected={expected.mass_kg:.6f} kg, "
            f"got m_ee={m_ee:.6f}, m_load={m_load:.6f}, m_total={m_total:.6f} kg "
            f"(tol={mass_tol:g} kg)"
        )
    com = np.asarray(com_load, dtype=float)
    inertia = np.asarray(inertia_load, dtype=float)
    if inertia.shape == (3, 3):
        inertia = inertia.ravel(order="F")
    if com.shape != (3,) or not np.allclose(com, expected.com_m, atol=com_tol, rtol=0):
        max_err = (
            float(np.max(np.abs(com - np.asarray(expected.com_m, dtype=float))))
            if com.shape == (3,)
            else float("nan")
        )
        raise RuntimeError(
            f"Payload COM readback mismatch: expected={list(expected.com_m)}, "
            f"got={com.tolist()} (max|diff|={max_err:.6g} m, tol={com_tol:g} m; "
            f"m_ee={m_ee:.6f}, m_load={m_load:.6f}, m_total={m_total:.6f} kg)"
        )
    if inertia.shape != (9,) or not np.allclose(
        inertia, expected.inertia_col_major, atol=inertia_tol, rtol=0
    ):
        max_err = (
            float(np.max(np.abs(inertia - np.asarray(expected.inertia_col_major, dtype=float))))
            if inertia.shape == (9,)
            else float("nan")
        )
        raise RuntimeError(
            f"Payload inertia readback mismatch: expected={list(expected.inertia_col_major)}, "
            f"got={inertia.tolist()} (max|diff|={max_err:.6g} kg·m², tol={inertia_tol:g} kg·m²; "
            f"m_ee={m_ee:.6f}, m_load={m_load:.6f}, m_total={m_total:.6f} kg)"
        )


def extract_active_errors(errors_obj: Any) -> list[str]:
    """franky.Errors is truthy even when every named error flag is false."""
    if isinstance(errors_obj, (list, tuple, set, frozenset)):
        return [str(error) for error in errors_obj]
    active = []
    for name in dir(errors_obj):
        if not name.startswith("_"):
            flag = getattr(errors_obj, name)
            if isinstance(flag, (bool, np.bool_)) and flag:
                active.append(name)
    return active


def affine_to_col_major_16(pose: Any) -> np.ndarray:
    """Copy a franky.Affine, homogeneous matrix or column-major vector into a v2 row."""
    data = np.asarray(getattr(pose, "matrix", pose), dtype=np.float64)
    if data.shape not in ((4, 4), (16,)) or not np.isfinite(data).all():
        raise ValueError("Expected a finite (4, 4) or (16,) pose")
    return data.flatten(order="F")


def col_major_16_to_matrix(vec: np.ndarray) -> np.ndarray:
    data = np.asarray(vec, dtype=np.float64)
    if data.shape != (16,) or not np.isfinite(data).all():
        raise ValueError("Expected a finite (16,) pose vector")
    return data.reshape(4, 4, order="F")
