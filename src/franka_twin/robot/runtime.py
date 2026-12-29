"""Calibrated deployment over torque-mode franky controllers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from franka_twin.robot.client import FrankaClient, RobotSnapshot
from franka_twin.robot.safety import PayloadSpec, RobotModel


def _joint_values(values: Any, name: str, *, nonnegative: bool = False) -> np.ndarray:
    data = np.asarray(values)
    if data.shape != (7,) or data.dtype.kind not in "iuf" or not np.isfinite(data).all():
        raise ValueError(f"{name} must contain seven finite numbers")
    if nonnegative and np.any(data < 0):
        raise ValueError(f"{name} must be nonnegative")
    return data.astype(np.float64)


def _json_safe(value: Any) -> Any:
    """Use JSON null for unavailable diagnostics, including nested NumPy values."""
    if isinstance(value, (np.ndarray, np.generic)):
        return _json_safe(value.tolist())
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _reject_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON constant: {value}")


@dataclass(frozen=True)
class CalibratedParameters:
    """Calibration bundle. Delay is for replay and never queues hardware commands."""

    delay_steps: int
    payload: PayloadSpec
    joint_offset_rad: np.ndarray
    friction_model: str
    friction_params: dict
    robot_model: RobotModel = "panda"
    observable_mask: np.ndarray | None = None
    armature: np.ndarray | None = None
    franky_friction_approx: dict | None = None
    approved: bool = False
    source_report: str | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.delay_steps, bool)
            or not isinstance(self.delay_steps, (int, np.integer))
            or self.delay_steps < 0
        ):
            raise ValueError("delay_steps must be a nonnegative integer")
        if self.robot_model not in ("panda", "fr3"):
            raise ValueError("Unknown robot_model")
        if type(self.approved) is not bool:
            raise ValueError("approved must be a boolean")
        if self.source_report is not None and not isinstance(self.source_report, str):
            raise ValueError("source_report must be a string or null")
        if not isinstance(self.payload, PayloadSpec):
            raise ValueError("An explicit payload is required")
        self.payload.validate()
        offset = _joint_values(self.joint_offset_rad, "joint_offset_rad")
        offset.setflags(write=False)
        object.__setattr__(self, "joint_offset_rad", offset)
        if self.observable_mask is not None:
            mask = np.array(self.observable_mask, copy=True)
            if mask.shape != (7,) or mask.dtype != np.bool_:
                raise ValueError("observable_mask must have shape (7,) and bool dtype")
            mask.setflags(write=False)
            object.__setattr__(self, "observable_mask", mask)
        if self.armature is not None:
            armature = _joint_values(self.armature, "armature", nonnegative=True)
            armature.setflags(write=False)
            object.__setattr__(self, "armature", armature)

    def to_json(self, path: str | Path) -> None:
        data = json.dumps(_json_safe(asdict(self)), allow_nan=False, ensure_ascii=False, indent=2)
        Path(path).write_text(data + "\n", encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> CalibratedParameters:
        data = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_constant)
        if not isinstance(data, dict) or not isinstance(data.get("payload"), dict):
            raise ValueError("Expected a calibration bundle with an explicit payload")
        # Discard offline diagnostics and replay-only metadata.
        data.pop("command_lpf_cutoff_hz", None)
        data.pop("armature_source", None)
        data.pop("bias_torque_nm", None)
        data.pop("warnings", None)
        payload = data.pop("payload")
        payload.pop("inertia_source", None)
        try:
            payload["com_m"] = tuple(payload["com_m"])
            payload["inertia_col_major"] = tuple(payload["inertia_col_major"])
            return cls(payload=PayloadSpec(**payload), **data)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Invalid calibration bundle: {exc}") from exc


class CalibratedFrankaRuntime:
    """Apply one calibration at a time, with explicit payload and friction opt-in."""

    def __init__(self, params: CalibratedParameters) -> None:
        self.params = params
        self._offset = params.joint_offset_rad
        if params.observable_mask is not None:
            self._offset = np.where(params.observable_mask, self._offset, 0.0)

    def correct_q(self, q_raw: np.ndarray) -> np.ndarray:
        """Map raw encoder joint angles to offset-corrected kinematic joint angles."""
        return np.asarray(q_raw, dtype=np.float64) + self._offset

    def raw_target_q(self, q_kinematic: np.ndarray) -> np.ndarray:
        """Inverse map from kinematic joint target to raw encoder coordinates."""
        return np.asarray(q_kinematic, dtype=np.float64) - self._offset

    def build_franky_friction_params(
        self,
        *,
        enabled: bool = False,
        discount: float = 0.5,
        velocity_epsilon: float = 0.03,
        allow_unapproved: bool = False,
    ) -> Any | None:
        """Apply an additional deployment discount to the exported symmetric approximation."""
        if not enabled:
            return None
        if not self.params.approved and allow_unapproved is not True:
            raise PermissionError("Friction compensation requires an approved calibration")
        if not 0 < discount <= 0.85:
            raise ValueError("discount must be in (0, 0.85]")
        if not np.isfinite(velocity_epsilon) or velocity_epsilon < 0.02:
            raise ValueError("velocity_epsilon must be finite and >= 0.02 rad/s")
        approx = self.params.franky_friction_approx
        required = {"coulomb", "viscous", "max_torque"}
        allowed = required | {"velocity_epsilon", "rmse_per_joint"}
        if not isinstance(approx, dict) or not required <= approx.keys() <= allowed:
            raise ValueError("Expected a converted symmetric franky_friction_approx")
        from franky import FrictionCompensationParams

        def discounted(key: str) -> np.ndarray:
            return discount * _joint_values(approx[key], key, nonnegative=True)

        return FrictionCompensationParams(
            coulomb=discounted("coulomb"),
            viscous=discounted("viscous"),
            max_torque=discounted("max_torque"),
            velocity_epsilon=velocity_epsilon,
        )

    def apply_payload(
        self,
        client: FrankaClient,
        *,
        load_registration: Literal["fci", "desk"] = "fci",
        require_approved: bool = True,
    ) -> RobotSnapshot:
        """Verify a Desk registration or write and verify an FCI registration while idle."""
        if require_approved is not False and not self.params.approved:
            raise PermissionError("Payload deployment requires an approved calibration")
        if client.model != self.params.robot_model:
            raise ValueError("Robot model mismatch between client and calibration")
        if load_registration not in ("fci", "desk"):
            raise ValueError("load_registration must be 'fci' or 'desk'")
        payload = self.params.payload
        payload.validate()
        before = client.read_snapshot()
        if load_registration == "desk":
            before.assert_runtime_load("desk", payload)
            return before
        before.assert_runtime_load("fci")
        return client.set_load_safe(payload)

    def rollback(
        self,
        previous: CalibratedParameters,
        client: FrankaClient,
        *,
        load_registration: Literal["fci", "desk"] = "fci",
    ) -> CalibratedFrankaRuntime:
        """Return the previous approved runtime only after verifying its payload."""
        restored = CalibratedFrankaRuntime(previous)
        restored.apply_payload(client, load_registration=load_registration)
        return restored
