"""Offline flange-frame payload exports for Desk, FCI and simulation."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from franka_twin.robot.safety import PayloadSpec


def payload_from_dict(load: dict[str, Any]) -> PayloadSpec:
    """Read an explicit calibration payload, excluding provenance metadata."""
    from franka_twin.robot.safety import PayloadSpec

    if not isinstance(load, dict):
        raise ValueError("Expected an explicit payload in calibrated_params.json")
    try:
        spec = PayloadSpec(load["mass_kg"], tuple(load["com_m"]), tuple(load["inertia_col_major"]))
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid calibration payload: {exc}") from exc
    if any(
        type(v) not in (int, float) for v in (spec.mass_kg, *spec.com_m, *spec.inertia_col_major)
    ):
        raise ValueError("Payload mass, COM and inertia must be numeric")
    # Includes positive definiteness and the principal-moment triangle inequalities.
    spec.validate()
    return spec


def export_calibrated_load(
    params_path: str | Path, output_dir: str | Path, *, tool_name: str = "calibrated_tool"
) -> dict[str, Any]:
    """Write deployment files without contacting a robot or granting approval."""
    data = json.loads(Path(params_path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Expected a calibration bundle")
    spec = payload_from_dict(data.get("payload"))
    source = data["payload"].get("inertia_source", "unknown")
    robot = data.get("robot_model", "panda")
    approved = data.get("approved", False)
    if robot not in ("panda", "fr3") or type(approved) is not bool:
        raise ValueError("Expected a known robot_model and boolean approved flag")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Invalid inertia_source")
    if not tool_name.strip() or not tool_name.isprintable():
        raise ValueError("Expected a printable, nonempty tool name")

    tensor = np.asarray(spec.inertia_col_major, dtype=float).reshape(3, 3, order="F")
    if spec.mass_kg == 0 and tensor.any():
        raise ValueError("A zero-mass payload must have zero inertia")
    note = (
        "Register the tool once. Assert m_ee == 0 before FCI set_load. "
        "For Desk registration keep m_load == 0. Verify m_total == m_ee + m_load."
    )
    desk = {
        "mass_kg": spec.mass_kg,
        "F_x_Cload_m": list(spec.com_m),
        "I_load_col_major": list(spec.inertia_col_major),
        "I_load_3x3": tensor.tolist(),
        "robot_model": robot,
        "inertia_source": source,
        "approved": approved,
        "anti_double_load_note": note,
    }

    xyz = " ".join(map(str, spec.com_m))
    mass = str(spec.mass_kg)
    # Both formats describe the tensor about the COM, aligned with flange axes.
    terms = {
        "i" + a + b: str(tensor[i, j])
        for i, a in enumerate("xyz")
        for j, b in enumerate("xyz")
        if i <= j
    }
    urdf = ET.Element("inertial")
    ET.SubElement(urdf, "origin", xyz=xyz, rpy="0 0 0")
    ET.SubElement(urdf, "mass", value=mass)
    ET.SubElement(urdf, "inertia", terms)
    body = ET.Element("body", name=tool_name)
    full = " ".join(terms[key] for key in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz"))
    # MuJoCo requires strictly positive eigenvalues when diagonalizing fullinertia.
    if spec.mass_kg == 0:
        ET.SubElement(body, "inertial", pos=xyz, mass=mass, diaginertia="0 0 0")
    else:
        ET.SubElement(body, "inertial", pos=xyz, mass=mass, fullinertia=full)

    provenance = (
        "Accepted dynamic inertia fit."
        if source == "full_dynamic"
        else "**Warning** — Treat this inertia as an approximate prior. Verify it before use."
    )
    approval = "Approved" if approved else "**Unapproved** — Obtain approval before deployment."
    summary = [
        f"# Deployment checklist for `{tool_name}` ({robot})",
        "",
        f"Inertia source `{source}` · {provenance}",
        "",
        f"Calibration status · {approval}",
        "",
        "## Desk values",
        "",
        "Use flange axes and inertia about the center of mass. "
        "See `desk_load.json` for full precision and FCI column order.",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Mass (kg) | {spec.mass_kg:.9g} |",
        f"| COM x y z (m) | {' '.join(f'{v:.9g}' for v in spec.com_m)} |",
        *(f"| {key} (kg·m²) | {float(value):.9g} |" for key, value in terms.items()),
        "",
        "## Registration",
        "",
        "- [ ] Check the tool, frame, units and calibration approval.",
        "- [ ] Choose one registration method while the robot is idle.",
        "- [ ] For Desk, keep `m_load == 0` and skip FCI registration.",
        "- [ ] For FCI, assert `m_ee == 0` before calling `robot.set_load(mass, com, inertia)`.",
        "- [ ] Verify `m_total == m_ee + m_load` and confirm it matches the tool mass.",
    ]
    summary.extend(f"- **Calibration warning** — {w}" for w in data.get("warnings", []))

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "desk_load.json").write_text(
        json.dumps(desk, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for name, root in (("tool_inertial.urdf.xml", urdf), ("tool_body.mjcf.xml", body)):
        ET.indent(root)
        (out / name).write_text(ET.tostring(root, encoding="unicode") + "\n", encoding="utf-8")
    (out / "deploy_summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return desk
