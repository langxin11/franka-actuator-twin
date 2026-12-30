"""Render publication-quality maniplot IEEE & MuJoCo 3D figures from read-only archives.

Usage:
    MUJOCO_GL=egl uv run --extra gripper scripts/render_doc_figures.py \
        --outputs outputs --he-check /path/to/he_check
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Patch
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "docs/assets/figures"
JOINTS = [f"J{i}" for i in range(1, 8)]

# Fallback Okabe-Ito IEEE palette and XYZ colors matching maniplot.palettes.
_FALLBACK_IEEE_PALETTE = [
    "#005596",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#332288",
]
_FALLBACK_XYZ = {"x": "#D55E00", "y": "#009E73", "z": "#005596"}


def _try_import_maniplot() -> Any | None:
    home = Path.home()
    for candidate in (
        (home / ".agents/skills/maniplot").resolve().parent.parent,
        home / "Workspace/tools/maniplot",
        home / "maniplot",
    ):
        if (candidate / "maniplot" / "__init__.py").is_file():
            path_str = str(candidate)
            if path_str not in sys.path:
                sys.path.insert(0, path_str)
            break
    try:
        import maniplot as mplt  # type: ignore[import-not-found]

        return mplt
    except ImportError:
        return None


@contextmanager
def _ieee_style(mplt: Any | None):
    if mplt is not None:
        with mplt.style_context("ieee"):
            yield
        return
    fallback = {
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "axes.unicode_minus": False,
        "axes.facecolor": "white",
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.75,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.grid": True,
        "axes.axisbelow": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "grid.color": "#D0D5DD",
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.65,
        "lines.linewidth": 1.3,
        "lines.markersize": 4.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#D0D5DD",
        "legend.framealpha": 0.92,
        "legend.borderpad": 0.3,
        "legend.handlelength": 1.6,
    }
    with plt.rc_context(fallback):
        yield


def _palette(mplt: Any | None) -> list[str]:
    return list(mplt.get_palette("ieee")) if mplt is not None else list(_FALLBACK_IEEE_PALETTE)


def _xyz_colors(mplt: Any | None) -> dict[str, str]:
    return dict(mplt.XYZ_COLORS) if mplt is not None else dict(_FALLBACK_XYZ)


def _add_labels(mplt: Any | None, axes: np.ndarray | list[plt.Axes]) -> None:
    if mplt is not None:
        mplt.add_panel_labels(axes)
        return
    for idx, ax in enumerate(np.ravel(axes)):
        ax.set_title(f"({chr(97 + idx)}) {ax.get_title()}", loc="left", fontweight="bold")


def _save_png(fig: plt.Figure, out_path: Path, dpi: int = 300) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_path,
        dpi=dpi,
        facecolor="white",
        edgecolor="none",
        bbox_inches="tight",
        pad_inches=0.04,
    )
    plt.close(fig)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# MuJoCo EGL bright studio 3D rendering + exact pinhole projection helpers
# ---------------------------------------------------------------------------


def _apply_bright_studio_stage(spec: Any, *, floor_z: float = 0.0) -> None:
    """Restyle the preview stage to a crisp light-gray studio matching white IEEE figures."""
    import mujoco as mj

    for tex in list(spec.textures):
        if tex.name in ("preview_skybox", "preview_ground_tex"):
            spec.delete(tex)
    for mat in list(spec.materials):
        if mat.name == "preview_ground_mat":
            spec.delete(mat)
    for geom in list(spec.worldbody.geoms):
        if geom.name == "preview_table":
            spec.delete(geom)
    for light in list(spec.worldbody.lights):
        if light.name in ("preview_top_light", "preview_dir_light"):
            spec.delete(light)

    spec.visual.headlight.diffuse = [0.24, 0.24, 0.26]
    spec.visual.headlight.ambient = [0.26, 0.27, 0.29]
    spec.visual.headlight.specular = [0.08, 0.08, 0.08]
    spec.visual.rgba.haze = [0.94, 0.96, 0.98, 1.0]
    spec.visual.map.znear = 0.01
    spec.visual.map.zfar = 20.0
    spec.visual.global_.offwidth = 1600
    spec.visual.global_.offheight = 1200

    spec.add_texture(
        name="studio_skybox",
        type=mj.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.96, 0.97, 0.99],
        rgb2=[0.88, 0.90, 0.94],
        width=256,
        height=1024,
    )
    spec.add_texture(
        name="studio_floor_tex",
        type=mj.mjtTexture.mjTEXTURE_2D,
        builtin=mj.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.91, 0.93, 0.96],
        rgb2=[0.85, 0.88, 0.92],
        mark=mj.mjtMark.mjMARK_EDGE,
        markrgb=[0.76, 0.80, 0.85],
        width=256,
        height=256,
    )
    mat = spec.add_material(
        name="studio_floor_mat",
        texrepeat=[4.0, 4.0],
        texuniform=True,
        reflectance=0.05,
    )
    mat.textures[int(mj.mjtTextureRole.mjTEXROLE_RGB)] = "studio_floor_tex"
    spec.worldbody.add_geom(
        name="studio_floor",
        type=mj.mjtGeom.mjGEOM_PLANE,
        pos=[0.0, 0.0, float(floor_z)],
        size=[0.0, 0.0, 0.05],
        material=mat.name,
        contype=0,
        conaffinity=0,
    )
    if floor_z < -0.002:
        # Subtle anodized base riser connecting Panda base (z=0) to optical breadboard
        h_riser = abs(float(floor_z))
        spec.worldbody.add_geom(
            name="studio_base_riser",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.5 * float(floor_z)],
            size=[0.115, 0.5 * h_riser, 0.0],
            rgba=[0.42, 0.45, 0.49, 1.0],
            contype=0,
            conaffinity=0,
            mass=0.0,
        )
    spec.worldbody.add_light(
        name="studio_key",
        pos=[1.4, -1.2, 2.2],
        dir=[-0.5, 0.45, -0.75],
        diffuse=[0.62, 0.62, 0.60],
        specular=[0.22, 0.22, 0.22],
        type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,
        castshadow=True,
    )
    spec.worldbody.add_light(
        name="studio_fill",
        pos=[-1.2, 1.4, 1.6],
        dir=[0.5, -0.5, -0.6],
        diffuse=[0.24, 0.26, 0.30],
        specular=[0.04, 0.04, 0.04],
        type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,
        castshadow=False,
    )


def _camera_matrices(
    model: Any,
    lookat: np.ndarray,
    distance: float,
    azimuth_deg: float,
    elevation_deg: float,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (cam_pos, R_world_to_cam_gl, fy_px) matching MuJoCo's free MjvCamera."""
    az = np.deg2rad(azimuth_deg)
    el = np.deg2rad(elevation_deg)
    # MuJoCo MjvCamera forward direction from camera toward lookat:
    forward = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    cam_pos = np.asarray(lookat, dtype=float) - distance * forward
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)
    # Image coordinates: u right, v down, z forward (depth > 0)
    r_w2c = np.vstack([right, -up, forward])
    fovy = np.deg2rad(float(model.vis.global_.fovy))
    fy = 0.5 * height / np.tan(0.5 * fovy)
    return cam_pos, r_w2c, fy


def _project_point(
    pt_world: np.ndarray,
    cam_pos: np.ndarray,
    r_w2c: np.ndarray,
    fy: float,
    width: int,
    height: int,
) -> np.ndarray:
    rel = r_w2c @ (np.asarray(pt_world, dtype=float) - cam_pos)
    u = 0.5 * width + fy * rel[0] / rel[2]
    v = 0.5 * height + fy * rel[1] / rel[2]
    return np.array([u, v])


def _render_mujoco_view(
    model: Any,
    data: Any,
    *,
    lookat: np.ndarray,
    distance: float,
    azimuth: float,
    elevation: float,
    width: int = 1100,
    height: int = 860,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, float]]:
    import mujoco as mj

    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation

    renderer = mj.Renderer(model, height=height, width=width)
    try:
        renderer.update_scene(data, camera=cam)
        rgb = renderer.render().copy()
    finally:
        renderer.close()
    proj = _camera_matrices(model, lookat, distance, azimuth, elevation, width, height)
    return rgb, proj


def _draw_triad(
    ax: plt.Axes,
    origin_w: np.ndarray,
    rot_w: np.ndarray,
    length_m: float,
    proj: tuple[np.ndarray, np.ndarray, float],
    width: int,
    height: int,
    xyz_colors: dict[str, str],
    lw: float = 1.6,
    label_axes: bool = False,
) -> np.ndarray:
    o_px = _project_point(origin_w, *proj, width, height)
    for idx, axis_name in enumerate(("x", "y", "z")):
        tip_w = origin_w + rot_w[:, idx] * length_m
        t_px = _project_point(tip_w, *proj, width, height)
        ax.annotate(
            "",
            xy=(t_px[0], t_px[1]),
            xytext=(o_px[0], o_px[1]),
            arrowprops={
                "arrowstyle": "-|>,head_length=0.35,head_width=0.22",
                "color": xyz_colors[axis_name],
                "lw": lw,
                "shrinkA": 0,
                "shrinkB": 0,
            },
            zorder=8,
        )
        if label_axes:
            d = t_px - o_px
            norm = max(float(np.linalg.norm(d)), 1.0)
            p_lbl = t_px + d / norm * 10.0
            ax.text(
                p_lbl[0],
                p_lbl[1],
                axis_name,
                color=xyz_colors[axis_name],
                fontsize=6.8,
                fontweight="bold",
                ha="center",
                va="center",
                zorder=9,
            )
    ax.plot(o_px[0], o_px[1], "o", color="#111111", markersize=2.6, zorder=9)
    return o_px


# ---------------------------------------------------------------------------
# Part 1: 4 Principle + MuJoCo EGL 3D Figures
# ---------------------------------------------------------------------------


def render_fig0_panda_twin_frames(outputs: Path, dest: Path, mplt: Any | None) -> Path:
    import mujoco as mj

    from franka_twin.core.profile import load_profile
    from franka_twin.sim.preview import build_preview_scene

    prof = load_profile(ROOT / "configs/dm4310_d435i.yaml")
    spec, tool_qpos, mode = build_preview_scene(prof)
    if mode != "gripper":
        raise RuntimeError(f"Expected real gripper MJCF mode='gripper', got {mode!r}")
    _apply_bright_studio_stage(spec)
    model = spec.compile()
    data = mj.MjData(model)
    data.qpos[:] = model.qpos0
    for jname, val in tool_qpos.items():
        jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, jname)
        data.qpos[model.jnt_qposadr[jid]] = val
    data.qpos[:7] = prof.ready_rad
    mj.mj_forward(model, data)

    cal_paired = _read_json(outputs / "real_final_paired_cal/calibration_report.json")
    com_flange = np.asarray(cal_paired["payload"]["com_flange_m"], dtype=float)
    mass_kg = float(cal_paired["payload"]["mass_kg"])

    # Exact world poses of key frames
    flange_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, "flange")
    attach_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, "attachment_site")
    cam_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, "tool/cam_d435i_color_optical_frame")
    tcp_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, "tool/tcp")

    p_flange = data.site_xpos[flange_id].copy()
    r_flange = data.site_xmat[flange_id].reshape(3, 3).copy()
    p_attach = data.site_xpos[attach_id].copy()
    r_attach = data.site_xmat[attach_id].reshape(3, 3).copy()
    p_cam = data.site_xpos[cam_id].copy()
    r_cam = data.site_xmat[cam_id].reshape(3, 3).copy()
    p_tcp = data.site_xpos[tcp_id].copy()
    p_com_w = p_flange + r_flange @ com_flange

    w, h = 1040, 820
    rgb_full, proj_full = _render_mujoco_view(
        model,
        data,
        lookat=np.array([0.21, 0.02, 0.40]),
        distance=1.34,
        azimuth=135.0,
        elevation=-16.0,
        width=w,
        height=h,
    )
    rgb_zoom, proj_zoom = _render_mujoco_view(
        model,
        data,
        lookat=0.5 * (p_flange + p_tcp) + np.array([0.0, 0.012, 0.005]),
        distance=0.47,
        azimuth=128.0,
        elevation=-16.0,
        width=w,
        height=h,
    )

    xyz = _xyz_colors(mplt)
    colors = _palette(mplt)

    with _ieee_style(mplt):
        fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.95), constrained_layout=True)

        # (a) Full Panda + DM4310 + D435i digital twin
        ax = axes[0]
        ax.imshow(rgb_full)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("Panda + DM4310 + D435i Digital Twin")

        _draw_triad(ax, np.zeros(3), np.eye(3), 0.14, proj_full, w, h, xyz, lw=1.4, label_axes=True)
        b_px = _project_point(np.zeros(3), *proj_full, w, h)
        ax.annotate(
            r"Base $\{B\}$",
            xy=(b_px[0], b_px[1]),
            xytext=(b_px[0] + 70, b_px[1] + 52),
            fontsize=7.2,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#888888", "alpha": 0.93},
            arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 0.8},
        )

        # Annotate selected joints cleanly (non-overlapping outer positions)
        joint_offsets = {
            "link1": ("J1", (-105, -18)),
            "link2": ("J2", (75, 22)),
            "link4": ("J4", (-105, -45)),
            "link6": ("J6", (22, -92)),
        }
        for body_name, (lbl, (dx, dy)) in joint_offsets.items():
            bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body_name)
            j_px = _project_point(data.xpos[bid], *proj_full, w, h)
            ax.plot(j_px[0], j_px[1], "o", color=colors[0], markersize=3.2, zorder=8)
            ax.annotate(
                lbl,
                xy=(j_px[0], j_px[1]),
                xytext=(j_px[0] + dx, j_px[1] + dy),
                fontsize=7.0,
                fontweight="bold",
                color=colors[0],
                bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": colors[0], "alpha": 0.92},
                arrowprops={"arrowstyle": "->", "color": colors[0], "lw": 0.8},
            )

        f_px = _project_point(p_flange, *proj_full, w, h)
        ax.plot(f_px[0], f_px[1], "s", color=colors[1], markersize=3.6, zorder=8)
        ax.annotate(
            r"Flange $\{F\}$ + Tool",
            xy=(f_px[0], f_px[1]),
            xytext=(695, 275),
            fontsize=7.1,
            fontweight="bold",
            color=colors[1],
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": colors[1], "alpha": 0.93},
            arrowprops={"arrowstyle": "->", "color": colors[1], "lw": 0.85},
        )
        ax.text(
            0.02,
            0.03,
            "Ready pose · MuJoCo MJCF (1 kHz direct torque)",
            transform=ax.transAxes,
            fontsize=6.5,
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#D0D5DD", "alpha": 0.90},
        )

        # (b) End-effector coordinate frames & identified payload CoM
        ax = axes[1]
        ax.imshow(rgb_zoom)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(r"End-Effector Frames, $+135^\circ$ Offset & CoM")

        f_zpx = _draw_triad(
            ax, p_flange, r_flange, 0.055, proj_zoom, w, h, xyz, lw=1.6, label_axes=True
        )
        a_zpx = _draw_triad(ax, p_attach, r_attach, 0.042, proj_zoom, w, h, xyz, lw=1.15)
        c_zpx = _draw_triad(ax, p_cam, r_cam, 0.048, proj_zoom, w, h, xyz, lw=1.5)
        com_px = _project_point(p_com_w, *proj_zoom, w, h)
        ax.plot(
            com_px[0],
            com_px[1],
            "*",
            color=colors[4],
            markeredgecolor="#222222",
            markeredgewidth=0.6,
            markersize=9.5,
            zorder=10,
        )
        # Extrinsic vector arrow from Flange to Camera
        ax.annotate(
            "",
            xy=(c_zpx[0], c_zpx[1]),
            xytext=(f_zpx[0], f_zpx[1]),
            arrowprops={
                "arrowstyle": "-|>,head_length=0.4,head_width=0.25",
                "color": colors[3],
                "lw": 1.35,
                "ls": "--",
            },
            zorder=9,
        )

        ax.annotate(
            r"Flange $\{F\}$ (panda_link8)",
            xy=(f_zpx[0], f_zpx[1]),
            xytext=(42, 90),
            fontsize=6.8,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#444444", "alpha": 0.94},
            arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 0.8},
        )
        ax.annotate(
            r"attachment ($+135^\circ$ Z)",
            xy=(a_zpx[0], a_zpx[1]),
            xytext=(635, 108),
            fontsize=6.7,
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": colors[0], "alpha": 0.94},
            arrowprops={"arrowstyle": "->", "color": colors[0], "lw": 0.8},
        )
        ax.annotate(
            r"D435i $\{C\}$ ($^{F}T_C$)",
            xy=(c_zpx[0], c_zpx[1]),
            xytext=(665, 575),
            fontsize=6.8,
            fontweight="bold",
            color=colors[3],
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": colors[3], "alpha": 0.94},
            arrowprops={"arrowstyle": "->", "color": colors[3], "lw": 0.85},
        )
        ax.annotate(
            rf"Paired CoM ($m={mass_kg:.3f}$ kg)"
            "\n"
            rf"$(+4.04,\,-7.71,\,+43.84)$ mm",
            xy=(com_px[0], com_px[1]),
            xytext=(48, 635),
            fontsize=6.6,
            bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": colors[4], "alpha": 0.95},
            arrowprops={"arrowstyle": "->", "color": "#9a6700", "lw": 0.9},
        )
        ax.text(
            0.98,
            0.03,
            "Axes: X (red), Y (green), Z (blue)",
            transform=ax.transAxes,
            ha="right",
            fontsize=6.3,
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#D0D5DD", "alpha": 0.90},
        )

        _add_labels(mplt, axes)
        out = dest / "fig0_panda_twin_frames.png"
        _save_png(fig, out)
        return out


def render_fig_m1_latency_principle(outputs: Path, dest: Path, mplt: Any | None) -> Path:
    from franka_twin.core.run import load_run

    cal = _read_json(outputs / "real_final_bare_cal/calibration_report.json")
    per_run = cal["latency"]["steps_multi"]["per_run"]
    # Pick real delay=3 step on J4 negative for clean physical intuition
    run_key = "step_j4_neg"
    info = per_run[run_key]
    j = int(info["joint_index"])
    edge = int(info["edge_index"])
    onset = int(info["onset_index"])
    delay_steps = int(info["delay_steps"])

    run = load_run(outputs / "real_bare_session/steps" / run_key)
    t_ms = (run.arrays["t_robot_ms"] - run.arrays["t_robot_ms"][edge]).astype(float)
    tau_cmd = run.arrays["tau_cmd"][:, j]
    tau_jd = run.arrays["tau_J_d"][:, j]
    dq = run.arrays["dq"][:, j]

    # Exact 100 Hz causal IIR prediction starting from tau_jd at edge
    alpha = 2.0 * np.pi * 100.0 * 0.001 / (1.0 + 2.0 * np.pi * 100.0 * 0.001)
    tau_lpf = np.empty_like(tau_jd)
    tau_lpf[0] = tau_jd[0]
    for k in range(1, len(tau_cmd)):
        tau_lpf[k] = tau_lpf[k - 1] + alpha * (tau_cmd[k - 1] - tau_lpf[k - 1])

    # Baseline noise band on dq before edge
    base = dq[max(0, edge - 200) : edge]
    med = float(np.median(base))
    mad = float(np.median(np.abs(base - med)))
    sigma_mad = 1.4826 * mad
    thr = max(3.0 * sigma_mad, 1e-4)

    colors = _palette(mplt)
    with _ieee_style(mplt):
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.50), constrained_layout=True)

        # (a) 1 kHz torque command edge & 100 Hz LPF readback
        ax = axes[0]
        win = (t_ms >= -4.0) & (t_ms <= 12.0)
        ax.step(
            t_ms[win],
            tau_cmd[win],
            where="post",
            color=colors[0],
            linewidth=1.35,
            label=r"Command $\tau_{\mathrm{cmd}}$",
        )
        ax.plot(
            t_ms[win],
            tau_jd[win],
            "o",
            color=colors[1],
            markersize=3.2,
            label=r"Measured $\tau_{J,d}$",
        )
        ax.plot(
            t_ms[win],
            tau_lpf[win],
            "-",
            color=colors[2],
            linewidth=1.1,
            label=rf"100 Hz LPF ($\alpha={alpha:.3f}$)",
        )
        ax.axvline(0.0, color="#444444", linestyle=":", linewidth=0.9)
        ax.axvline(1.0, color=colors[1], linestyle="--", linewidth=0.85, alpha=0.8)
        ax.annotate(
            r"$k_u\!+\!1$ first LPF response",
            xy=(1.0, tau_jd[edge + 1]),
            xytext=(3.2, float(tau_cmd[edge - 1]) - 0.55),
            fontsize=6.3,
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#D0D5DD", "alpha": 0.92},
            arrowprops={"arrowstyle": "->", "color": colors[1], "lw": 0.75},
        )
        ax.set_xlabel(r"Robot time from $k_u$ (ms)")
        ax.set_ylabel(r"J4 torque (N$\cdot$m)")
        ax.set_title("100 Hz LPF Edge (Real J4)")
        ax.legend(loc="lower left", fontsize=6.1)

        # (b) Velocity onset & L + 1 causal timing
        ax = axes[1]
        win_v = (t_ms >= -5.0) & (t_ms <= 12.0)
        dq_mrad = dq[win_v] * 1000.0
        ax.plot(
            t_ms[win_v],
            dq_mrad,
            "o-",
            color=colors[0],
            markersize=2.8,
            linewidth=1.15,
            label=r"Measured $\dot{q}_4$",
        )
        ax.axhspan(
            (med - thr) * 1000.0,
            (med + thr) * 1000.0,
            color=colors[4],
            alpha=0.25,
            label=r"$\pm 3\sigma_{\mathrm{MAD}}$",
        )
        dt_onset = float(t_ms[onset])
        ax.axvline(0.0, color="#444444", linestyle=":", linewidth=0.95, label=r"$k_u$ (cmd)")
        ax.axvline(
            dt_onset,
            color=colors[2],
            linestyle="--",
            linewidth=1.0,
            label=rf"$k_v$ ($\hat{{L}}={delay_steps}$)",
        )
        y_min = float(np.min(dq_mrad))
        y_ann = 0.52 * y_min
        ax.annotate(
            "",
            xy=(dt_onset, y_ann),
            xytext=(0.0, y_ann),
            arrowprops={"arrowstyle": "<->", "color": "#222222", "lw": 0.9},
        )
        ax.text(
            0.5 * dt_onset,
            y_ann + 0.14 * abs(y_min),
            rf"$k_v - k_u = \hat{{L}}+1 = {int(round(dt_onset))}$",
            ha="center",
            va="bottom",
            fontsize=6.3,
            bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": "#D0D5DD", "alpha": 0.94},
        )
        ax.set_xlabel(r"Robot time from $k_u$ (ms)")
        ax.set_ylabel(r"Velocity $\dot{q}_4$ (mrad/s)")
        ax.set_title("Causal Onset Detection")
        ax.legend(loc="lower left", fontsize=6.0)

        # (c) Real 14-step (7-joint +/-) delay distribution
        ax = axes[2]
        x = np.arange(7)
        pos_d = [int(per_run[f"step_j{i + 1}_pos"]["delay_steps"]) for i in range(7)]
        neg_d = [int(per_run[f"step_j{i + 1}_neg"]["delay_steps"]) for i in range(7)]
        w = 0.35
        ax.bar(
            x - w / 2,
            pos_d,
            width=w,
            color=colors[0],
            edgecolor="#222222",
            linewidth=0.55,
            label="Positive step",
        )
        ax.bar(
            x + w / 2,
            neg_d,
            width=w,
            color=colors[1],
            edgecolor="#222222",
            linewidth=0.55,
            label="Negative step",
        )
        ax.axhline(3.0, color=colors[2], linestyle="--", linewidth=1.0, label="Selected $L=3$")
        ax.axhline(6.5, color="#555555", linestyle=":", linewidth=0.9, label="Median 6.5")
        ax.set_xticks(x, JOINTS)
        ax.set_yticks(range(0, 13, 2))
        ax.set_ylim(0, 12.8)
        ax.set_ylabel(r"Estimated $\hat{L}$ (ticks)")
        ax.set_title("Bare 14/14 Valid Steps")
        ax.legend(loc="upper right", fontsize=5.9, ncol=1)

        _add_labels(mplt, axes)
        out = dest / "fig_m1_latency_principle.png"
        _save_png(fig, out)
        return out


def render_fig_m2_friction_payload_principle(outputs: Path, dest: Path, mplt: Any | None) -> Path:
    from franka_twin.core.run import load_run
    from franka_twin.ident.friction import FrictionFitResult, _magnitudes
    from franka_twin.ident.payload import extract_dwell_observations, pair_bare_and_loaded_dwells

    colors = _palette(mplt)
    j = 3  # J4 representative joint

    # Panel (a): real fitted friction models M1..M5 + franky discount envelope
    speeds = np.linspace(0.005, 1.2, 240)
    v_full = np.concatenate([-speeds[::-1], speeds])
    models: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in ("M1", "M2", "M3", "M4", "M5"):
        res = FrictionFitResult.load(outputs / f"real_final_bare_cal/friction_models/{name}.json")
        mags = _magnitudes(res, j, speeds)
        if name == "M3":
            neg_mag, pos_mag = mags[0], mags[1]
            models[name] = (np.concatenate([-neg_mag[::-1], pos_mag]), np.zeros_like(v_full))
        elif name == "M5":
            arr = np.asarray(mags, dtype=float)
            mean_m = np.mean(arr, axis=0)
            lo_m = np.min(arr, axis=0)
            hi_m = np.max(arr, axis=0)
            models[name] = (
                np.concatenate([-mean_m[::-1], mean_m]),
                np.vstack(
                    [np.concatenate([-hi_m[::-1], lo_m]), np.concatenate([-lo_m[::-1], hi_m])]
                ),
            )
        else:
            mag = mags[0]
            models[name] = (np.concatenate([-mag[::-1], mag]), np.zeros_like(v_full))

    params = _read_json(outputs / "real_final_bare_cal/calibrated_params.json")
    ff = params["franky_friction_approx"]
    fc_f = float(ff["coulomb"][j])
    fv_f = float(ff["viscous"][j])
    tmax_f = float(ff["max_torque"][j])
    eps_f = float(ff["velocity_epsilon"])
    tau_franky_05 = 0.5 * np.clip(fc_f * np.tanh(v_full / eps_f) + fv_f * v_full, -tmax_f, tmax_f)

    # Panel (b): real bidirectional paired-dwell friction cancellation on J2 (strong gravity)
    bare_obs = extract_dwell_observations(
        load_run(outputs / "real_bare_session/bare_dwells"), allow_packet_drops=True
    )
    load_obs = extract_dwell_observations(
        load_run(outputs / "real_loaded_055/loaded_dwells"), allow_packet_drops=True
    )
    paired = pair_bare_and_loaded_dwells(bare_obs, load_obs)
    j_dw = 3  # J4 shows large gravity shift + clear Coulomb hysteresis
    pose_idx = np.arange(1, len(paired) + 1)
    # Differences: loaded_pos - bare_pos, loaded_neg - bare_neg, and bidirectional midpoint
    # Better yet: show loaded (tau_+, tau_-) and bare (tau_+, tau_-) relative to bare midpoint,
    # so Coulomb hysteresis band AND payload gravity shift Delta g(q) appear clearly on one axis!
    bare_mid = np.array(
        [0.5 * (p.bare[0].tau_J_mean[j_dw] + p.bare[1].tau_J_mean[j_dw]) for p in paired]
    )
    bare_pos_rel = np.array([p.bare[0].tau_J_mean[j_dw] for p in paired]) - bare_mid
    bare_neg_rel = np.array([p.bare[1].tau_J_mean[j_dw] for p in paired]) - bare_mid
    load_pos_rel = np.array([p.loaded[0].tau_J_mean[j_dw] for p in paired]) - bare_mid
    load_neg_rel = np.array([p.loaded[1].tau_J_mean[j_dw] for p in paired]) - bare_mid
    delta_g = 0.5 * (load_pos_rel + load_neg_rel)

    with _ieee_style(mplt):
        fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.75), constrained_layout=True)

        # (a) Fitted friction curves M1-M5 + safe discount envelope
        ax = axes[0]
        ax.axvspan(
            -0.03,
            0.03,
            color="#E2E8F0",
            alpha=0.75,
            zorder=1,
            label=r"Stiction $|\dot{q}|<\varepsilon_v$",
        )
        ax.plot(
            v_full,
            models["M2"][0],
            "-",
            color=colors[0],
            lw=1.65,
            label="M2 (selected, poly)",
            zorder=5,
        )
        ax.plot(
            v_full,
            models["M3"][0],
            "--",
            color=colors[1],
            lw=1.15,
            label="M3 (asymmetric)",
            zorder=4,
        )
        ax.plot(
            v_full, models["M4"][0], "-.", color=colors[3], lw=1.15, label="M4 (Stribeck)", zorder=4
        )
        m5_mean, m5_band = models["M5"]
        ax.fill_between(v_full, m5_band[0], m5_band[1], color=colors[2], alpha=0.18, zorder=2)
        ax.plot(
            v_full, m5_mean, ":", color=colors[2], lw=1.25, label="M5 (MLP mean/range)", zorder=4
        )
        ax.plot(
            v_full,
            tau_franky_05,
            "--",
            color="#222222",
            lw=1.1,
            label=r"Runtime $0.5\times\tanh$ comp.",
            zorder=5,
        )
        ax.axhline(0.0, color="#666666", lw=0.6)
        ax.axvline(0.0, color="#666666", lw=0.6)
        ax.set_xlim(-1.2, 1.2)
        ax.set_xlabel(r"Joint velocity $\dot{q}_4$ (rad/s)")
        ax.set_ylabel(r"Friction torque $\tau_{f,4}$ (N$\cdot$m)")
        ax.set_title("Fitted Friction Curves (Real Bare J4)")
        ax.legend(loc="upper left", fontsize=6.0)

        # (b) Bidirectional paired-dwell friction cancellation
        ax = axes[1]
        ax.axvspan(8.5, 11.5, color="#FEF3C7", alpha=0.55, zorder=1)
        ax.axvline(8.5, color="#888888", linestyle=":", linewidth=0.85)
        # Vertical hysteresis segments for bare and loaded
        for i in range(len(paired)):
            ax.plot(
                [pose_idx[i] - 0.14, pose_idx[i] - 0.14],
                [bare_neg_rel[i], bare_pos_rel[i]],
                color="#64748B",
                lw=1.0,
                alpha=0.75,
                zorder=2,
            )
            ax.plot(
                [pose_idx[i] + 0.14, pose_idx[i] + 0.14],
                [load_neg_rel[i], load_pos_rel[i]],
                color=colors[0],
                lw=1.1,
                alpha=0.85,
                zorder=2,
            )
        ax.scatter(
            pose_idx - 0.14,
            bare_pos_rel,
            marker="^",
            s=16,
            color="#64748B",
            zorder=3,
            label=r"Bare $\tau_+ / \tau_-$",
        )
        ax.scatter(pose_idx - 0.14, bare_neg_rel, marker="v", s=16, color="#64748B", zorder=3)
        ax.scatter(
            pose_idx + 0.14,
            load_pos_rel,
            marker="^",
            s=18,
            color=colors[0],
            zorder=4,
            label=r"Loaded $\tau_+ / \tau_-$",
        )
        ax.scatter(pose_idx + 0.14, load_neg_rel, marker="v", s=18, color=colors[0], zorder=4)
        ax.plot(
            pose_idx + 0.14,
            delta_g,
            "o-",
            color=colors[1],
            markersize=3.6,
            lw=1.2,
            zorder=5,
            label=r"Midpoint $\Delta g_4(q)$",
        )
        ax.axhline(0.0, color="#444444", lw=0.65, ls="--")
        ax.set_xticks(pose_idx, [f"P{i}" for i in pose_idx])
        ax.set_ylim(-0.75, 4.90)
        ax.set_xlabel("Paired dwell pose (8 train | 3 held-out)")
        ax.set_ylabel(r"Torque rel. bare midpoint (N$\cdot$m)")
        ax.set_title("Bidirectional Dwell Friction Cancellation (J4)")
        ax.text(
            10.0,
            1.65,
            "Held-out (3 poses)\nRMS = 0.050 N·m",
            ha="center",
            va="center",
            fontsize=6.0,
            color="#92400E",
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.18", "fc": "#FFFBEB", "ec": "#D97706", "alpha": 0.92},
        )
        ax.legend(loc="center left", bbox_to_anchor=(0.015, 0.42), fontsize=6.0)

        _add_labels(mplt, axes)
        out = dest / "fig_m2_friction_payload_principle.png"
        _save_png(fig, out)
        return out


def render_fig_m3_handeye_chain_principle(outputs: Path, dest: Path, mplt: Any | None) -> Path:
    import mujoco as mj

    from franka_twin.core.profile import load_profile
    from franka_twin.handeye.capture import build_board_object_points, load_handeye_session
    from franka_twin.handeye.solve import solve_pnp_board
    from franka_twin.sim.dynamics import RigidBodyModel
    from franka_twin.sim.preview import add_visual_board_to_spec, build_preview_scene

    prof = load_profile(ROOT / "configs/dm4310_d435i.yaml")
    sess = load_handeye_session(outputs / "real_handeye_final")
    he_res = _read_json(outputs / "real_handeye_final_solve/handeye_result.json")
    X_fc = np.asarray(he_res["X_flange_to_cam"], dtype=float)
    dq = np.asarray(he_res["joint_offset"]["delta_q_rad"], dtype=float)

    rb = RigidBodyModel("panda")
    f0 = sess.frames[0]
    q_pose = f0.q_raw + dq
    T_bf = rb.flange_pose(q_pose)
    obj_pts = build_board_object_points(sess.board)
    T_cb = solve_pnp_board(obj_pts[f0.corner_ids], f0.image_points_px, sess.intrinsics)
    T_bb = T_bf @ X_fc @ T_cb
    center_in_board = np.array(
        [
            0.5 * (obj_pts[:, 0].min() + obj_pts[:, 0].max()),
            0.5 * (obj_pts[:, 1].min() + obj_pts[:, 1].max()),
            0.0,
            1.0,
        ]
    )
    T_bb_center = T_bb.copy()
    T_bb_center[:3, 3] = (T_bb @ center_in_board)[:3]

    spec, tool_qpos, mode = build_preview_scene(prof)
    if mode != "gripper":
        raise RuntimeError(f"Expected gripper mode, got {mode!r}")
    # Optical breadboard sits ~22 mm below Panda base z=0; place studio floor just below the ChArUco board
    _apply_bright_studio_stage(spec, floor_z=float(T_bb_center[2, 3]) - 0.003)
    spec = add_visual_board_to_spec(
        spec,
        squares_x=sess.board.squares_x,
        squares_y=sess.board.squares_y,
        square_length_m=sess.board.square_length_m,
        T_base_board=T_bb_center,
    )
    model = spec.compile()
    data = mj.MjData(model)
    data.qpos[:] = model.qpos0
    for jname, val in tool_qpos.items():
        jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, jname)
        data.qpos[model.jnt_qposadr[jid]] = val
    data.qpos[:7] = q_pose
    mj.mj_forward(model, data)

    flange_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, "flange")
    cam_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, "tool/cam_d435i_color_optical_frame")
    p_base = np.array([0.0, 0.0, 0.05])
    p_flange = data.site_xpos[flange_id].copy()
    p_cam = data.site_xpos[cam_id].copy()
    p_board = T_bb_center[:3, 3].copy()

    w, h = 1040, 820
    lookat = 0.5 * (p_base + p_board) + np.array([0.03, 0.0, 0.21])
    rgb, proj = _render_mujoco_view(
        model,
        data,
        lookat=lookat,
        distance=1.28,
        azimuth=124.0,
        elevation=-28.0,
        width=w,
        height=h,
    )

    colors = _palette(mplt)
    xyz = _xyz_colors(mplt)
    sv = np.asarray(he_res["observability"]["singular_values_px_per_rad"], dtype=float)
    cond = float(he_res["observability"]["condition_number"])

    with _ieee_style(mplt):
        fig, axes = plt.subplots(
            1,
            2,
            figsize=(7.16, 2.85),
            gridspec_kw={"width_ratios": [1.32, 1.0]},
            constrained_layout=True,
        )

        # (a) 3D closed kinematic chain + J1/J7 nullspace schematic
        ax = axes[0]
        ax.imshow(rgb)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(r"Eye-in-Hand Chain $P_i(\delta q)\,X\,Z_i = Y_s$")

        b_px = _project_point(p_base, *proj, w, h)
        f_px = _project_point(p_flange, *proj, w, h)
        c_px = _project_point(p_cam, *proj, w, h)
        bd_px = _project_point(p_board, *proj, w, h)
        _draw_triad(ax, p_board, T_bb_center[:3, :3], 0.085, proj, w, h, xyz, lw=1.25)

        # Closed-loop kinematic chain arrows
        def curved_arrow(p0, p1, color, rad, label, lpos):
            arr = FancyArrowPatch(
                (p0[0], p0[1]),
                (p1[0], p1[1]),
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-|>,head_length=4.5,head_width=2.8",
                color=color,
                lw=1.55,
                zorder=9,
            )
            ax.add_patch(arr)
            ax.text(
                lpos[0],
                lpos[1],
                label,
                color=color,
                fontsize=7.0,
                fontweight="bold",
                ha="center",
                va="center",
                bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": color, "alpha": 0.94},
                zorder=10,
            )

        curved_arrow(
            b_px, f_px, colors[0], -0.22, r"$P_i(\delta q)$", (0.5 * (b_px[0] + f_px[0]) - 50, 265)
        )
        curved_arrow(
            c_px,
            bd_px,
            colors[2],
            -0.15,
            r"$Z_i$ (PnP)",
            (bd_px[0] + 130, 0.5 * (c_px[1] + bd_px[1]) + 10),
        )
        curved_arrow(
            b_px,
            bd_px,
            colors[3],
            0.24,
            r"$Y_s$ (board)",
            (0.5 * (b_px[0] + bd_px[0]) - 55, b_px[1] + 130),
        )

        # Extrinsic X callout on right side of flange->cam
        ax.annotate(
            r"$X = {}^{F}T_C$",
            xy=(0.5 * (f_px[0] + c_px[0]), 0.5 * (f_px[1] + c_px[1])),
            xytext=(730, 265),
            fontsize=7.0,
            fontweight="bold",
            color=colors[1],
            bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": colors[1], "alpha": 0.94},
            arrowprops={"arrowstyle": "->", "color": colors[1], "lw": 0.95},
            zorder=10,
        )

        # J1 & J7 unobservable gauge freedom callouts (non-crossing sides)
        j1_px = _project_point(np.array([0.0, 0.0, 0.20]), *proj, w, h)
        ax.annotate(
            r"J1 null ($Y'_s = Q_z(a)Y_s$)",
            xy=(j1_px[0], j1_px[1]),
            xytext=(38, 560),
            fontsize=6.3,
            color="#B91C1C",
            bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": "#DC2626", "alpha": 0.93},
            arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 0.85, "ls": "--"},
            zorder=10,
        )
        ax.annotate(
            r"J7 null ($X' = Q_z(-b)X$)",
            xy=(f_px[0], f_px[1]),
            xytext=(620, 78),
            fontsize=6.3,
            color="#B91C1C",
            bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": "#DC2626", "alpha": 0.93},
            arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 0.85, "ls": "--"},
            zorder=10,
        )

        # (b) Real 18-frame visual observability singular values
        ax = axes[1]
        idx = np.arange(1, 8)
        bar_c = [colors[0] if i <= 5 else colors[4] for i in idx]
        bars = ax.bar(idx, sv, width=0.60, color=bar_c, edgecolor="#222222", linewidth=0.55)
        ax.set_yscale("log")
        ax.set_ylim(1e-8, 2.2e5)
        thresh = sv[0] * 1e-7
        ax.axhline(
            thresh,
            color="#444444",
            linestyle="--",
            linewidth=0.9,
            label=r"Rank tol ($10^{-7}\sigma_1$)",
        )
        ax.axvspan(5.5, 7.6, color="#FEE2E2", alpha=0.55, zorder=0)
        for bar, val in zip(bars, sv):
            txt = f"{val / 1000:.1f}k" if val >= 1000 else f"{val:.1e}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val * 1.45,
                txt,
                ha="center",
                va="bottom",
                fontsize=5.8,
            )
        ax.set_xticks(idx, [rf"$\sigma_{i}$" for i in idx])
        ax.set_ylabel("Singular value (px/rad)")
        ax.set_title(rf"Observability ($\mathrm{{rank}}=5/7$, $\kappa={cond:.2f}$)")
        ax.text(
            6.5,
            8e-3,
            "J1 / J7\nfixed = 0",
            ha="center",
            va="center",
            fontsize=6.5,
            fontweight="bold",
            color="#B91C1C",
        )
        ax.legend(loc="upper right", fontsize=6.2)

        _add_labels(mplt, axes)
        out = dest / "fig_m3_handeye_chain_principle.png"
        _save_png(fig, out)
        return out


# ---------------------------------------------------------------------------
# Part 2: 5 Measured Result Figures (maniplot IEEE white-paper style)
# ---------------------------------------------------------------------------


def _endpoint(model: dict[str, Any], ms: int) -> float:
    metric = model["l2"]["horizons"][str(ms)]["endpoint_mae_deg"]
    return np.nan if metric is None else float(metric["all_7"])


def render_fig1_m0_m5_friction_payload(outputs: Path, dest: Path, mplt: Any | None) -> Path:
    bare = _read_json(outputs / "real_final_bare_cal/calibration_report.json")
    paired = _read_json(outputs / "real_final_paired_cal/calibration_report.json")
    names = [f"M{i}" for i in range(6)]
    x = np.arange(len(names))
    colors = _palette(mplt)

    bare_l1 = [float(bare["test_final"][m]["l1"]["rmse_nm"]["all_7"]) for m in names]
    pair_l1 = [float(paired["test_final"][m]["l1"]["rmse_nm"]["all_7"]) for m in names]
    bare_100 = [_endpoint(bare["test_final"][m], 100) for m in names]
    pair_100 = [_endpoint(paired["test_final"][m], 100) for m in names]
    bare_1s = [_endpoint(bare["test_final"][m], 1000) for m in names]
    pair_1s = [_endpoint(paired["test_final"][m], 1000) for m in names]

    pl = paired["payload"]
    grav_vals = [
        float(pl["heldout_zero_rms_nm"]),
        float(pl["heldout_origin_com_rms_nm"]),
        float(pl["heldout_gravity_rms_nm"]),
    ]
    drop_pct = (1.0 - grav_vals[2] / grav_vals[0]) * 100.0
    com_mm = np.asarray(pl["com_flange_m"], dtype=float) * 1000.0

    with _ieee_style(mplt):
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.55), constrained_layout=True)

        # (a) L1 RMSE across M0-M5
        ax = axes[0]
        ax.axvspan(1.52, 2.48, color="#FEF3C7", alpha=0.65, zorder=0)
        w = 0.36
        ax.bar(
            x - w / 2, bare_l1, width=w, color=colors[0], edgecolor="#222222", lw=0.5, label="Bare"
        )
        ax.bar(
            x + w / 2,
            pair_l1,
            width=w,
            color=colors[2],
            edgecolor="#222222",
            lw=0.5,
            label="Paired load",
        )
        ax.set_xticks(x, [r"$\mathbf{M2}^*$" if m == "M2" else m for m in names])
        ax.set_ylim(0.0, 1.32)
        ax.set_ylabel(r"L1 RMSE (N$\cdot$m)")
        ax.set_title("L1 Torque (test_final)")
        ax.legend(loc="upper right", fontsize=6.3)

        # (b) L2 open-loop MAE (100 ms & 1 s)
        ax = axes[1]
        ax.axvspan(1.52, 2.48, color="#FEF3C7", alpha=0.65, zorder=0)
        ax.scatter(
            x - 0.14,
            bare_100,
            marker="o",
            s=24,
            color=colors[0],
            edgecolor="#222222",
            lw=0.45,
            label="Bare 100 ms",
        )
        ax.scatter(
            x + 0.14,
            pair_100,
            marker="o",
            s=24,
            color=colors[2],
            edgecolor="#222222",
            lw=0.45,
            label="Load 100 ms",
        )
        ax.scatter(
            x - 0.14,
            bare_1s,
            marker="D",
            s=22,
            color=colors[0],
            edgecolor="#222222",
            lw=0.45,
            label="Bare 1 s",
        )
        ax.scatter(
            x + 0.14,
            pair_1s,
            marker="D",
            s=22,
            color=colors[2],
            edgecolor="#222222",
            lw=0.45,
            label="Load 1 s",
        )
        ax.text(
            0.0,
            3.6,
            "N/A\n(limit)",
            ha="center",
            va="center",
            fontsize=6.0,
            color=colors[1],
            fontweight="bold",
        )
        ax.set_yscale("log")
        ax.set_ylim(0.12, 9.0)
        ax.set_xticks(x, [r"$\mathbf{M2}^*$" if m == "M2" else m for m in names])
        ax.set_ylabel("L2 endpoint MAE (deg)")
        ax.set_title("Open-Loop L2 (100 ms & 1 s)")
        ax.legend(
            loc="center right",
            bbox_to_anchor=(0.985, 0.44),
            fontsize=5.6,
            ncol=2,
            handletextpad=0.25,
            columnspacing=0.55,
        )

        # (c) Paired static payload holdout gravity RMS
        ax = axes[2]
        bars = ax.bar(
            np.arange(3),
            grav_vals,
            width=0.56,
            color=[colors[1], colors[3], colors[2]],
            edgecolor="#222222",
            lw=0.55,
        )
        for bar, v in zip(bars, grav_vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.05,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold",
            )
        ax.set_xticks(np.arange(3), ["Zero\nload", "Mass\nonly", "Mass +\nCoM"])
        ax.set_ylim(0.0, 2.02)
        ax.set_ylabel(r"Held-out RMS (N$\cdot$m)")
        ax.set_title(rf"Static Payload ($-{drop_pct:.1f}\%$)")
        ax.text(
            0.96,
            0.84,
            rf"$\hat{{m}}={pl['mass_kg']:.3f}$ kg"
            "\n"
            rf"CoM: $({com_mm[0]:+.2f},{com_mm[1]:+.2f},{com_mm[2]:+.2f})$ mm",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=5.8,
            bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#D0D5DD", "alpha": 0.94},
        )

        _add_labels(mplt, axes)
        out = dest / "fig1_m0_m5_friction_payload.png"
        _save_png(fig, out)
        return out


def render_fig2_cross_load_generalization(outputs: Path, dest: Path, mplt: Any | None) -> Path:
    ev = _read_json(outputs / "real_final_cross_eval/eval_report.json")
    nom = ev["models"]["Nominal"]
    cal = ev["models"]["Calibrated"]
    colors = _palette(mplt)
    x = np.arange(7)
    w = 0.36

    with _ieee_style(mplt):
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.52), constrained_layout=True)

        # (a) Per-joint L1 RMSE
        ax = axes[0]
        ax.bar(
            x - w / 2,
            nom["l1"]["rmse_nm"]["per_joint"],
            width=w,
            color=colors[1],
            edgecolor="#222222",
            lw=0.5,
            label="Nominal",
        )
        ax.bar(
            x + w / 2,
            cal["l1"]["rmse_nm"]["per_joint"],
            width=w,
            color=colors[2],
            edgecolor="#222222",
            lw=0.5,
            label="Calibrated",
        )
        ax.set_xticks(x, JOINTS)
        ax.set_ylim(0.0, 4.45)
        ax.set_ylabel(r"L1 RMSE (N$\cdot$m)")
        ax.set_title("Per-Joint L1 Torque")
        ax.text(
            0.97,
            0.95,
            rf"All-7: {nom['l1']['rmse_nm']['all_7']:.3f} $\to$ {cal['l1']['rmse_nm']['all_7']:.3f}"
            "\n"
            r"($-80.6\%$)",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=6.0,
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#D0D5DD", "alpha": 0.92},
        )
        ax.legend(loc="upper left", fontsize=6.0)

        # (b) L2 open-loop MAE across horizons
        ax = axes[1]
        hx = np.arange(3)
        nom_l2 = [_endpoint(nom, h) for h in (100, 500, 1000)]
        cal_l2 = [_endpoint(cal, h) for h in (100, 500, 1000)]
        ax.bar(
            hx[0] - 0.18,
            nom_l2[0],
            width=0.34,
            color=colors[1],
            edgecolor="#222222",
            lw=0.5,
            label="Nominal",
        )
        bars_c = ax.bar(
            hx + 0.18,
            cal_l2,
            width=0.34,
            color=colors[2],
            edgecolor="#222222",
            lw=0.5,
            label="Calibrated (5/5)",
        )
        ax.text(
            hx[0] - 0.18,
            nom_l2[0] + 0.25,
            f"{nom_l2[0]:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.2,
            color=colors[1],
            fontweight="bold",
        )
        for bar, v in zip(bars_c, cal_l2):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.25,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=6.2,
                color=colors[2],
                fontweight="bold",
            )
        ax.plot([0.82, 0.82, 1.82, 1.82], [5.4, 6.0, 6.0, 5.4], color=colors[1], lw=0.95)
        ax.text(
            1.32,
            6.3,
            "Nominal 0/5\n(J6/J7 limit)",
            ha="center",
            va="bottom",
            fontsize=6.2,
            color=colors[1],
            fontweight="bold",
        )
        ax.set_xticks(hx, ["100 ms", "500 ms", "1000 ms"])
        ax.set_ylim(0.0, 11.4)
        ax.set_ylabel("L2 endpoint MAE (deg)")
        ax.set_title("Open-Loop L2 Horizons")
        ax.legend(loc="upper right", fontsize=6.0)

        # (c) L3 closed-loop per-joint RMSE
        ax = axes[2]
        ax.bar(
            x - w / 2,
            nom["l3"]["q_rmse_deg"]["per_joint"],
            width=w,
            color=colors[1],
            edgecolor="#222222",
            lw=0.5,
            label="Nominal",
        )
        ax.bar(
            x + w / 2,
            cal["l3"]["q_rmse_deg"]["per_joint"],
            width=w,
            color=colors[2],
            edgecolor="#222222",
            lw=0.5,
            label="Calibrated",
        )
        ax.set_xticks(x, JOINTS)
        ax.set_ylim(0.0, 0.50)
        ax.set_ylabel("L3 position RMSE (deg)")
        ax.set_title("Closed-Loop L3 Replay")
        ax.text(
            0.04,
            0.95,
            rf"All-7: {nom['l3']['q_rmse_deg']['all_7']:.3f}$^\circ\to${cal['l3']['q_rmse_deg']['all_7']:.3f}$^\circ$"
            "\n"
            rf"Flange: {nom['l3']['flange_rmse_mm']:.2f}$\to${cal['l3']['flange_rmse_mm']:.2f} mm",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=5.9,
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#D0D5DD", "alpha": 0.92},
        )

        _add_labels(mplt, axes)
        out = dest / "fig2_cross_load_generalization.png"
        _save_png(fig, out)
        return out


def render_fig3_closed_loop_ablation(outputs: Path, dest: Path, mplt: Any | None) -> Path:
    ab = _read_json(outputs / "real_ablation_050/ablation_report.json")
    conds = ["baseline", "payload", "payload_offset", "payload_offset_friction"]
    short = ["Base", "+Load", "+Offset", "+Fric."]
    m = ab["metrics"]
    colors = _palette(mplt)
    c_cond = [colors[1], colors[0], colors[3], colors[2]]

    with _ieee_style(mplt):
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.55), constrained_layout=True)

        # (a) Grouped joint RMSE (All-7, J1-J4, J5-J7)
        ax = axes[0]
        gx = np.arange(3)
        w = 0.19
        for i, (cond, lbl, col) in enumerate(zip(conds, short, c_cond)):
            vals = [
                m[cond]["joint_rmse_deg_all7"],
                m[cond]["joint_rmse_deg_j14"],
                m[cond]["joint_rmse_deg_j57"],
            ]
            ax.bar(
                gx + (i - 1.5) * w,
                vals,
                width=w * 0.92,
                color=col,
                edgecolor="#222222",
                lw=0.45,
                label=lbl,
            )
        ax.set_xticks(gx, ["All-7", "J1–J4", "J5–J7"])
        ax.set_ylim(0.0, 0.44)
        ax.set_ylabel("Joint RMSE (deg)")
        ax.set_title(r"Joint Tracking ($-39.8\%$)")
        ax.legend(loc="upper left", fontsize=5.8, ncol=2, handletextpad=0.3, columnspacing=0.6)

        # (b) Flange translation RMSE & Peak
        ax = axes[1]
        fx = np.arange(2)
        for i, (cond, lbl, col) in enumerate(zip(conds, short, c_cond)):
            vals = [m[cond]["ee_rmse_mm"], m[cond]["ee_peak_mm"]]
            bars = ax.bar(
                fx + (i - 1.5) * w, vals, width=w * 0.92, color=col, edgecolor="#222222", lw=0.45
            )
            if i in (0, 3):
                for bar, v in zip(bars, vals):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        v + 0.18,
                        f"{v:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=5.8,
                        fontweight="bold",
                        color=col,
                    )
        ax.set_xticks(fx, ["Flange RMSE", "Flange Peak"])
        ax.set_ylim(0.0, 8.6)
        ax.set_ylabel("Flange error (mm)")
        ax.set_title(r"Flange ($-70.0\%$ / $-58.8\%$)")

        # (c) Reversal peak error
        ax = axes[2]
        rx = np.arange(4)
        rev = [m[c]["reversal_peak_deg"] for c in conds]
        bars = ax.bar(rx, rev, width=0.58, color=c_cond, edgecolor="#222222", lw=0.55)
        for bar, v in zip(bars, rev):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.02,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=6.2,
            )
        ax.set_xticks(rx, short)
        ax.set_ylim(0.0, 0.88)
        ax.set_ylabel("Reversal peak (deg)")
        ax.set_title(r"Reversal ($-38.4\%$, sat. $0\%$)")

        _add_labels(mplt, axes)
        out = dest / "fig3_closed_loop_ablation.png"
        _save_png(fig, out)
        return out


def render_fig4_handeye_drift_offsets(
    outputs: Path, he_check: Path, dest: Path, mplt: Any | None
) -> Path:
    pre = _read_json(he_check / "pre_solve/handeye_result.json")
    pre_fix = _read_json(he_check / "pre_solve_fixed/handeye_result.json")
    fin = _read_json(outputs / "real_handeye_final_solve/handeye_result.json")
    fin_fix = _read_json(outputs / "real_handeye_final_solve_fixed/handeye_result.json")
    jo_pre = _read_json(he_check / "jo_pre_055/joint_offset.json")
    jo_fin = _read_json(outputs / "real_joint_offset_final/joint_offset.json")

    def drift(a: dict[str, Any], b: dict[str, Any]) -> tuple[np.ndarray, float, float]:
        Ta, Tb = np.asarray(a["X_flange_to_cam"]), np.asarray(b["X_flange_to_cam"])
        dt_mm = (Tb[:3, 3] - Ta[:3, 3]) * 1000.0
        ang_deg = float(np.rad2deg(Rotation.from_matrix(Ta[:3, :3].T @ Tb[:3, :3]).magnitude()))
        return dt_mm, float(np.linalg.norm(dt_mm)), ang_deg

    dt_ba, norm_ba, rot_ba = drift(pre, fin)
    _, norm_fix, rot_fix = drift(pre_fix, fin_fix)

    colors = _palette(mplt)
    with _ieee_style(mplt):
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.65), constrained_layout=True)

        # (a) Held-out RMS pre vs final
        ax = axes[0]
        gx = np.arange(2)
        w = 0.34
        b1 = ax.bar(
            gx - w / 2,
            [pre_fix["heldout_reprojection_rms_px"], fin_fix["heldout_reprojection_rms_px"]],
            width=w,
            color=colors[1],
            edgecolor="#222222",
            lw=0.5,
            label="Fixed offsets",
        )
        b2 = ax.bar(
            gx + w / 2,
            [pre["heldout_reprojection_rms_px"], fin["heldout_reprojection_rms_px"]],
            width=w,
            color=colors[2],
            edgecolor="#222222",
            lw=0.5,
            label="Joint BA",
        )
        for bars_g in (b1, b2):
            for bar in bars_g:
                v = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.3,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.2,
                )
        ax.set_xticks(gx, ["Pre-reassembly", "Final mount"])
        ax.set_ylim(0.0, 13.5)
        ax.set_ylabel("Held-out RMS (px)")
        ax.set_title(r"Held-out BA ($-76.1\%$)")
        ax.legend(loc="upper left", fontsize=6.0)

        # (b) Extrinsic drift comparison (translation & rotation)
        ax = axes[1]
        bx = np.arange(2)
        ax.bar(
            bx[0] - 0.18,
            norm_fix,
            width=0.33,
            color=colors[1],
            edgecolor="#222222",
            lw=0.5,
            label="Fixed",
        )
        ax.bar(
            bx[0] + 0.18,
            norm_ba,
            width=0.33,
            color=colors[2],
            edgecolor="#222222",
            lw=0.5,
            label="Joint BA",
        )
        ax.text(
            bx[0] - 0.18,
            norm_fix + 0.25,
            f"{norm_fix:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.2,
            color=colors[1],
            fontweight="bold",
        )
        ax.text(
            bx[0] + 0.18,
            norm_ba + 0.25,
            f"{norm_ba:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.2,
            color=colors[2],
            fontweight="bold",
        )
        ax.set_xticks(bx, ["Translation\n(mm)", "Rotation\n(deg)"])
        ax.set_ylim(0.0, 11.4)
        ax.set_ylabel(r"$\|\Delta t\|_2$ (mm)", color="#222222")
        ax.set_title("Extrinsic Drift (Final − Pre)")
        ax2 = ax.twinx()
        ax2.bar(bx[1] - 0.18, rot_fix, width=0.33, color=colors[1], edgecolor="#222222", lw=0.5)
        ax2.bar(bx[1] + 0.18, rot_ba, width=0.33, color=colors[2], edgecolor="#222222", lw=0.5)
        ax2.text(
            bx[1] - 0.18,
            rot_fix + 0.08,
            f"{rot_fix:.2f}°",
            ha="center",
            va="bottom",
            fontsize=6.2,
            color=colors[1],
            fontweight="bold",
        )
        ax2.text(
            bx[1] + 0.18,
            rot_ba + 0.08,
            f"{rot_ba:.2f}°",
            ha="center",
            va="bottom",
            fontsize=6.2,
            color=colors[2],
            fontweight="bold",
        )
        ax2.set_ylim(0.0, 3.35)
        ax2.set_ylabel(r"Geodesic $\Delta\theta$ (deg)")
        ax2.grid(False)
        ax.text(
            0.50,
            0.94,
            rf"BA $\Delta t=({dt_ba[0]:+.2f},{dt_ba[1]:+.2f},{dt_ba[2]:+.2f})$ mm",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=5.6,
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#D0D5DD", "alpha": 0.94},
        )

        # (c) Cross-reassembly J2-J6 offsets
        ax = axes[2]
        jx = np.arange(5)
        w4 = 0.19
        ba_pre = np.rad2deg(pre["joint_offset"]["delta_q_rad"][1:6])
        ba_fin = np.rad2deg(fin["joint_offset"]["delta_q_rad"][1:6])
        fu_pre = np.rad2deg(jo_pre["delta_q_rad"][1:6])
        fu_fin = np.rad2deg(jo_fin["delta_q_rad"][1:6])
        fu_std = np.rad2deg(jo_fin["std_rad"][1:6])
        for idx_s, (vals, lbl, col) in enumerate(
            [
                (ba_pre, "BA pre", colors[3]),
                (ba_fin, "BA final", colors[0]),
                (fu_pre, "Fusion pre", colors[1]),
                (fu_fin, "Fusion final", colors[2]),
            ]
        ):
            yerr = fu_std if idx_s == 3 else None
            ax.bar(
                jx + (idx_s - 1.5) * w4,
                vals,
                width=w4 * 0.92,
                color=col,
                edgecolor="#222222",
                lw=0.45,
                yerr=yerr,
                capsize=1.4 if yerr is not None else 0,
                label=lbl,
            )
        ax.axhline(0.0, color="#222222", lw=0.65)
        ax.set_xticks(jx, JOINTS[1:6])
        ax.set_ylim(-1.12, 1.15)
        ax.set_ylabel(r"Joint offset $\delta q$ (deg)")
        ax.set_title(r"Cross-Mount Offsets ($\max\Delta=0.049^\circ$)")
        ax.legend(loc="lower left", fontsize=5.5, ncol=2, handletextpad=0.25, columnspacing=0.5)

        _add_labels(mplt, axes)
        out = dest / "fig4_handeye_drift_offsets.png"
        _save_png(fig, out)
        return out


def render_fig5_charuco_capture_reproj(outputs: Path, dest: Path, mplt: Any | None) -> Path:
    img = np.asarray(Image.open(outputs / "real_handeye_final/images/frame_000.png").convert("RGB"))
    npz = np.load(outputs / "real_handeye_final/session.npz")
    pts = np.asarray(npz["0_image_points_px"], dtype=float)
    fin = _read_json(outputs / "real_handeye_final_solve/handeye_result.json")
    fin_fix = _read_json(outputs / "real_handeye_final_solve_fixed/handeye_result.json")

    # Clean crop removing far-right messy cable margin while keeping gripper & board intact
    crop_x0, crop_x1 = 0, 1070
    crop_y0, crop_y1 = 0, img.shape[0]
    img_c = img[crop_y0:crop_y1, crop_x0:crop_x1]
    pts_c = pts - np.array([crop_x0, crop_y0])

    split = fin["holdout_split"]
    loc_set = set(split["localization_frame_ids"])
    score_set = set(split["scoring_frame_ids"])
    fids = [f"frame_{i:03d}" for i in range(18)]
    rms_fix = [float(fin_fix["per_frame_rms_px"][fid]) for fid in fids]
    rms_ba = [float(fin["per_frame_rms_px"][fid]) for fid in fids]

    colors = _palette(mplt)
    with _ieee_style(mplt):
        fig, axes = plt.subplots(
            1,
            2,
            figsize=(7.16, 2.48),
            gridspec_kw={"width_ratios": [1.22, 1.38]},
            constrained_layout=True,
        )

        # (a) Real D435i frame_000 + 88 detected ChArUco corners
        ax = axes[0]
        ax.imshow(img_c)
        ax.scatter(
            pts_c[:, 0],
            pts_c[:, 1],
            s=9,
            facecolors="#00E5FF",
            edgecolors="#0B2239",
            linewidths=0.45,
            zorder=5,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("D435i frame_000 (88 ChArUco Corners)")
        ax.text(
            0.03,
            0.04,
            f"Joint BA: {rms_ba[0]:.2f} px vs Fixed: {rms_fix[0]:.2f} px",
            transform=ax.transAxes,
            fontsize=6.4,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#444444", "alpha": 0.93},
        )

        # (b) Per-frame reprojection RMS across all 18 frames
        ax = axes[1]
        fx = np.arange(18)
        for i, fid in enumerate(fids):
            if fid in loc_set:
                ax.axvspan(i - 0.45, i + 0.45, color="#DBEAFE", alpha=0.75, zorder=0)
            elif fid in score_set:
                ax.axvspan(i - 0.45, i + 0.45, color="#F3E8FF", alpha=0.85, zorder=0)
            ax.plot([i, i], [rms_ba[i], rms_fix[i]], color="#64748B", lw=0.9, zorder=2)

        ax.scatter(
            fx,
            rms_fix,
            marker="s",
            s=24,
            color=colors[1],
            edgecolor="#222222",
            lw=0.45,
            zorder=4,
            label="Fixed offsets",
        )
        ax.scatter(
            fx,
            rms_ba,
            marker="o",
            s=26,
            color=colors[2],
            edgecolor="#222222",
            lw=0.45,
            zorder=5,
            label="Joint BA",
        )
        ax.annotate(
            f"{rms_fix[3]:.2f}→{rms_ba[3]:.2f}",
            xy=(3, rms_fix[3]),
            xytext=(3.2, 8.6),
            ha="center",
            fontsize=6.2,
            fontweight="bold",
            color="#9D174D",
            arrowprops={"arrowstyle": "->", "color": "#9D174D", "lw": 0.85},
        )
        ax.annotate(
            f"{rms_fix[12]:.2f}→{rms_ba[12]:.2f}",
            xy=(12, rms_fix[12]),
            xytext=(7.7, 15.8),
            ha="center",
            fontsize=6.2,
            fontweight="bold",
            color="#9D174D",
            arrowprops={"arrowstyle": "->", "color": "#9D174D", "lw": 0.85},
        )
        ax.set_xticks(fx, [str(i) for i in fx], fontsize=6.6)
        ax.set_xlim(-0.7, 17.7)
        ax.set_ylim(0.0, 18.0)
        ax.set_xlabel("Frame ID (blue: localization, purple: scoring)")
        ax.set_ylabel("Reprojection RMS (px)")
        ax.set_title("Per-Frame RMS (18 Frames, Seed 0)")
        handles, labels = ax.get_legend_handles_labels()
        handles.extend(
            [
                Patch(facecolor="#DBEAFE", edgecolor="#93C5FD", label="Loc. (2)"),
                Patch(facecolor="#F3E8FF", edgecolor="#C4B5FD", label="Score (2)"),
            ]
        )
        ax.legend(
            handles=handles,
            loc="upper left",
            fontsize=5.8,
            ncol=2,
            columnspacing=0.6,
            handletextpad=0.3,
        )

        _add_labels(mplt, axes)
        out = dest / "fig5_charuco_capture_reproj.png"
        _save_png(fig, out)
        return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    ap.add_argument("--he-check", type=Path, required=True)
    ap.add_argument("--dest", type=Path, default=DEST)
    ap.add_argument("--skip-3d", action="store_true", help="Skip MuJoCo EGL 3D figures")
    args = ap.parse_args()

    mplt = _try_import_maniplot()
    print(f"Using maniplot: {mplt.__file__ if mplt is not None else 'builtin IEEE fallback'}")

    generated: list[Path] = []
    if not args.skip_3d:
        generated.append(render_fig0_panda_twin_frames(args.outputs, args.dest, mplt))
        generated.append(render_fig_m3_handeye_chain_principle(args.outputs, args.dest, mplt))
    generated.append(render_fig_m1_latency_principle(args.outputs, args.dest, mplt))
    generated.append(render_fig_m2_friction_payload_principle(args.outputs, args.dest, mplt))
    generated.append(render_fig1_m0_m5_friction_payload(args.outputs, args.dest, mplt))
    generated.append(render_fig2_cross_load_generalization(args.outputs, args.dest, mplt))
    generated.append(render_fig3_closed_loop_ablation(args.outputs, args.dest, mplt))
    generated.append(
        render_fig4_handeye_drift_offsets(args.outputs, args.he_check, args.dest, mplt)
    )
    generated.append(render_fig5_charuco_capture_reproj(args.outputs, args.dest, mplt))

    total = 0
    for p in generated:
        size = p.stat().st_size
        total += size
        im = Image.open(p)
        print(f"  {p.name:42s} {im.size[0]:4d}x{im.size[1]:<4d}  {size / 1024:6.1f} KiB")
    print(f"Generated {len(generated)} figures, total {total / (1024 * 1024):.2f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
