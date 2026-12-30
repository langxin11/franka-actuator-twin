"""Render the measured figures from read-only archives.

uv run scripts/render_doc_figures.py --outputs /path/to/outputs --he-check /path/to/he_check
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator, StrMethodFormatter
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "docs/assets/figures"
JOINTS = [f"J{i}" for i in range(1, 8)]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def change(before, after):
    return f"{after / before - 1:+.1%}".replace("-", "−")


def signed(values, digits):
    return ", ".join(f"{v:+.{digits}f}" for v in values).replace("-", "−")


def style(dark):
    # CoRL layout with fixed font metrics for both themes, including headless builds.
    ink = "#e5e7eb" if dark else "#1f2937"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "legend.fontsize": 9,
            "text.color": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.labelcolor": ink,
            "axes.edgecolor": ink,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": ink,
            "grid.alpha": 0.16 if dark else 0.13,
            "grid.linewidth": 0.65,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 6,
            "ytick.major.pad": 5,
            "legend.frameon": False,
            "legend.handlelength": 1.25,
            "legend.handletextpad": 0.5,
            "legend.columnspacing": 1.35,
        }
    )
    return (
        ("#86bdff", "#51dbc6", "#ff9979", "#cbb1ff", "#ffcf69")
        if dark
        else ("#316ab2", "#007c70", "#c1441a", "#8054ac", "#ac6a00")
    )


def triptych():
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.65))
    fig.subplots_adjust(left=0.046, right=0.989, top=0.748, bottom=0.236, wspace=0.24)
    return fig, axes


def heading(ax, title, note, color):
    ax.text(0, 1.33, title, transform=ax.transAxes, weight="bold", fontsize=11.2, va="center")
    ax.text(
        0,
        1.145,
        note,
        transform=ax.transAxes,
        color=color,
        fontsize=9.3,
        weight="bold",
        va="center",
    )


def key(ax, labels, colors, columns=None):
    handles = [Patch(color=c, label=label) for c, label in zip(colors, labels, strict=True)]
    ax.legend(
        handles=handles, loc="center", bbox_to_anchor=(0.5, -0.336), ncols=columns or len(labels)
    )


def bars(ax, labels, series, colors):
    x = np.arange(len(labels))
    step = 0.8 / len(series)
    for i, (values, color) in enumerate(zip(series, colors, strict=True)):
        ax.bar(x + (i - (len(series) - 1) / 2) * step, values, width=step * 0.91, color=color)
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.56, len(labels) - 0.44)


def endpoint(model, ms):
    metric = model["l2"]["horizons"][str(ms)]["endpoint_mae_deg"]
    return np.nan if metric is None else metric["all_7"]


def count(window):
    return f"{window['completed']}/{window['total']}"


def friction(reports, colors):
    blue, teal, red, purple, amber = colors
    fig, (a, b, c) = triptych()
    models = [f"M{i}" for i in range(6)]
    (selected,) = {r["selected_model"] for r in reports}
    (split,) = {r["selection_split"] for r in reports}
    tests = [[r["test_final"][m] for m in models] for r in reports]
    loads = ["Bare", "Paired load"]
    heading(a, "(a)  L1 torque RMSE (N·m)", f"{selected} selected on {split}", teal)
    bars(a, models, [[r["l1"]["rmse_nm"]["all_7"] for r in test] for test in tests], [blue, teal])
    a.set_ylim(0, 1.25)
    key(a, loads, [blue, teal])

    windows = [test[0]["l2"]["horizons"]["1000"] for test in tests]
    if not all(w["endpoint_mae_deg"] is None and w["failure_reasons"] for w in windows):
        raise ValueError("Check M0 one-second window exclusions")
    heading(
        b,
        "(b)  L2 endpoint MAE (deg)",
        "M0 at 1 s: " + " and ".join(map(count, windows)) + " (limits)",
        red,
    )
    x = np.arange(len(models))
    for i, (test, color) in enumerate(zip(tests, [blue, teal], strict=True)):
        for ms, marker in [(100, "o"), (1000, "D")]:
            b.plot(x + (i - 0.5) * 0.29, [endpoint(r, ms) for r in test], marker, color=color, ms=6)
    b.set_yscale("log")
    b.set(ylim=(0.11, 5.4), xlim=a.get_xlim(), xticks=x, xticklabels=models)
    b.set_yticks([0.2, 0.5, 1, 2, 4])
    b.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    b.yaxis.set_minor_locator(NullLocator())
    b.text(0, 3.3, "N/A", ha="center", color=red, fontsize=9, weight="bold")
    b.legend(
        handles=[
            Line2D([], [], marker=m, ls="", color=plt.rcParams["text.color"], label=label)
            for m, label in [("o", "100 ms"), ("D", "1 s")]
        ],
        loc="center",
        bbox_to_anchor=(0.5, -0.336),
        ncols=2,
    )
    idx = models.index(selected)
    for ax in (a, b):
        ax.axvspan(idx - 0.48, idx + 0.48, color=amber, alpha=0.19, lw=0, zorder=0)
        ax.get_xticklabels()[idx].set(weight="bold", color=amber)

    p = reports[1]["payload"]
    rms = [p[f"heldout_{k}_rms_nm"] for k in ("zero", "origin_com", "gravity")]
    heading(c, "(c)  Gravity RMS (N·m)", f"Held out   {change(rms[0], rms[-1])}", teal)
    rects = c.bar(
        ["Zero load", "Mass only", "Mass + CoM"], rms, width=0.6, color=[red, purple, teal]
    )
    c.set_ylim(0, 2)
    c.tick_params(axis="x", labelsize=9)
    c.bar_label(rects, fmt="%.3f", padding=3, fontsize=10)
    com = signed(np.array(p["com_flange_m"]) * 1000, 2)
    c.text(
        0.5,
        -0.34,
        f"m = {p['mass_kg']:.3f} kg\nCoM = ({com}) mm",
        transform=c.transAxes,
        va="center",
        ha="center",
        fontsize=9,
    )
    return fig


def cross_load(report, colors):
    _, teal, red, *_ = colors
    fig, (a, b, c) = triptych()
    names = ["Nominal", "Calibrated"]
    models = [report["models"][n] for n in names]
    l1 = [m["l1"]["rmse_nm"] for m in models]
    before, after = [v["all_7"] for v in l1]
    heading(
        a,
        "(a)  L1 torque RMSE (N·m)",
        f"All-7   {before:.3f} → {after:.3f}  ({change(before, after)})",
        teal,
    )
    bars(a, JOINTS, [v["per_joint"] for v in l1], [red, teal])
    a.set_ylim(0, 4.3)

    horizons = [100, 500, 1000]
    failed = [models[0]["l2"]["horizons"][str(ms)] for ms in horizons[1:]]
    limits = sorted({s.split()[-1] for w in failed for s in w["failure_reasons"]})
    (missing,) = {count(w) for w in failed}
    (complete,) = {count(m) for m in models[1]["l2"]["horizons"].values()}
    heading(b, "(b)  L2 endpoint MAE (deg)", f"Calibrated   {complete} at each horizon", teal)
    bars(
        b,
        [f"{ms} ms" for ms in horizons],
        [[endpoint(m, ms) for ms in horizons] for m in models],
        [red, teal],
    )
    b.set_ylim(0, 11.4)
    for rects, color in zip(b.containers, [red, teal], strict=True):
        b.bar_label(rects, fmt="%.3f", fontsize=9, color=color, padding=3, weight="bold")
    b.text(
        1.43,
        7.1,
        f"Nominal\n{missing} ({'/'.join(limits)} limit)",
        color=red,
        ha="center",
        fontsize=9.5,
        weight="bold",
    )
    b.plot([0.8, 0.8, 1.8, 1.8], [5.3, 6, 6, 5.3], color=red, lw=1.1)

    l3 = [m["l3"] for m in models]
    joint = " → ".join(f"{v['q_rmse_deg']['all_7']:.3f}°" for v in l3)
    flange = " → ".join(f"{v['flange_rmse_mm']:.2f}" for v in l3)
    heading(c, "(c)  L3 position RMSE (deg)", f"All-7   {joint}", teal)
    bars(c, JOINTS, [v["q_rmse_deg"]["per_joint"] for v in l3], [red, teal])
    c.set_ylim(0, 0.43)
    c.text(
        0.5,
        -0.336,
        f"Flange   {flange} mm",
        ha="center",
        va="center",
        transform=c.transAxes,
        fontsize=10,
        color=teal,
        weight="bold",
    )
    fig.legend(
        handles=[
            Patch(color=red, label=names[0]),
            Patch(
                color=teal, label=f"Calibrated (bare {report['friction_model']} + paired payload)"
            ),
        ],
        ncols=2,
        loc="center",
        bbox_to_anchor=(0.344, 0.064),
        fontsize=10,
    )
    return fig


def ablation(report, colors):
    blue, teal, red, purple, _ = colors
    palette = [red, blue, purple, teal]
    fig, (a, b, c) = triptych()
    rows = [
        report["metrics"][k]
        for k in ("baseline", "payload", "payload_offset", "payload_offset_friction")
    ]

    def delta(key):
        return change(rows[0][key], rows[-1][key])

    heading(a, "(a)  Joint RMSE (deg)", f"All-7   {delta('joint_rmse_deg_all7')}", teal)
    bars(
        a,
        ["All-7", "J1–J4", "J5–J7"],
        [[r[f"joint_rmse_deg_{k}"] for k in ("all7", "j14", "j57")] for r in rows],
        palette,
    )
    a.set_ylim(0, 0.4)
    heading(
        b,
        "(b)  Flange translation (mm)",
        f"RMSE  {delta('ee_rmse_mm')}    Peak  {delta('ee_peak_mm')}",
        teal,
    )
    bars(b, ["RMSE", "Peak"], [[r["ee_rmse_mm"], r["ee_peak_mm"]] for r in rows], palette)
    b.set_ylim(0, 8.5)
    for i in (0, -1):
        labels = b.bar_label(
            b.containers[i], fmt="%.3f", fontsize=9, padding=3, color=palette[i], weight="bold"
        )
        if i == -1:
            for text in labels:
                text.set_position((6, 3))
    (sat,) = {r["torque_saturation_pct"] for r in rows}
    heading(
        c,
        "(c)  Reversal peak (deg)",
        f"{delta('reversal_peak_deg')}    Saturation  {sat:.2f}%",
        teal,
    )
    rects = c.bar(
        np.arange(len(rows)), [r["reversal_peak_deg"] for r in rows], color=palette, width=0.64
    )
    c.set_xticks(range(4), ["Base", "+Load", "+Offset", "+Fric."])
    c.set_ylim(0, 0.86)
    c.bar_label(rects, fmt="%.3f", padding=3, fontsize=9.5)
    fig.legend(
        handles=[
            Patch(color=color, label=name)
            for color, name in zip(
                palette, ["Baseline", "+Payload", "+Offset", "+Friction"], strict=True
            )
        ],
        loc="center",
        bbox_to_anchor=(0.5, 0.064),
        ncols=4,
        fontsize=10,
    )
    return fig


def drift(pre, final):
    t0, t1 = [np.asarray(r["X_flange_to_cam"]) for r in (pre, final)]
    delta = (t1[:3, 3] - t0[:3, 3]) * 1000
    angle = Rotation.from_matrix(t0[:3, :3].T @ t1[:3, :3]).magnitude()
    return delta, np.linalg.norm(delta), np.degrees(angle)


def handeye(sessions, fusion, colors):
    blue, teal, red, purple, _ = colors
    fig, (a, b, c) = triptych()
    fixed, joint = zip(*sessions, strict=True)
    rms = [[r["heldout_reprojection_rms_px"] for r in pair] for pair in (fixed, joint)]
    n = len(joint[-1]["per_frame_rms_px"])
    scored = len(joint[-1]["holdout_split"]["scoring_frame_ids"])
    heading(
        a,
        "(a)  Held-out RMS (px)",
        f"Final  {change(rms[0][-1], rms[1][-1])}  ·  {scored}/{n} scored",
        teal,
    )
    bars(a, ["Pre", "Final"], rms, [red, teal])
    a.set_ylim(0, 13.5)
    for rects in a.containers:
        a.bar_label(rects, fmt="%.3f", padding=3, fontsize=9.5)
    key(a, ["Fixed", "Joint BA"], [red, teal])

    _, fixed_mm, fixed_deg = drift(*fixed)
    xyz, joint_mm, joint_deg = drift(*joint)
    heading(b, "(b)  Extrinsic drift", "Final − pre  ·  flange frame", teal)
    b.set_axis_off()
    # Each pair has its own zero and scale: bar lengths never mix mm and deg.
    for y, label, values in [
        (0.92, "Translation (mm)", [fixed_mm, joint_mm]),
        (0.36, "Rotation (deg)", [fixed_deg, joint_deg]),
    ]:
        b.text(0, y, label, transform=b.transAxes, weight="bold", fontsize=10)
        for i, (v, color) in enumerate(zip(values, [red, teal], strict=True)):
            pos = y - 0.14 - 0.15 * i
            width = 0.73 * v / max(values)
            b.barh(pos, width, height=0.113, color=color)
            b.text(width + 0.035, pos, f"{v:.3f}", va="center", color=color, weight="bold")
    b.set(xlim=(0, 1), ylim=(0, 1))
    b.text(
        0.5,
        -0.32,
        f"Joint BA   (Δx, Δy, Δz)\n({signed(xyz, 3)}) mm",
        transform=b.transAxes,
        ha="center",
        va="center",
        fontsize=9.2,
    )

    sources = [r["joint_offset"] for r in joint] + fusion
    mask = np.array(fusion[-1]["observable_mask"])
    if any(not np.array_equal(r["observable_mask"], mask) for r in sources):
        raise ValueError("Inconsistent observable joints")
    offsets = np.array([r["delta_q_rad"] for r in sources])[:, mask]
    diff = abs(offsets[-1] - offsets[-2])
    sigma = np.degrees(np.array(fusion[-1]["std_rad"], dtype=float)[mask])
    fig.set_figheight(4)
    fig.subplots_adjust(top=0.765, bottom=0.30)
    same_sign = np.count_nonzero(np.sign(offsets[-1]) == np.sign(offsets[-2]))
    fig.text(
        0.5,
        0.035,
        f"Fusion: {same_sign}/{len(diff)} signs stable     |     "
        f"Final 1σ: {sigma.min():.3f}°–{sigma.max():.3f}°     |     "
        f"Across sessions: {np.degrees(diff.min()):.2f}°–{np.degrees(diff.max()):.2f}°",
        ha="center",
        fontsize=9.5,
    )
    heading(
        c,
        "(c)  Joint offsets (deg)",
        f"Max fusion gap   {np.degrees(diff.max()):.3f}° / {diff.max() * 1000:.2f} mrad",
        teal,
    )
    palette = [purple, blue, red, teal]
    bars(c, np.array(JOINTS)[mask], np.degrees(offsets), palette)
    c.axhline(0, color=plt.rcParams["text.color"], lw=0.7)
    c.set_ylim(-1.05, 1.05)
    key(c, ["BA pre", "Fusion pre", "BA final", "Fusion final"], [purple, red, blue, teal], 2)
    return fig


def capture(pair, session, colors):
    fixed, joint = pair
    blue, teal, red, purple, _ = colors
    split = joint["holdout_split"]
    frames = sorted(joint["per_frame_rms_px"])
    if (
        split != fixed["holdout_split"]
        or frames != sorted(fixed["per_frame_rms_px"])
        or frames != sorted(f for group in split.values() for f in group)
    ):
        raise ValueError("Mismatched frame IDs or holdout splits")
    rms = np.array([[r["per_frame_rms_px"][f] for f in frames] for r in pair])
    frame = "frame_000"
    photo = plt.imread(session / "images" / f"{frame}.png")
    with np.load(session / "session.npz") as archive:
        points = archive["0_image_points_px"]
    height, width = photo.shape[:2]
    left, right = round(width * 0.17), round(width * 0.88)
    xy = points - [left, 0]
    if xy.shape != (88, 2) or not np.all((xy >= 0) & (xy < [right - left, height])):
        raise ValueError("Check the frame crop and corner detections")

    fig = plt.figure(figsize=(10.5, 4.4))
    # Match the image aspect ratio exactly; imshow places pixel centers at integer coordinates.
    w = 0.72 * 4.4 / 10.5 * (right - left) / height
    a = fig.add_axes([0.012, 0.107, w, 0.72])
    b = fig.add_axes([0.46, 0.191, 0.526, 0.636])
    a.imshow(photo[:, left:right])
    a.scatter(*xy.T, s=10, c="#42faff", edgecolors="#082536", linewidths=0.62)
    a.set_axis_off()
    a.set_title(
        f"(a)  D435i  ·  {frame}  ·  {len(xy)} detected corners",
        loc="left",
        pad=14,
        fontsize=11,
        weight="bold",
    )
    f, j = rms[:, frames.index(frame)]
    a.text(
        0.5,
        -0.087,
        f"Joint BA: {j:.2f} px  vs  Fixed: {f:.2f} px",
        transform=a.transAxes,
        ha="center",
        va="center",
        fontsize=10,
        weight="bold",
    )

    b.set_title(
        "(b)  Reprojection RMS by frame ID (px)", loc="left", pad=14, fontsize=11, weight="bold"
    )
    x = np.arange(len(frames))
    b.set(
        xticks=x,
        xticklabels=[str(int(f.split("_")[-1])) for f in frames],
        xlim=(-0.6, len(x) - 0.4),
        ylim=(0, 18),
    )
    b.set_yticks(range(0, 18, 4))
    b.tick_params(axis="x", labelsize=9)
    b.vlines(x, *rms, color=plt.rcParams["text.color"], alpha=0.4, lw=1.5)
    for values, color, marker, label in zip(
        rms, [red, teal], ["s", "o"], ["Fixed", "Joint BA"], strict=True
    ):
        b.plot(x, values, marker, color=color, ms=6, label=label)
    b.legend(loc="upper left", ncols=2, fontsize=10)
    for role, color in [("localization", blue), ("scoring", purple)]:
        for frame_id in split[f"{role}_frame_ids"]:
            i = frames.index(frame_id)
            b.axvspan(i - 0.47, i + 0.47, ymax=0.85, color=color, alpha=0.15, lw=0, zorder=0)
            b.get_xticklabels()[i].set(color=color, weight="bold")
            if role == "scoring":
                high, low = rms[:, i]
                b.annotate(
                    f"{high:.2f} → {low:.2f}",
                    xy=(i, high),
                    xytext=(i, 16.8 if high > 10 else 9.5),
                    ha="center",
                    fontsize=9.5,
                    color=purple,
                    weight="bold",
                    arrowprops=dict(arrowstyle="-", color=purple, shrinkB=5),
                )
    fig.legend(
        handles=[
            Patch(color=color, label=label)
            for color, label in [
                (plt.rcParams["text.color"], "Training"),
                (blue, "Localization"),
                (purple, "Scoring"),
            ]
        ],
        loc="center",
        bbox_to_anchor=(0.723, 0.044),
        ncols=3,
        fontsize=9.5,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--he-check", type=Path, default=ROOT / "he_check")
    args = parser.parse_args()
    out, check = args.outputs, args.he_check
    cal = [
        read(out / f"real_final_{name}_cal/calibration_report.json") for name in ("bare", "paired")
    ]
    cross = read(out / "real_final_cross_eval/eval_report.json")
    runs = read(out / "real_ablation_050/ablation_report.json")
    sessions = [
        [read(folder / f"{prefix}{suffix}/handeye_result.json") for suffix in ("_fixed", "")]
        for folder, prefix in [(check, "pre_solve"), (out, "real_handeye_final_solve")]
    ]
    fusion = [
        read(check / "jo_pre_055/joint_offset.json"),
        read(out / "real_joint_offset_final/joint_offset.json"),
    ]
    figures = [
        ("fig1_m0_m5_friction_payload", friction, (cal,)),
        ("fig2_cross_load_generalization", cross_load, (cross,)),
        ("fig3_closed_loop_ablation", ablation, (runs,)),
        ("fig4_handeye_drift_offsets", handeye, (sessions, fusion)),
        ("fig5_charuco_capture_reproj", capture, (sessions[-1], out / "real_handeye_final")),
    ]
    DEST.mkdir(parents=True, exist_ok=True)
    for theme in ("light", "dark"):
        colors = style(theme == "dark")
        for name, render, data in figures:
            fig = render(*data, colors)
            path = DEST / f"{name}_{theme}.png"
            fig.savefig(path, dpi=200, transparent=True, pil_kwargs={"optimize": True})
            plt.close(fig)
            print(f"{path.name}: {path.stat().st_size / 1024:.1f} KiB")


if __name__ == "__main__":
    main()
