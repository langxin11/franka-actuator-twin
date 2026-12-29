"""Publication-quality scientific figures for M1 + M2-foundation offline experiments."""

from __future__ import annotations

import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from franka_twin.core.run import RunData
from franka_twin.ident.latency import ChirpLatencyResult, MomentumLatencyResult, StepLatencyResult


def _try_import_maniplot() -> Any | None:
    """Import local `maniplot` checkout if available, otherwise fall back gracefully."""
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


def _style_ctx(mplt: Any | None):
    if mplt is not None:
        return mplt.style_context("ieee")
    return nullcontext()


def _export_figure(fig: plt.Figure, out_base: Path, mplt: Any | None) -> list[str]:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    if mplt is not None:
        mplt.savefig(fig, out_base, formats=("pdf", "png"), dpi=600)
    else:
        fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return [str(out_base.with_suffix(".pdf")), str(out_base.with_suffix(".png"))]


def _palette(mplt: Any | None) -> list[str]:
    if mplt is not None:
        return list(mplt.get_palette("ieee"))
    return ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]


def plot_step_latency_figure(
    step_run: RunData,
    step_result: StepLatencyResult,
    sweep_true: list[int],
    sweep_est: list[int],
    joint_results: list[StepLatencyResult],
    true_delay_steps: int,
    out_base: Path,
) -> list[str]:
    """Plot 1 kHz step edge, velocity onset zoom, and lag sweep recovery."""
    mplt = _try_import_maniplot()
    colors = _palette(mplt)
    j = step_result.joint_index
    edge = step_result.edge_index
    onset = step_result.onset_index

    t_ms = (step_run.arrays["t_abs"] - step_run.arrays["t_abs"][edge]) * 1000.0
    tau_cmd = step_run.arrays["tau_cmd"][:, j]
    tau_ff = step_run.arrays["tau_ff"][:, j]
    dq = step_run.arrays["dq"][:, j]

    with _style_ctx(mplt):
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.45), constrained_layout=True)

        # (a) Torque step command vs feedforward around edge
        ax = axes[0]
        win = (t_ms >= -10.0) & (t_ms <= 20.0)
        ax.step(t_ms[win], tau_ff[win], where="post", color="#555555", linestyle="--", linewidth=1.1, label=r"$\tau_{\mathrm{ff}}$")
        ax.step(t_ms[win], tau_cmd[win], where="post", color=colors[0], linewidth=1.3, label=r"$\tau_{\mathrm{cmd}}$")
        ax.axvline(0.0, color=colors[1], linestyle=":", linewidth=1.0, label=rf"$k_u={edge}$")
        ax.set_xlabel(r"Time from $k_u$ (ms)")
        ax.set_ylabel(r"J4 torque (N$\cdot$m)")
        ax.set_title("Command edge (sim)")
        ax.grid(True, alpha=0.25, linewidth=0.5)
        ax.legend(loc="lower right", frameon=True, fontsize=6.5)

        # (b) Velocity onset zoom with causal 1-tick gap + L
        ax = axes[1]
        win_v = (t_ms >= -8.0) & (t_ms <= 12.0)
        ax.plot(t_ms[win_v], dq[win_v] * 1000.0, "o-", markersize=2.6, linewidth=1.1, color=colors[0], label=r"$\dot{q}_4$")
        thr = step_result.threshold_rad_s * 1000.0
        med = step_result.baseline_median_rad_s * 1000.0
        ax.axhspan(med - thr, med + thr, color=colors[4], alpha=0.22, label=r"$\pm 3\sigma_{\mathrm{MAD}}$")
        ax.axvline(0.0, color=colors[1], linestyle=":", linewidth=1.0, label=r"$k_u$")
        dt_onset_ms = float(onset - edge)
        ax.axvline(dt_onset_ms, color=colors[2], linestyle="--", linewidth=1.0, label=rf"$k_v$ ($\hat{{L}}={step_result.delay_steps}$)")
        y_top = float(np.max(dq[win_v] * 1000.0))
        y_ann = max(thr * 1.6, 0.55 * y_top)
        ax.annotate(
            "",
            xy=(dt_onset_ms, y_ann),
            xytext=(0.0, y_ann),
            arrowprops={"arrowstyle": "<->", "color": "#333333", "lw": 0.9},
        )
        ax.text(
            0.5 * dt_onset_ms,
            y_ann + 0.10 * max(1.0, y_top),
            rf"$\hat{{L}}+1={onset - edge}$",
            ha="center",
            va="bottom",
            fontsize=6.2,
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
        )
        ax.set_xlabel(r"Time from $k_u$ (ms)")
        ax.set_ylabel(r"Velocity $\dot{q}_4$ (mrad/s)")
        ax.set_title("Onset detection (sim)")
        ax.grid(True, alpha=0.25, linewidth=0.5)
        ax.legend(loc="upper left", frameon=True, fontsize=6.0)

        # (c) Lag sweep recovery + 7-joint summary annotation
        ax = axes[2]
        ax.plot([min(sweep_true), max(sweep_true)], [min(sweep_true), max(sweep_true)], "--", color="#666666", linewidth=0.9, label="Ideal")
        ax.plot(sweep_true, sweep_est, "o", color=colors[0], markersize=4.0, label="J4 sweep")
        ax.set_xlabel(r"True lag $L$ (ticks)")
        ax.set_ylabel(r"Estimated $\hat{L}$ (ticks)")
        ax.set_title(r"Lag sweep $L=0..10$")
        ax.set_xticks(range(0, 11, 2))
        ax.set_yticks(range(0, 11, 2))
        ax.set_xlim(-0.5, 10.5)
        ax.set_ylim(-0.5, 10.5)
        ax.grid(True, alpha=0.25, linewidth=0.5)
        exact_n = sum(t == e for t, e in zip(sweep_true, sweep_est))
        j_exact = sum(r.delay_steps == true_delay_steps for r in joint_results)
        ax.text(
            0.05,
            0.84,
            f"Sweep: {exact_n}/{len(sweep_true)} exact\n7-axis +/-: {j_exact}/{len(joint_results)} exact",
            transform=ax.transAxes,
            fontsize=6.3,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9},
        )
        ax.legend(loc="lower right", frameon=True, fontsize=6.5)

        if mplt is not None:
            mplt.add_panel_labels(axes)
        return _export_figure(fig, out_base, mplt)


def plot_cross_validation_figure(
    mom_clean: MomentumLatencyResult,
    mom_noisy: MomentumLatencyResult,
    chirp_clean: ChirpLatencyResult,
    chirp_noisy: ChirpLatencyResult,
    true_delay_steps: int,
    out_base: Path,
) -> list[str]:
    """Plot momentum-balance lag scan and Chirp FRF coherence/phase cross-validation."""
    mplt = _try_import_maniplot()
    colors = _palette(mplt)

    lags = sorted(mom_clean.scores_by_lag)
    rms_clean = [mom_clean.scores_by_lag[k] for k in lags]
    rms_noisy = [mom_noisy.scores_by_lag[k] for k in lags]

    with _style_ctx(mplt):
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.45), constrained_layout=True)

        # (a) Momentum balance score curve
        ax = axes[0]
        ax.plot(lags, rms_clean, "o-", color=colors[0], markersize=3.5, linewidth=1.1, label="Clean")
        ax.plot(lags, rms_noisy, "s--", color=colors[1], markersize=3.3, linewidth=1.0, label="Noisy")
        ax.axvline(true_delay_steps, color=colors[2], linestyle=":", linewidth=1.1, label=rf"True $L={true_delay_steps}$")
        ax.set_yscale("log")
        ax.set_xticks(range(0, max(lags) + 1, 2))
        ax.set_xlabel(r"Candidate lag $L$ (ticks)")
        ax.set_ylabel(r"Residual RMS (N$\cdot$m)")
        ax.set_title("Momentum balance (sim)")
        ax.grid(True, alpha=0.25, linewidth=0.5, which="both")
        ax.legend(loc="best", frameon=True, fontsize=6.3)

        # (b) Chirp FRF coherence
        ax = axes[1]
        f_mask = (chirp_noisy.freqs_hz >= 0.5) & (chirp_noisy.freqs_hz <= 30.0)
        ax.plot(chirp_clean.freqs_hz[f_mask], chirp_clean.coherence[f_mask], color=colors[0], linewidth=1.1, label="Clean")
        ax.plot(chirp_noisy.freqs_hz[f_mask], chirp_noisy.coherence[f_mask], color=colors[1], linewidth=1.0, alpha=0.85, label="Noisy")
        ax.axhline(0.75, color="#666666", linestyle="--", linewidth=0.8, label=r"$\gamma^2_{\min}=0.75$")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel(r"Coherence $\gamma^2(f)$")
        ax.set_title("Chirp FRF coherence")
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, alpha=0.25, linewidth=0.5)
        ax.legend(loc="lower left", frameon=True, fontsize=6.2)

        # (c) Unwrapped phase of j*w*H(f): data vs fitted complex FRF model + pure-delay asymptote
        ax = axes[2]
        fit_m = chirp_noisy.fit_mask
        f_fit = chirp_noisy.freqs_hz[fit_m]
        w_fit = 2.0 * np.pi * f_fit
        jw_h = 1j * w_fit * chirp_noisy.frf_complex[fit_m]
        phase_deg = np.rad2deg(np.unwrap(np.angle(jw_h)))
        dt_eff = chirp_noisy.effective_delay_s
        h_model = np.exp(-1j * w_fit * dt_eff) / (1j * w_fit * chirp_noisy.m_eff + chirp_noisy.b_eff)
        model_phase_deg = np.rad2deg(np.unwrap(np.angle(1j * w_fit * h_model)))
        # Anchor curves to 0 deg at lowest fitted frequency for visual comparison.
        phase_rel = phase_deg - phase_deg[0]
        model_rel = model_phase_deg - model_phase_deg[0]
        slope_rel = np.rad2deg(-(w_fit - w_fit[0]) * dt_eff)
        ax.plot(f_fit, phase_rel, "o", markersize=2.3, color=colors[1], alpha=0.85, label="Noisy FRF")
        ax.plot(f_fit, model_rel, "-", color=colors[0], linewidth=1.25, label=rf"Model ($\Delta t_{{\mathrm{{eff}}}}={dt_eff*1000:.2f}$ ms)")
        ax.plot(f_fit, slope_rel, ":", color="#555555", linewidth=1.0, label="Pure delay slope")
        ax.text(
            0.05,
            0.08,
            rf"ZOH $-0.5$ ms $\Rightarrow \hat{{L}}={chirp_noisy.zoh_corrected_delay_s*1000:.2f}$ ms"
            f"\n(rounded: {chirp_noisy.delay_steps} ticks)",
            transform=ax.transAxes,
            fontsize=5.9,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.92},
        )
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel(r"Relative $\angle(j\omega H)$ (deg)")
        ax.set_title("FRF phase & ZOH lag")
        ax.grid(True, alpha=0.25, linewidth=0.5)
        ax.legend(loc="upper right", frameon=True, fontsize=5.8)

        if mplt is not None:
            mplt.add_panel_labels(axes)
        return _export_figure(fig, out_base, mplt)


def plot_plant_dynamics_figure(
    model_runs: dict[str, RunData],
    grav_jac_norms: np.ndarray,
    payload_cond: float,
    joint_index: int,
    out_base: Path,
) -> list[str]:
    """Plot M0/M1/M3 ActuatorPlant response comparison and gravity Jacobian observability."""
    mplt = _try_import_maniplot()
    colors = _palette(mplt)
    style_map = {
        "M0": (colors[0], "-", "M0 frictionless"),
        "M1": (colors[1], "--", "M1 native MuJoCo"),
        "M3": (colors[2], "-.", "M3 asym. Box-QP"),
    }

    with _style_ctx(mplt):
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.45), constrained_layout=True)

        # (a) Velocity response under identical J4 excitation
        ax = axes[0]
        for key in ("M0", "M1", "M3"):
            run = model_runs[key]
            c, ls, label = style_map[key]
            ax.plot(run.arrays["t_abs"], run.arrays["dq"][:, joint_index], color=c, linestyle=ls, linewidth=1.15, label=label)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(rf"J{joint_index + 1} velocity $\dot{{q}}$ (rad/s)")
        ax.set_title("Plant friction models (sim)")
        ax.grid(True, alpha=0.25, linewidth=0.5)
        ax.legend(loc="best", frameon=True, fontsize=6.0)

        # (b) Applied bidirectional torque command vs velocity-induced position response
        ax = axes[1]
        for key in ("M0", "M1", "M3"):
            run = model_runs[key]
            c, ls, label = style_map[key]
            q0 = run.arrays["q"][0, joint_index]
            ax.plot(
                run.arrays["t_abs"],
                np.rad2deg(run.arrays["q"][:, joint_index] - q0),
                color=c,
                linestyle=ls,
                linewidth=1.15,
                label=label,
            )
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(rf"J{joint_index + 1} displacement $\Delta q$ (deg)")
        ax.set_title("Friction drift & arrest (sim)")
        ax.grid(True, alpha=0.25, linewidth=0.5)
        ax.legend(loc="best", frameon=True, fontsize=6.0)

        # (c) Gravity Jacobian column norms on 8 Panda dwell poses
        ax = axes[2]
        idx = np.arange(1, 8)
        bar_colors = [colors[4] if i in (1, 7) else colors[0] for i in idx]
        bars = ax.bar(idx, grav_jac_norms, color=bar_colors, width=0.65, edgecolor="#333333", linewidth=0.5)
        for bar, val in zip(bars, grav_jac_norms):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.45,
                f"{val:.1f}" if val >= 1.0 else f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=5.8,
            )
        ax.set_xticks(idx)
        ax.set_xticklabels([f"J{i}" for i in idx])
        ax.set_ylabel(r"$\|\partial g_0 / \partial q_j\|_2$ (N$\cdot$m/rad)")
        ax.set_title("Gravity sensitivity (8 dwells)")
        ax.set_ylim(0.0, float(np.max(grav_jac_norms)) * 1.18)
        ax.text(
            0.97,
            0.84,
            rf"Payload $\kappa(Y_g)={payload_cond:.2f}$",
            transform=ax.transAxes,
            ha="right",
            fontsize=6.1,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9},
        )
        ax.grid(True, axis="y", alpha=0.25, linewidth=0.5)

        if mplt is not None:
            mplt.add_panel_labels(axes)
        return _export_figure(fig, out_base, mplt)


def plot_m2_payload_and_inertia(
    payload_result: Any,
    inertia_metrics: dict[str, Any],
    *,
    true_inertia_3x3: np.ndarray | None = None,
    prior_inertia_3x3: np.ndarray | None = None,
    out_base: Path,
) -> list[str]:
    """Plot heldout payload gravity residuals and 6D dynamic inertia comparison."""
    mplt = _try_import_maniplot()
    colors = _palette(mplt)

    with _style_ctx(mplt):
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.50), constrained_layout=True)

        # (a) Heldout gravity residual RMS: zero-payload vs origin-COM vs fitted payload
        ax = axes[0]
        labels = ["Zero load", "Origin COM", "Fitted"]
        vals = [
            float(payload_result.heldout_zero_rms_nm or 0.0),
            float(payload_result.heldout_origin_com_rms_nm or 0.0),
            float(payload_result.heldout_gravity_rms_nm),
        ]
        bar_c = [colors[3], colors[4], colors[2]]
        bars = ax.bar(np.arange(3), vals, color=bar_c, width=0.58, edgecolor="#333333", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.03 * max(max(vals), 1e-3),
                f"{v:.3f}" if v < 0.1 else f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.0,
            )
        ax.set_xticks(np.arange(3))
        ax.set_xticklabels(labels, fontsize=6.5)
        ax.set_ylabel(r"Heldout RMS (N$\cdot$m)")
        ax.set_title("Static payload (3 poses)")
        ax.set_ylim(0.0, max(max(vals) * 1.22, 0.05))
        ax.grid(True, axis="y", alpha=0.25, linewidth=0.5)

        # (b) Per-joint heldout gravity residual RMS
        ax = axes[1]
        per_j = payload_result.per_joint_heldout_rms_nm
        idx = np.arange(1, 8)
        if per_j is not None:
            ax.bar(idx, per_j * 1000.0, color=colors[0], width=0.62, edgecolor="#333333", linewidth=0.5)
            ax.set_ylim(0.0, max(float(np.max(per_j)) * 1250.0, 5.0))
        ax.set_xticks(idx)
        ax.set_xticklabels([f"J{i}" for i in idx])
        ax.set_ylabel(r"Residual RMS (mN$\cdot$m)")
        ax.set_title("Per-joint heldout error")
        ax.text(
            0.96,
            0.84,
            rf"$\hat{{m}}={payload_result.mass_kg:.4f}$ kg"
            + "\n"
            + rf"$\kappa={payload_result.condition_number or 0.0:.2f}$",
            transform=ax.transAxes,
            ha="right",
            fontsize=5.8,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.92},
        )
        ax.grid(True, axis="y", alpha=0.25, linewidth=0.5)

        # (c) 6D inertia tensor components (xx, yy, zz, xy, xz, yz)
        ax = axes[2]
        comp_idx = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
        comp_lbl = [r"$I_{xx}$", r"$I_{yy}$", r"$I_{zz}$", r"$I_{xy}$", r"$I_{xz}$", r"$I_{yz}$"]
        x = np.arange(6)
        w = 0.26
        fit_v = np.array([payload_result.inertia_flange_3x3[i, j] for i, j in comp_idx]) * 1e3
        if true_inertia_3x3 is not None and prior_inertia_3x3 is not None:
            true_v = np.array([true_inertia_3x3[i, j] for i, j in comp_idx]) * 1e3
            prior_v = np.array([prior_inertia_3x3[i, j] for i, j in comp_idx]) * 1e3
            ax.bar(x - w, true_v, width=w, color="#444444", label="True")
            ax.bar(x, prior_v, width=w, color=colors[4], label="Prior")
            ax.bar(x + w, fit_v, width=w, color=colors[0], label="Fitted")
        else:
            ax.bar(x, fit_v, width=0.5, color=colors[0], label="Fitted")
        ax.axhline(0.0, color="#666666", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(comp_lbl, fontsize=6.5)
        ax.set_ylabel(r"Inertia ($10^{-3}$ kg$\cdot$m$^2$)")
        ax.set_title("6D COM inertia (flange)")
        gain = inertia_metrics.get("sigma_min_gain")
        if gain is not None:
            ax.text(
                0.56,
                0.34,
                rf"$\sigma_{{\min}}$ gain: {gain:.1f}$\times$",
                transform=ax.transAxes,
                ha="left",
                fontsize=5.8,
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.92},
            )
        ax.grid(True, axis="y", alpha=0.25, linewidth=0.5)
        ax.legend(loc="upper right", frameon=True, fontsize=5.7)

        if mplt is not None:
            mplt.add_panel_labels(axes)
        return _export_figure(fig, out_base, mplt)


def plot_m2_friction_and_l1_l2_l3(
    test_run: RunData,
    test_suite: dict[str, Any],
    winner_name: str,
    l3_overlays: dict[str, np.ndarray],
    joint_index: int = 3,
    out_base: Path = Path("fig5"),
) -> list[str]:
    """Plot grouped L1 RMSE, L2 horizon MAE and an L3 overlay for a scored Run."""
    mplt = _try_import_maniplot()
    colors = _palette(mplt)
    baseline = "Nominal" if "Nominal" in test_suite else "M0"
    label = "Run" if baseline == "Nominal" else "test_final"
    names = list(test_suite) if baseline == "Nominal" else sorted(test_suite)

    with _style_ctx(mplt):
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.50), constrained_layout=True)

        # (a) L1 torque prediction RMSE (J1-J4 vs J5-J7) on test_final
        ax = axes[0]
        x = np.arange(len(names))
        w = 0.34
        j14 = [
            float(test_suite[n]["l1"].rmse_nm["j1_j4"]) if test_suite[n]["l1"].rmse_nm is not None else np.nan
            for n in names
        ]
        j57 = [
            float(test_suite[n]["l1"].rmse_nm["j5_j7"]) if test_suite[n]["l1"].rmse_nm is not None else np.nan
            for n in names
        ]
        ax.bar(x - w / 2, j14, width=w, color=colors[0], label="J1–J4")
        ax.bar(x + w / 2, j57, width=w, color=colors[1], label="J5–J7")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{n}*" if n == winner_name else n for n in names], fontsize=6.5)
        ax.set_ylabel(r"L1 RMSE (N$\cdot$m)")
        ax.set_title(f"L1 torque ({label})")
        ax.grid(True, axis="y", alpha=0.25, linewidth=0.5)
        ax.legend(loc="upper right", frameon=True, fontsize=6.0)

        # (b) L2 open-loop endpoint MAE across horizons (M0 vs winner)
        ax = axes[1]
        horizons = [100, 500, 1000]
        compare = [winner_name]
        if baseline in test_suite and baseline != winner_name:
            compare.insert(0, baseline)
        for idx_m, m_name in enumerate(compare):
            vals = []
            for h_ms in horizons:
                h_entry = test_suite[m_name]["l2"].horizons.get(h_ms, {})
                mae = h_entry.get("endpoint_mae_deg")
                vals.append(float(mae["all_7"]) if mae is not None else np.nan)
            ax.plot(
                horizons,
                vals,
                "o-" if idx_m == 1 else "s--",
                color=colors[2] if idx_m == 1 else colors[3],
                markersize=4.0,
                linewidth=1.2,
                label=f"{m_name} (selected)" if m_name == winner_name else m_name,
            )
        ax.set_xticks(horizons)
        ax.set_xlabel("Horizon (ms)")
        ax.set_ylabel("L2 endpoint MAE (deg)")
        ax.set_title(f"L2 open-loop ({label})")
        ax.grid(True, alpha=0.25, linewidth=0.5)
        ax.legend(loc="upper left", frameon=True, fontsize=6.0)

        # (c) L3 closed-loop trajectory tracking error on test_final (J4)
        ax = axes[2]
        if winner_name in l3_overlays and test_suite[winner_name]["l3"].segment is not None:
            seg = test_suite[winner_name]["l3"].segment
            t = test_run.arrays["t_abs"][seg.start : seg.end] - test_run.arrays["t_abs"][seg.start]
            q_true = test_run.arrays["q"][seg.start : seg.end, joint_index]
            if baseline != winner_name and baseline in l3_overlays:
                err_m0 = np.rad2deg(l3_overlays[baseline][:, joint_index] - q_true)
                ax.plot(t, err_m0, "--", color=colors[3], linewidth=1.0, label=f"{baseline} error")
            err_win = np.rad2deg(l3_overlays[winner_name][:, joint_index] - q_true)
            ax.plot(t, err_win, "-", color=colors[2], linewidth=1.1, label=f"{winner_name} error")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(rf"J{joint_index + 1} error (deg)")
        ax.set_title(f"L3 closed-loop ({label})")
        ax.grid(True, alpha=0.25, linewidth=0.5)
        if ax.lines:
            ax.legend(loc="best", frameon=True, fontsize=6.0)
        else:
            ax.text(0.5, 0.5, "L3 unavailable", ha="center", transform=ax.transAxes)

        if mplt is not None:
            mplt.add_panel_labels(axes)
        return _export_figure(fig, out_base, mplt)


def plot_m3_handeye_and_joint_offset(
    singular_values: np.ndarray,
    modes: dict[str, Any],
    true_delta_q_rad: np.ndarray,
    *,
    out_base: Path,
) -> list[str]:
    """Plot §5.4 visual observability spectrum, 4-way heldout comparison, and J2-J6 recovery."""
    mplt = _try_import_maniplot()
    colors = _palette(mplt)
    mode_order = [k for k in ("none", "gravity", "handeye", "fusion") if k in modes]
    mode_labels = {"none": "None", "gravity": "Gravity", "handeye": "Hand-Eye", "fusion": "Fusion"}

    with _style_ctx(mplt):
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.50), constrained_layout=True)

        # (a) 15-pose visual observability singular values
        ax = axes[0]
        sv = np.maximum(np.asarray(singular_values, dtype=np.float64), 1e-9)
        idx = np.arange(1, 8)
        bar_c = [colors[0] if i <= 5 else colors[4] for i in idx]
        ax.bar(idx, sv, color=bar_c, width=0.62, edgecolor="#333333", linewidth=0.5)
        ax.set_yscale("log")
        ax.set_ylim(1e-8, 2e3)
        ax.axhline(float(sv[0]) * 1e-7, color="#666666", linestyle="--", linewidth=0.8, label=r"Rank thresh $10^{-7}$")
        ax.set_xticks(idx)
        ax.set_xticklabels([f"m{i}" for i in idx])
        ax.set_ylabel(r"Singular value (px/rad)")
        ax.set_title(r"15-pose rank ($\mathrm{rank}=5$)")
        ax.grid(True, axis="y", alpha=0.25, linewidth=0.5, which="both")
        ax.legend(loc="upper right", frameon=True, fontsize=5.8)

        # (b) 4-way noisy heldout comparison (reprojection RMS vs gravity RMS)
        ax = axes[1]
        x = np.arange(len(mode_order))
        reproj = [float(modes[m]["heldout_reprojection_rms_px"]) for m in mode_order]
        grav = [float(modes[m]["heldout_gravity_rms_nm"]) * 1000.0 for m in mode_order]
        ax.bar(x - 0.18, reproj, width=0.34, color=colors[0], label="Reproj (px)")
        ax.set_xticks(x)
        ax.set_xticklabels([mode_labels[m] for m in mode_order], fontsize=6.2)
        ax.set_ylabel("Heldout reproj. (px)", color=colors[0])
        ax.tick_params(axis="y", labelcolor=colors[0])
        ax.set_ylim(0.0, max(reproj) * 1.28)
        ax.set_title("Heldout 4-way comparison")
        ax.grid(True, axis="y", alpha=0.25, linewidth=0.5)
        ax2 = ax.twinx()
        ax2.bar(x + 0.18, grav, width=0.34, color=colors[1], label="Gravity (mN·m)")
        ax2.set_ylabel(r"Heldout grav. (mN$\cdot$m)", color=colors[1])
        ax2.tick_params(axis="y", labelcolor=colors[1])
        ax2.set_ylim(0.0, max(grav) * 1.28)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, fontsize=5.6)

        # (c) J2-J6 joint zero-offset recovery (true vs fusion)
        ax = axes[2]
        joints = np.arange(1, 8)
        true_mrad = true_delta_q_rad * 1000.0
        est_key = "fusion" if "fusion" in modes else mode_order[-1]
        est_mrad = np.asarray(modes[est_key]["joint_offset"].delta_q_rad, dtype=np.float64) * 1000.0
        ax.bar(joints - 0.18, true_mrad, width=0.34, color="#444444", label="True")
        ax.bar(joints + 0.18, est_mrad, width=0.34, color=colors[2], label=mode_labels[est_key])
        ax.axhline(0.0, color="#666666", linewidth=0.6)
        ax.set_xticks(joints)
        ax.set_xticklabels([f"J{j}" for j in joints])
        ax.set_ylabel(r"Zero offset $\delta q$ (mrad)")
        ax.set_title("J2–J6 recovery (J1/J7 fixed)")
        ax.grid(True, axis="y", alpha=0.25, linewidth=0.5)
        ax.legend(loc="best", frameon=True, fontsize=5.9)

        if mplt is not None:
            mplt.add_panel_labels(axes)
        return _export_figure(fig, out_base, mplt)
