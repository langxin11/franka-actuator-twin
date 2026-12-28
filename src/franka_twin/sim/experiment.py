"""End-to-end offline M1 + M2-foundation verification experiment runner."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from franka_twin.core.profile import load_profile
from franka_twin.core.run import SCHEMA_VERSION, RunData, load_run, save_run
from franka_twin.ident.latency import (
    estimate_chirp_frf_latency,
    estimate_momentum_latency,
    estimate_step_latency_detailed,
    summarize_step_latency,
)
from franka_twin.robot.safety import DEFAULT_JOINT_DAMPING, DEFAULT_JOINT_STIFFNESS
from franka_twin.sim.dynamics import RigidBodyModel
from franka_twin.sim.plotting import (
    plot_cross_validation_figure,
    plot_plant_dynamics_figure,
    plot_step_latency_figure,
)
from franka_twin.sim.synthetic import (
    generate_bidirectional_pulse_run,
    generate_chirp_run,
    generate_fourier_run,
    generate_step_run,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _check_fault_rejections(base_run: RunData, tmp_dir: Path) -> dict[str, bool]:
    """Verify strict Run loader and latency estimator reject injected corruptions."""
    results: dict[str, bool] = {}

    # 1. Dropped 1 kHz sample (gap) rejected by step latency estimator
    gap_u = np.delete(base_run.arrays["tau_cmd"], 250, axis=0)
    gap_v = np.delete(base_run.arrays["dq"], 250, axis=0)
    gap_t = np.delete(base_run.arrays["t_abs"], 250, axis=0)
    gap_dt = np.delete(base_run.arrays["dt"], 250, axis=0)
    try:
        estimate_step_latency_detailed(gap_u, gap_v, t_abs=gap_t, dt=gap_dt)
        results["step_rejects_gap"] = False
    except ValueError:
        results["step_rejects_gap"] = True

    # 2. Clock regression rejected by step latency estimator
    reg_t = base_run.arrays["t_abs"].copy()
    reg_t[250] = reg_t[249] - 0.001
    try:
        estimate_step_latency_detailed(
            base_run.arrays["tau_cmd"], base_run.arrays["dq"], t_abs=reg_t, dt=base_run.arrays["dt"]
        )
        results["step_rejects_clock_regression"] = False
    except ValueError:
        results["step_rejects_clock_regression"] = True

    # 3. NaN rejected by save_run
    nan_arrays = {k: v.copy() for k, v in base_run.arrays.items()}
    nan_arrays["dq"][10, 0] = np.nan
    nan_run = RunData(meta=dict(base_run.meta), segments=list(base_run.segments), arrays=nan_arrays)
    try:
        save_run(tmp_dir / "bad_nan", nan_run, overwrite=True)
        results["save_rejects_nan"] = False
    except ValueError:
        results["save_rejects_nan"] = True

    # 4. Wrong schema_version rejected by strict load_run
    good_dir = save_run(tmp_dir / "schema_tamper", base_run, overwrite=True)
    meta_path = good_dir / "meta.json"
    tampered = json.loads(meta_path.read_text(encoding="utf-8"))
    tampered["schema_version"] = SCHEMA_VERSION + 1
    meta_path.write_text(json.dumps(tampered), encoding="utf-8")
    try:
        load_run(good_dir, strict=True)
        results["load_rejects_bad_schema"] = False
    except ValueError:
        results["load_rejects_bad_schema"] = True

    return results


def _dwell_observability_metrics(profile_raw: dict[str, Any], ready_rad: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute demeaned gravity Jacobian column norms and payload regressor condition number."""
    rb = RigidBodyModel("panda")
    offsets_deg = np.asarray(profile_raw["dwell_poses_deg"], dtype=np.float64)
    n_train = int(profile_raw["dwell_train_count"])
    poses = [ready_rad + np.deg2rad(offsets_deg[i]) for i in range(n_train)]

    jacs = np.stack([rb.gravity_jacobian(q) for q in poses], axis=0)
    jacs_dm = jacs - jacs.mean(axis=0, keepdims=True)
    grav_norms = np.linalg.norm(jacs_dm.reshape(-1, 7), axis=0)

    y_g = np.stack([rb.payload_gravity_regressor(q) for q in poses], axis=0)
    y_g_dm = (y_g - y_g.mean(axis=0, keepdims=True)).reshape(-1, 4)
    col_norms = np.linalg.norm(y_g_dm, axis=0)
    payload_cond = float(np.linalg.cond(y_g_dm / col_norms))
    return grav_norms, payload_cond


def run_m1_offline_experiment(
    output_dir: str | Path,
    *,
    delay_steps: int = 2,
    seed: int = 42,
    save_runs: bool = True,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Execute the complete offline M1 + M2-foundation synthetic verification suite."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs_dir = out / "runs"
    fig_dir = out / "figures"

    bare_profile = load_profile(REPO_ROOT / "configs" / "bare.yaml")
    gripper_profile = load_profile(REPO_ROOT / "configs" / "dm4310_d435i.yaml")
    step_amps = [float(x) for x in bare_profile.raw["latency_step"]["step_torque_Nm"]]

    # 1. Seven-joint +/- noisy step latency verification (atomic save + strict reload)
    joint_results = []
    failed_count = 0
    representative_step_run: RunData | None = None
    representative_step_res = None
    for j in range(7):
        for pol_idx, sign in enumerate((1.0, -1.0)):
            run = generate_step_run(
                bare_profile,
                joint_index=j,
                step_torque_nm=sign * step_amps[j],
                delay_steps=delay_steps,
                friction_model="M0",
                max_delta_tau=10.0,
                noise_std_q=1e-5,
                noise_std_dq=3e-4,
                noise_std_tau=0.05,
                seed=seed + j * 10 + pol_idx,
            )
            if save_runs and j == 3 and sign > 0:
                saved_path = save_run(runs_dir / "step_j4_pos", run, overwrite=True)
                run = load_run(saved_path, strict=True)
            try:
                res = estimate_step_latency_detailed(
                    run.arrays["tau_cmd"],
                    run.arrays["dq"],
                    noisy=True,
                    t_abs=run.arrays["t_abs"],
                    dt=run.arrays["dt"],
                    t_robot_ms=run.arrays["t_robot_ms"],
                    expected_joint=j,
                )
                joint_results.append(res)
                if j == 3 and sign > 0:
                    representative_step_run = run
                    representative_step_res = res
            except ValueError:
                failed_count += 1

    step_summary = summarize_step_latency(joint_results, failed_count=failed_count)
    assert representative_step_run is not None and representative_step_res is not None

    # 2. Lag sweep L = 0..10 on J4 (reduced hold gains keep delayed wrist loops stable up to 10 ms)
    sweep_true = list(range(11))
    sweep_est = []
    sweep_kp = DEFAULT_JOINT_STIFFNESS * 0.25
    sweep_kd = DEFAULT_JOINT_DAMPING * 0.5
    for lag in sweep_true:
        sweep_run = generate_step_run(
            bare_profile,
            joint_index=3,
            step_torque_nm=step_amps[3],
            delay_steps=lag,
            friction_model="M0",
            stiffness=sweep_kp,
            damping=sweep_kd,
            max_delta_tau=10.0,
            noise_std_dq=3e-4,
            seed=seed + 100 + lag,
        )
        res = estimate_step_latency_detailed(
            sweep_run.arrays["tau_cmd"],
            sweep_run.arrays["dq"],
            noisy=True,
            t_abs=sweep_run.arrays["t_abs"],
            dt=sweep_run.arrays["dt"],
            expected_joint=3,
        )
        sweep_est.append(res.delay_steps)

    # 3. Momentum-balance cross-validation (7-DOF Fourier run, clean & noisy)
    rb_bare = RigidBodyModel("panda")
    fourier_clean = generate_fourier_run(
        bare_profile, delay_steps=delay_steps, duration_s=8.0, friction_model="M1", seed=seed
    )
    fourier_noisy = generate_fourier_run(
        bare_profile,
        delay_steps=delay_steps,
        duration_s=8.0,
        friction_model="M1",
        noise_std_q=1e-5,
        noise_std_dq=5e-4,
        noise_std_tau=0.05,
        seed=seed,
    )
    if save_runs:
        p_fc = save_run(runs_dir / "fourier_clean", fourier_clean, overwrite=True)
        p_fn = save_run(runs_dir / "fourier_noisy", fourier_noisy, overwrite=True)
        fourier_clean = load_run(p_fc, strict=True)
        fourier_noisy = load_run(p_fn, strict=True)

    mom_clean = estimate_momentum_latency(fourier_clean, rb_bare, max_lag=10)
    mom_noisy = estimate_momentum_latency(fourier_noisy, rb_bare, max_lag=10)

    # 4. Chirp FRF cross-validation (J4 log-chirp, clean & noisy)
    chirp_clean = generate_chirp_run(
        bare_profile,
        joint_index=3,
        delay_steps=delay_steps,
        amplitude_nm=4.0,
        f_start_hz=1.0,
        f_end_hz=25.0,
        duration_s=12.0,
        noise_std_dq=0.0,
        seed=seed + 200,
    )
    chirp_noisy = generate_chirp_run(
        bare_profile,
        joint_index=3,
        delay_steps=delay_steps,
        amplitude_nm=4.0,
        f_start_hz=1.0,
        f_end_hz=25.0,
        duration_s=12.0,
        noise_std_dq=5e-4,
        seed=seed + 200,
    )
    if save_runs:
        p_cn = save_run(runs_dir / "chirp_j4_noisy", chirp_noisy, overwrite=True)
        chirp_noisy = load_run(p_cn, strict=True)

    chirp_res_clean = estimate_chirp_frf_latency(
        chirp_clean.arrays["tau_cmd"],
        chirp_clean.arrays["dq"],
        joint_index=3,
        f_min_hz=2.0,
        f_max_hz=22.0,
        nperseg=2048,
    )
    chirp_res_noisy = estimate_chirp_frf_latency(
        chirp_noisy.arrays["tau_cmd"],
        chirp_noisy.arrays["dq"],
        joint_index=3,
        f_min_hz=2.0,
        f_max_hz=22.0,
        nperseg=2048,
    )

    # 5. Fault-injection checks (isolated ephemeral temp directory; never touches user files)
    with tempfile.TemporaryDirectory(prefix="franka_twin_fault_") as tmp_dir_str:
        fault_rejections = _check_fault_rejections(representative_step_run, Path(tmp_dir_str))

    # 6. Plant friction model comparison (M0 vs M1 vs M3) & gravity Jacobian observability
    sym_m1 = {
        "coulomb": np.full(7, 0.30, dtype=np.float64),
        "viscous": np.full(7, 0.80, dtype=np.float64),
    }
    asym_m3 = {
        "coulomb_pos": np.full(7, 0.15, dtype=np.float64),
        "viscous_pos": np.full(7, 0.45, dtype=np.float64),
        "coulomb_neg": np.full(7, 0.55, dtype=np.float64),
        "viscous_neg": np.full(7, 1.20, dtype=np.float64),
    }
    model_runs = {
        "M0": generate_bidirectional_pulse_run(
            bare_profile,
            joint_index=3,
            pulse_nm=2.0,
            delay_steps=delay_steps,
            friction_model="M0",
        ),
        "M1": generate_bidirectional_pulse_run(
            bare_profile,
            joint_index=3,
            pulse_nm=2.0,
            delay_steps=delay_steps,
            friction_model="M1",
            friction_params=sym_m1,
        ),
        "M3": generate_bidirectional_pulse_run(
            bare_profile,
            joint_index=3,
            pulse_nm=2.0,
            delay_steps=delay_steps,
            friction_model="M3",
            friction_params=asym_m3,
        ),
    }
    grav_norms, payload_cond = _dwell_observability_metrics(gripper_profile.raw, gripper_profile.ready_rad)

    # 7. Figures
    figures: list[str] = []
    if generate_plots:
        figures.extend(
            plot_step_latency_figure(
                representative_step_run,
                representative_step_res,
                sweep_true,
                sweep_est,
                joint_results,
                delay_steps,
                fig_dir / "fig1_step_response_latency",
            )
        )
        figures.extend(
            plot_cross_validation_figure(
                mom_clean,
                mom_noisy,
                chirp_res_clean,
                chirp_res_noisy,
                delay_steps,
                fig_dir / "fig2_cross_validation_momentum_chirp",
            )
        )
        figures.extend(
            plot_plant_dynamics_figure(
                model_runs,
                grav_norms,
                payload_cond,
                joint_index=3,
                out_base=fig_dir / "fig3_plant_dynamics_verification",
            )
        )

    summary: dict[str, Any] = {
        "output_dir": str(out),
        "ground_truth_delay_steps": int(delay_steps),
        "seed": int(seed),
        "step_7axis": {
            "consensus_delay_steps": step_summary.consensus_delay_steps,
            "mode_delay_steps": step_summary.mode_delay_steps,
            "delay_range": (
                [step_summary.min_delay_steps, step_summary.max_delay_steps]
                if step_summary.min_delay_steps is not None
                else None
            ),
            "valid_count": step_summary.valid_count,
            "total_count": step_summary.total_count,
            "failure_rate": step_summary.failure_rate,
        },
        "step_lag_sweep": {
            "true": sweep_true,
            "estimated": sweep_est,
            "exact_matches": sum(t == e for t, e in zip(sweep_true, sweep_est)),
            "total": len(sweep_true),
        },
        "momentum_clean": {
            "best_lag": mom_clean.best_lag,
            "is_ambiguous": mom_clean.is_ambiguous,
            "valid_joints": mom_clean.valid_joints,
            "scores_by_lag": {str(k): float(v) for k, v in mom_clean.scores_by_lag.items()},
        },
        "momentum_noisy": {
            "best_lag": mom_noisy.best_lag,
            "is_ambiguous": mom_noisy.is_ambiguous,
            "valid_joints": mom_noisy.valid_joints,
            "scores_by_lag": {str(k): float(v) for k, v in mom_noisy.scores_by_lag.items()},
        },
        "chirp_clean": {
            "delay_steps": chirp_res_clean.delay_steps,
            "effective_delay_ms": float(chirp_res_clean.effective_delay_s * 1000.0),
            "zoh_corrected_delay_ms": float(chirp_res_clean.zoh_corrected_delay_s * 1000.0),
            "phase_slope_delay_ms": float(chirp_res_clean.phase_slope_delay_s * 1000.0),
            "m_eff": float(chirp_res_clean.m_eff),
            "b_eff": float(chirp_res_clean.b_eff),
            "fit_rmse": float(chirp_res_clean.fit_rmse),
        },
        "chirp_noisy": {
            "delay_steps": chirp_res_noisy.delay_steps,
            "effective_delay_ms": float(chirp_res_noisy.effective_delay_s * 1000.0),
            "zoh_corrected_delay_ms": float(chirp_res_noisy.zoh_corrected_delay_s * 1000.0),
            "phase_slope_delay_ms": float(chirp_res_noisy.phase_slope_delay_s * 1000.0),
            "m_eff": float(chirp_res_noisy.m_eff),
            "b_eff": float(chirp_res_noisy.b_eff),
            "fit_rmse": float(chirp_res_noisy.fit_rmse),
        },
        "fault_rejections": fault_rejections,
        "observability": {
            "gravity_jacobian_norms_nm_per_rad": [float(v) for v in grav_norms],
            "payload_regressor_cond": float(payload_cond),
        },
        "figures": figures,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
