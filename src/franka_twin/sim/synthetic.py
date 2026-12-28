"""Synthetic 1 kHz Run generators backed by MuJoCo `ActuatorPlant`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from franka_twin.core.profile import RobotProfile
from franka_twin.core.run import RunData, validate_run
from franka_twin.ident.friction import FrictionModelName
from franka_twin.robot.excite import (
    build_chirp_torque_profile,
    build_fourier_trajectory,
    build_safe_step_profile,
)
from franka_twin.robot.safety import (
    DEFAULT_JOINT_DAMPING,
    DEFAULT_JOINT_STIFFNESS,
    PayloadSpec,
    get_joint_limits,
)
from franka_twin.sim.controllers import (
    JointImpedanceConfig,
    JointImpedanceController,
    TorqueStopController,
)
from franka_twin.sim.plant import ActuatorPlant, PlantConfig, frames_to_run_data


def default_panda_armature() -> np.ndarray:
    """Typical equivalent rotor inertia diagonal (kg*m^2) for Panda."""
    return np.array([0.10, 0.10, 0.10, 0.10, 0.05, 0.05, 0.05], dtype=np.float64)


def default_m1_friction_params() -> dict[str, np.ndarray]:
    """Representative residual symmetric Coulomb + viscous friction (N*m, N*m*s/rad)."""
    return {
        "coulomb": np.array([0.25, 0.25, 0.20, 0.20, 0.10, 0.10, 0.08], dtype=np.float64),
        "viscous": np.array([0.80, 0.80, 0.60, 0.60, 0.25, 0.25, 0.15], dtype=np.float64),
    }


def default_m3_friction_params() -> dict[str, np.ndarray]:
    """Representative residual asymmetric Coulomb + viscous friction."""
    return {
        "coulomb_neg": np.array([0.30, 0.28, 0.22, 0.24, 0.12, 0.11, 0.09], dtype=np.float64),
        "viscous_neg": np.array([0.90, 0.85, 0.65, 0.70, 0.30, 0.28, 0.18], dtype=np.float64),
        "coulomb_pos": np.array([0.20, 0.22, 0.18, 0.16, 0.08, 0.09, 0.07], dtype=np.float64),
        "viscous_pos": np.array([0.70, 0.75, 0.55, 0.50, 0.20, 0.22, 0.12], dtype=np.float64),
    }


def cad_scaled_dm4310_payload(mass_kg: float = 0.757501) -> PayloadSpec:
    """Reference flange-frame DM4310+D435i payload scaled from the reference mass."""
    ref_mass = 0.757501
    ratio = float(mass_kg) / ref_mass
    base_i = np.array(
        [
            [0.001665, -0.000127, 0.000193],
            [-0.000127, 0.001737, -0.000150],
            [0.000193, -0.000150, 0.001282],
        ],
        dtype=np.float64,
    )
    scaled_i = base_i * ratio
    return PayloadSpec(
        mass_kg=float(mass_kg),
        com_m=(0.003673, -0.003648, 0.048509),
        inertia_col_major=tuple(float(v) for v in scaled_i.ravel(order="F")),
    )


def _apply_noise(
    arrays: dict[str, np.ndarray],
    *,
    noise_std_q: float,
    noise_std_dq: float,
    noise_std_tau: float,
    rng: np.random.Generator,
) -> None:
    if noise_std_q > 0.0:
        arrays["q"] = arrays["q"] + rng.normal(0.0, noise_std_q, arrays["q"].shape)
    if noise_std_dq > 0.0:
        arrays["dq"] = arrays["dq"] + rng.normal(0.0, noise_std_dq, arrays["dq"].shape)
    if noise_std_tau > 0.0:
        arrays["tau_J"] = arrays["tau_J"] + rng.normal(0.0, noise_std_tau, arrays["tau_J"].shape)


def _validate_or_raise(run: RunData) -> RunData:
    report = validate_run(run, check_schema_version=False, check_continuity=True)
    if not report.ok:
        raise RuntimeError(f"Generated synthetic run failed validation: {report.issues}")
    return run


def generate_step_run(
    profile: RobotProfile,
    joint_index: int,
    step_torque_nm: float,
    *,
    delay_steps: int = 2,
    baseline_s: float = 0.5,
    step_duration_s: float = 0.15,
    ramp_down_s: float = 0.10,
    post_s: float = 0.15,
    dt: float = 0.001,
    friction_model: FrictionModelName = "M0",
    friction_params: dict[str, Any] | None = None,
    armature: np.ndarray | None = None,
    stiffness: np.ndarray | None = None,
    damping: np.ndarray | None = None,
    max_delta_tau: float = 10.0,
    compensate_coriolis: bool = False,
    payload: PayloadSpec | None = None,
    closed_loop_hold: bool = True,
    append_stop: bool = False,
    noise_std_q: float = 0.0,
    noise_std_dq: float = 0.0,
    noise_std_tau: float = 0.0,
    seed: int = 0,
) -> RunData:
    """Generate a resting single-axis torque-step Run v2 bundle."""
    _, tau_ff_seq = build_safe_step_profile(
        joint_index=joint_index,
        step_torque_nm=step_torque_nm,
        baseline_s=baseline_s,
        step_duration_s=step_duration_s,
        ramp_down_s=ramp_down_s,
        post_s=post_s,
        dt=dt,
    )
    n_base = int(round(baseline_s / dt))
    n_step = int(round(step_duration_s / dt))
    n_ramp = int(round(ramp_down_s / dt))
    n_total = len(tau_ff_seq)

    arm = default_panda_armature() if armature is None else np.asarray(armature, dtype=np.float64)
    plant = ActuatorPlant(
        PlantConfig(
            robot_model=profile.robot_model,
            dt=dt,
            delay_steps=delay_steps,
            friction_model=friction_model,
            armature=arm,
            friction_params=friction_params,
            payload=payload,
            registered_payload=None,
        )
    )
    plant.reset(q=profile.ready_rad, dq=np.zeros(7))

    lower, upper = get_joint_limits(profile.robot_model)
    kp = DEFAULT_JOINT_STIFFNESS if stiffness is None else np.asarray(stiffness, dtype=np.float64)
    kd = DEFAULT_JOINT_DAMPING if damping is None else np.asarray(damping, dtype=np.float64)
    ctrl = JointImpedanceController(
        JointImpedanceConfig(
            stiffness=kp,
            damping=kd,
            lower_joint_limits=lower,
            upper_joint_limits=upper,
            compensate_coriolis=compensate_coriolis,
            max_delta_tau=max_delta_tau,
        ),
        rb_model=plant.bare_rb if compensate_coriolis else None,
    )

    q_hold = profile.ready_rad.copy()
    dq_zero = np.zeros(7, dtype=np.float64)
    frames: list[dict[str, Any]] = []
    for k in range(n_total):
        ff = tau_ff_seq[k]
        if closed_loop_hold:
            tau_cmd = ctrl.compute_torque(
                plant.q_raw, plant.dq, q_hold, dq_zero, tau_ff=ff, tau_J_d=plant.tau_J_d
            )
        else:
            tau_cmd = ff.copy()
        frames.append(plant.step(tau_cmd, q_ref=q_hold, dq_ref=dq_zero, tau_ff=ff))

    segments: list[dict[str, Any]] = [
        {"id": 1, "role": "baseline", "start": 0, "end": n_base, "contiguous_start": 0, "usable": True},
        {
            "id": 2,
            "role": "step",
            "start": n_base,
            "end": n_base + n_step,
            "contiguous_start": 0,
            "usable": True,
            "joint_index": int(joint_index),
        },
        {
            "id": 3,
            "role": "ramp_down",
            "start": n_base + n_step,
            "end": n_base + n_step + n_ramp,
            "contiguous_start": 0,
            "usable": True,
        },
    ]
    if n_base + n_step + n_ramp < n_total:
        segments.append(
            {
                "id": 4,
                "role": "post",
                "start": n_base + n_step + n_ramp,
                "end": n_total,
                "contiguous_start": 0,
                "usable": True,
            }
        )

    if append_stop:
        stop_start = len(frames)
        stop_ctrl = TorqueStopController(
            damping=kd,
            ramp_duration=0.1,
            velocity_epsilon=0.01,
            max_duration=1.0,
            compensate_coriolis=compensate_coriolis,
            max_delta_tau=max_delta_tau,
            rb_model=plant.bare_rb if compensate_coriolis else None,
            dt=dt,
        )
        stop_ctrl.reset(plant.tau_J_d)
        while not stop_ctrl.motion_finished:
            tau_cmd = stop_ctrl.compute_torque(plant.q_raw, plant.dq, tau_J_d=plant.tau_J_d)
            frames.append(plant.step(tau_cmd))
        segments.append(
            {
                "id": len(segments) + 1,
                "role": "stop",
                "start": stop_start,
                "end": len(frames),
                "contiguous_start": 0,
                "usable": True,
            }
        )

    polarity = "pos" if step_torque_nm >= 0.0 else "neg"
    meta = {
        "experiment_id": f"synthetic-step-j{joint_index + 1}-{polarity}-L{delay_steps}",
        "source": "synthetic",
        "profile": profile.name,
        "robot_model": profile.robot_model,
        "split": "training",
        "role": "step",
        "joint_index": int(joint_index),
        "step_torque_nm": float(step_torque_nm),
        "closed_loop_hold": bool(closed_loop_hold),
        "compensate_coriolis": bool(compensate_coriolis),
        "friction": None,
        "max_delta_tau": float(max_delta_tau),
        "noise_std_q": float(noise_std_q),
        "noise_std_dq": float(noise_std_dq),
        "noise_std_tau": float(noise_std_tau),
        "seed": int(seed),
        "ground_truth": {
            "delay_steps": int(delay_steps),
            "delay_s": float(delay_steps * dt),
            "friction_model": friction_model,
            "armature": arm.tolist(),
        },
    }
    run = frames_to_run_data(frames, meta=meta, segments=segments)
    _apply_noise(
        run.arrays,
        noise_std_q=noise_std_q,
        noise_std_dq=noise_std_dq,
        noise_std_tau=noise_std_tau,
        rng=np.random.default_rng(seed),
    )
    return _validate_or_raise(run)


def generate_fourier_run(
    profile: RobotProfile,
    *,
    delay_steps: int = 2,
    duration_s: float = 8.0,
    dt: float = 0.001,
    amplitude: float = 0.22,
    num_harmonics: int = 5,
    friction_model: FrictionModelName = "M1",
    friction_params: dict[str, Any] | None = None,
    armature: np.ndarray | None = None,
    stiffness: np.ndarray | None = None,
    damping: np.ndarray | None = None,
    max_delta_tau: float = 10.0,
    compensate_coriolis: bool = False,
    payload: PayloadSpec | None = None,
    noise_std_q: float = 0.0,
    noise_std_dq: float = 0.0,
    noise_std_tau: float = 0.0,
    seed: int = 42,
) -> RunData:
    """Generate a smooth 7-DOF Fourier excitation Run v2 bundle."""
    lower, upper = get_joint_limits(profile.robot_model)
    _, q_d, dq_d, _ = build_fourier_trajectory(
        profile.ready_rad,
        duration_s=duration_s,
        dt=dt,
        amplitude=amplitude,
        num_harmonics=num_harmonics,
        seed=seed,
        lower_limits=lower + 0.05,
        upper_limits=upper - 0.05,
    )
    arm = default_panda_armature() if armature is None else np.asarray(armature, dtype=np.float64)
    f_params = default_m1_friction_params() if (friction_model == "M1" and friction_params is None) else friction_params
    plant = ActuatorPlant(
        PlantConfig(
            robot_model=profile.robot_model,
            dt=dt,
            delay_steps=delay_steps,
            friction_model=friction_model,
            armature=arm,
            friction_params=f_params,
            payload=payload,
            registered_payload=None,
        )
    )
    plant.reset(q=profile.ready_rad, dq=np.zeros(7))

    kp = DEFAULT_JOINT_STIFFNESS if stiffness is None else np.asarray(stiffness, dtype=np.float64)
    kd = DEFAULT_JOINT_DAMPING if damping is None else np.asarray(damping, dtype=np.float64)
    ctrl = JointImpedanceController(
        JointImpedanceConfig(
            stiffness=kp,
            damping=kd,
            lower_joint_limits=lower,
            upper_joint_limits=upper,
            compensate_coriolis=compensate_coriolis,
            max_delta_tau=max_delta_tau,
        ),
        rb_model=plant.bare_rb if compensate_coriolis else None,
    )

    frames = []
    for k in range(len(q_d)):
        tau_cmd = ctrl.compute_torque(
            plant.q_raw, plant.dq, q_d[k], dq_d[k], tau_J_d=plant.tau_J_d
        )
        frames.append(plant.step(tau_cmd, q_ref=q_d[k], dq_ref=dq_d[k]))

    meta = {
        "experiment_id": f"synthetic-fourier-L{delay_steps}-seed{seed}",
        "source": "synthetic",
        "profile": profile.name,
        "robot_model": profile.robot_model,
        "split": "training",
        "role": "train",
        "compensate_coriolis": bool(compensate_coriolis),
        "friction": None,
        "max_delta_tau": float(max_delta_tau),
        "amplitude_rad": float(amplitude),
        "num_harmonics": int(num_harmonics),
        "noise_std_q": float(noise_std_q),
        "noise_std_dq": float(noise_std_dq),
        "noise_std_tau": float(noise_std_tau),
        "seed": int(seed),
        "ground_truth": {
            "delay_steps": int(delay_steps),
            "delay_s": float(delay_steps * dt),
            "friction_model": friction_model,
            "armature": arm.tolist(),
        },
    }
    segments = [
        {"id": 1, "role": "fourier", "start": 0, "end": len(frames), "contiguous_start": 0, "usable": True}
    ]
    run = frames_to_run_data(frames, meta=meta, segments=segments)
    _apply_noise(
        run.arrays,
        noise_std_q=noise_std_q,
        noise_std_dq=noise_std_dq,
        noise_std_tau=noise_std_tau,
        rng=np.random.default_rng(seed + 1000),
    )
    return _validate_or_raise(run)


def generate_chirp_run(
    profile: RobotProfile,
    joint_index: int = 3,
    *,
    delay_steps: int = 2,
    amplitude_nm: float = 4.0,
    f_start_hz: float = 1.0,
    f_end_hz: float = 25.0,
    duration_s: float = 12.0,
    baseline_s: float = 0.5,
    taper_s: float = 0.25,
    dt: float = 0.001,
    friction_model: FrictionModelName = "M1",
    friction_params: dict[str, Any] | None = None,
    armature: np.ndarray | None = None,
    stiffness_scale: float = 0.05,
    damping_scale: float = 0.05,
    max_delta_tau: float = 10.0,
    payload: PayloadSpec | None = None,
    noise_std_dq: float = 0.0,
    seed: int = 7,
) -> RunData:
    """Generate a single-axis log-chirp Run v2 bundle for FRF latency cross-validation."""
    _, tau_ff_seq = build_chirp_torque_profile(
        joint_index=joint_index,
        amplitude_nm=amplitude_nm,
        f_start_hz=f_start_hz,
        f_end_hz=f_end_hz,
        duration_s=duration_s,
        baseline_s=baseline_s,
        taper_s=taper_s,
        dt=dt,
    )
    arm = default_panda_armature() if armature is None else np.asarray(armature, dtype=np.float64)
    if friction_model == "M1" and friction_params is None:
        # Linear viscous damping preserves high coherence for FRF validation.
        f_params: dict[str, Any] | None = {
            "coulomb": np.zeros(7, dtype=np.float64),
            "viscous": default_m1_friction_params()["viscous"],
        }
    else:
        f_params = friction_params

    plant = ActuatorPlant(
        PlantConfig(
            robot_model=profile.robot_model,
            dt=dt,
            delay_steps=delay_steps,
            friction_model=friction_model,
            armature=arm,
            friction_params=f_params,
            payload=payload,
            registered_payload=None,
        )
    )
    plant.reset(q=profile.ready_rad, dq=np.zeros(7))

    lower, upper = get_joint_limits(profile.robot_model)
    ctrl = JointImpedanceController(
        JointImpedanceConfig(
            stiffness=DEFAULT_JOINT_STIFFNESS * stiffness_scale,
            damping=DEFAULT_JOINT_DAMPING * damping_scale,
            lower_joint_limits=lower,
            upper_joint_limits=upper,
            compensate_coriolis=False,
            max_delta_tau=max_delta_tau,
        )
    )

    q_hold = profile.ready_rad.copy()
    dq_zero = np.zeros(7, dtype=np.float64)
    frames = []
    for k in range(len(tau_ff_seq)):
        ff = tau_ff_seq[k]
        tau_cmd = ctrl.compute_torque(
            plant.q_raw, plant.dq, q_hold, dq_zero, tau_ff=ff, tau_J_d=plant.tau_J_d
        )
        frames.append(plant.step(tau_cmd, q_ref=q_hold, dq_ref=dq_zero, tau_ff=ff))

    n_base = int(round(baseline_s / dt))
    meta = {
        "experiment_id": f"synthetic-chirp-j{joint_index + 1}-L{delay_steps}",
        "source": "synthetic",
        "profile": profile.name,
        "robot_model": profile.robot_model,
        "split": "validation",
        "role": "chirp_frf",
        "joint_index": int(joint_index),
        "amplitude_nm": float(amplitude_nm),
        "f_start_hz": float(f_start_hz),
        "f_end_hz": float(f_end_hz),
        "compensate_coriolis": False,
        "friction": None,
        "noise_std_dq": float(noise_std_dq),
        "seed": int(seed),
        "ground_truth": {
            "delay_steps": int(delay_steps),
            "delay_s": float(delay_steps * dt),
            "friction_model": friction_model,
            "armature": arm.tolist(),
        },
    }
    segments = [
        {"id": 1, "role": "baseline", "start": 0, "end": n_base, "contiguous_start": 0, "usable": True},
        {
            "id": 2,
            "role": "chirp",
            "start": n_base,
            "end": len(frames),
            "contiguous_start": 0,
            "usable": True,
            "joint_index": int(joint_index),
        },
    ]
    run = frames_to_run_data(frames, meta=meta, segments=segments)
    _apply_noise(
        run.arrays,
        noise_std_q=0.0,
        noise_std_dq=noise_std_dq,
        noise_std_tau=0.0,
        rng=np.random.default_rng(seed + 2000),
    )
    return _validate_or_raise(run)


def generate_bidirectional_pulse_run(
    profile: RobotProfile,
    joint_index: int = 3,
    *,
    pulse_nm: float = 2.0,
    delay_steps: int = 2,
    pulse_s: float = 0.25,
    pause_s: float = 0.15,
    tail_s: float = 0.20,
    dt: float = 0.001,
    friction_model: FrictionModelName = "M0",
    friction_params: dict[str, Any] | None = None,
    armature: np.ndarray | None = None,
) -> RunData:
    """Generate a bare bidirectional torque-pulse run showcasing M0/M1/M3 friction physics."""
    n_pulse = int(round(pulse_s / dt))
    n_pause = int(round(pause_s / dt))
    n_tail = int(round(tail_s / dt))
    n_total = n_pulse + n_pause + n_pulse + n_tail

    tau_seq = np.zeros((n_total, 7), dtype=np.float64)
    tau_seq[:n_pulse, joint_index] = float(pulse_nm)
    s2 = n_pulse + n_pause
    tau_seq[s2 : s2 + n_pulse, joint_index] = -float(pulse_nm)

    arm = default_panda_armature() if armature is None else np.asarray(armature, dtype=np.float64)
    plant = ActuatorPlant(
        PlantConfig(
            robot_model=profile.robot_model,
            dt=dt,
            delay_steps=delay_steps,
            friction_model=friction_model,
            armature=arm,
            friction_params=friction_params,
            payload=None,
            registered_payload=None,
        )
    )
    plant.reset(q=profile.ready_rad, dq=np.zeros(7))

    frames = [plant.step(tau_seq[k], tau_ff=tau_seq[k]) for k in range(n_total)]
    meta = {
        "experiment_id": f"synthetic-bipulse-{friction_model}-j{joint_index + 1}",
        "source": "synthetic",
        "profile": profile.name,
        "robot_model": profile.robot_model,
        "split": "diagnostic",
        "role": "friction_demo",
        "joint_index": int(joint_index),
        "pulse_nm": float(pulse_nm),
        "ground_truth": {
            "delay_steps": int(delay_steps),
            "friction_model": friction_model,
            "armature": arm.tolist(),
        },
    }
    segments = [
        {"id": 1, "role": "pos_pulse", "start": 0, "end": n_pulse, "contiguous_start": 0, "usable": True},
        {"id": 2, "role": "pause", "start": n_pulse, "end": s2, "contiguous_start": 0, "usable": True},
        {"id": 3, "role": "neg_pulse", "start": s2, "end": s2 + n_pulse, "contiguous_start": 0, "usable": True},
        {"id": 4, "role": "tail", "start": s2 + n_pulse, "end": n_total, "contiguous_start": 0, "usable": True},
    ]
    return _validate_or_raise(frames_to_run_data(frames, meta=meta, segments=segments))


def generate_paired_dwell_runs(
    profile: RobotProfile,
    payload: PayloadSpec,
    *,
    noise_std_tau: float = 0.01,
    bias_torque_nm: np.ndarray | None = None,
    seed: int = 42,
) -> tuple[RunData, RunData]:
    """Generate paired bidirectional bare and loaded static dwell Runs (11 poses x +/-1)."""
    from franka_twin.sim.dynamics import RigidBodyModel

    payload.validate()
    rng = np.random.default_rng(seed)
    offsets_deg = np.asarray(profile.raw["dwell_poses_deg"], dtype=np.float64)
    if offsets_deg.ndim != 2 or offsets_deg.shape[1] != 7:
        raise ValueError("profile requires dwell_poses_deg of shape (K, 7)")
    bias = np.zeros(7, dtype=np.float64) if bias_torque_nm is None else np.asarray(bias_torque_nm, dtype=np.float64)
    rb_bare = RigidBodyModel(profile.robot_model)
    rb_loaded = RigidBodyModel(profile.robot_model, payload=payload)

    dt = 0.001
    dwell_len = 200  # 200 ms steady dwell (>= 150 ms steady window)
    q_err_mag = 1.5e-4  # simulated approach hysteresis offset

    def _build_one(rb: RigidBodyModel, run_id: str, is_loaded: bool) -> RunData:
        t_list, q_list, dq_list, tau_list = [], [], [], []
        segments: list[dict[str, Any]] = []
        cursor = 0
        for pid, off_deg in enumerate(offsets_deg):
            q_target = profile.ready_rad + np.deg2rad(off_deg)
            for approach_dir in (1, -1):
                # Slight directional rest offset from stiction; bare/loaded differ realistically
                q_actual = q_target - approach_dir * q_err_mag * (1.2 if is_loaded else 0.8)
                tau_true = rb.gravity(q_actual) + bias
                q_block = np.repeat(q_actual[None, :], dwell_len, axis=0)
                dq_block = np.zeros((dwell_len, 7), dtype=np.float64)
                tau_block = np.repeat(tau_true[None, :], dwell_len, axis=0)
                if noise_std_tau > 0.0:
                    tau_block = tau_block + rng.normal(0.0, noise_std_tau, tau_block.shape)
                t_block = np.arange(cursor, cursor + dwell_len, dtype=np.float64) * dt
                t_list.append(t_block)
                q_list.append(q_block)
                dq_list.append(dq_block)
                tau_list.append(tau_block)
                segments.append(
                    {
                        "id": len(segments) + 1,
                        "role": "dwell",
                        "pair_id": f"pose_{pid:02d}",
                        "approach_dir": int(approach_dir),
                        "target_q": q_target.tolist(),
                        "start": cursor,
                        "end": cursor + dwell_len,
                        "contiguous_start": cursor,
                        "usable": True,
                    }
                )
                cursor += dwell_len

        t_abs = np.concatenate(t_list)
        n = len(t_abs)
        zeros7 = np.zeros((n, 7), dtype=np.float64)
        arrays = {
            "t_abs": t_abs,
            "t_rel": t_abs.copy(),
            "dt": np.full(n, dt, dtype=np.float64),
            "t_robot_ms": np.rint(t_abs * 1000.0).astype(np.int64),
            "q": np.vstack(q_list),
            "dq": np.vstack(dq_list),
            "tau_J": np.vstack(tau_list),
            "tau_cmd": zeros7,
            "m_ee": np.zeros(n, dtype=np.float64),
            "m_load": np.zeros(n, dtype=np.float64),
            "m_total": np.zeros(n, dtype=np.float64),
            "success_rate": np.ones(n, dtype=np.float64),
            "robot_mode": np.full(n, 2, dtype=np.int32),
        }
        inertia_mat = np.asarray(payload.inertia_col_major, dtype=np.float64).reshape(3, 3, order="F")
        meta = {
            "experiment_id": run_id,
            "source": "synthetic",
            "profile": profile.name,
            "robot_model": profile.robot_model,
            "role": "dwells",
            "loaded": bool(is_loaded),
            "noise_std_tau": float(noise_std_tau),
            "ground_truth": (
                {
                    "mass_kg": float(payload.mass_kg),
                    "com_flange_m": list(payload.com_m),
                    "inertia_flange_3x3": inertia_mat.tolist(),
                }
                if is_loaded
                else {"mass_kg": 0.0}
            ),
        }
        return _validate_or_raise(RunData(meta=meta, segments=segments, arrays=arrays))

    bare = _build_one(rb_bare, f"synthetic-bare-dwells-s{seed}", False)
    loaded = _build_one(rb_loaded, f"synthetic-loaded-dwells-s{seed}", True)
    return bare, loaded


def generate_inertia_wrist_run(
    profile: RobotProfile,
    payload: PayloadSpec,
    *,
    duration_s: float = 6.0,
    dt: float = 0.001,
    noise_std_tau: float = 0.0,
    seed: int = 10,
    experiment_id: str | None = None,
) -> RunData:
    """Generate a high-wrist-acceleration loaded Run aligned with §4.3 discrete regression."""
    from franka_twin.ident.payload import build_inertia_wrist_trajectory
    from franka_twin.sim.dynamics import RigidBodyModel

    payload.validate()
    lower, upper = get_joint_limits(profile.robot_model)
    t, q, dq, _ = build_inertia_wrist_trajectory(
        profile.ready_rad,
        duration_s=duration_s,
        dt=dt,
        seed=seed,
        lower_limits=lower + 0.05,
        upper_limits=upper - 0.05,
    )
    rb_loaded = RigidBodyModel(profile.robot_model, payload=payload)
    n = len(t)
    # Match §4.3 discrete window sum M_k (v_{k+1} - v_k) + h (c_k + g_k) exactly at each tick.
    tau_j = np.zeros((n, 7), dtype=np.float64)
    for k in range(n - 1):
        ddq_k = (dq[k + 1] - dq[k]) / dt
        tau_j[k] = rb_loaded.inverse_dynamics(q[k], dq[k], ddq_k)
    tau_j[-1] = rb_loaded.gravity(q[-1])
    if noise_std_tau > 0.0:
        rng = np.random.default_rng(seed + 5000)
        tau_j = tau_j + rng.normal(0.0, noise_std_tau, tau_j.shape)

    inertia_mat = np.asarray(payload.inertia_col_major, dtype=np.float64).reshape(3, 3, order="F")
    arrays = {
        "t_abs": t,
        "t_rel": t.copy(),
        "dt": np.full(n, dt, dtype=np.float64),
        "t_robot_ms": np.rint(t * 1000.0).astype(np.int64),
        "q": q,
        "dq": dq,
        "tau_J": tau_j,
        "tau_cmd": np.zeros((n, 7), dtype=np.float64),
        "m_ee": np.zeros(n, dtype=np.float64),
        "m_load": np.zeros(n, dtype=np.float64),
        "m_total": np.zeros(n, dtype=np.float64),
        "success_rate": np.ones(n, dtype=np.float64),
        "robot_mode": np.full(n, 2, dtype=np.int32),
    }
    meta = {
        "experiment_id": experiment_id or f"synthetic-inertia-wrist-s{seed}",
        "source": "synthetic",
        "profile": profile.name,
        "robot_model": profile.robot_model,
        "role": "inertia_wrist",
        "noise_std_tau": float(noise_std_tau),
        "ground_truth": {
            "mass_kg": float(payload.mass_kg),
            "com_flange_m": list(payload.com_m),
            "inertia_flange_3x3": inertia_mat.tolist(),
        },
    }
    segments = [
        {"id": 1, "role": "inertia_wrist", "start": 0, "end": n, "contiguous_start": 0, "usable": True}
    ]
    return _validate_or_raise(RunData(meta=meta, segments=segments, arrays=arrays))


def generate_m2_calibration_session(
    session_dir: str | Path,
    *,
    delay_steps: int = 2,
    true_friction_model: FrictionModelName = "M3",
    seed: int = 42,
    overwrite: bool = True,
) -> Path:
    """Generate a complete offline M2 calibration session directory on disk."""
    from pathlib import Path as _Path

    from franka_twin.core.profile import load_profile
    from franka_twin.core.run import save_run

    repo_root = _Path(__file__).resolve().parents[3]
    gripper = load_profile(repo_root / "configs" / "dm4310_d435i.yaml")
    out = _Path(session_dir)
    out.mkdir(parents=True, exist_ok=True)

    true_payload = cad_scaled_dm4310_payload(0.757501)
    true_arm = default_panda_armature()
    if true_friction_model == "M3":
        true_fparams = default_m3_friction_params()
    elif true_friction_model == "M1":
        true_fparams = default_m1_friction_params()
    else:
        true_fparams = None

    kp = DEFAULT_JOINT_STIFFNESS.copy()
    kd = DEFAULT_JOINT_DAMPING.copy()

    def _tag_ctrl(run: RunData, exp_id: str, split: str, role: str) -> RunData:
        run.meta.update(
            experiment_id=exp_id,
            split=split,
            role=role,
            reference_active=True,
            stiffness=kp.tolist(),
            damping=kd.tolist(),
        )
        return run

    # 1. Paired bare & loaded dwells
    bare_dwells, loaded_dwells = generate_paired_dwell_runs(
        gripper, true_payload, noise_std_tau=0.01, seed=seed
    )
    save_run(out / "bare_dwells", bare_dwells, overwrite=overwrite)
    save_run(out / "loaded_dwells", loaded_dwells, overwrite=overwrite)

    # 2. Resting torque step & chirp FRF for latency ID
    step_run = generate_step_run(
        gripper,
        joint_index=3,
        step_torque_nm=3.0,
        delay_steps=delay_steps,
        friction_model="M0",
        max_delta_tau=10.0,
        payload=true_payload,
        noise_std_dq=3e-4,
        seed=seed + 10,
    )
    save_run(out / "step_j4", step_run, overwrite=overwrite)

    chirp_run = generate_chirp_run(
        gripper,
        joint_index=3,
        delay_steps=delay_steps,
        amplitude_nm=4.0,
        f_start_hz=1.0,
        f_end_hz=25.0,
        duration_s=10.0,
        friction_model="M1",
        friction_params={
            "coulomb": np.zeros(7, dtype=np.float64),
            "viscous": default_m1_friction_params()["viscous"],
        },
        payload=true_payload,
        noise_std_dq=4e-4,
        seed=seed + 20,
    )
    save_run(out / "chirp_j4", chirp_run, overwrite=overwrite)

    # 3. Four strictly disjoint 7-DOF Fourier runs (train_slow, train_fast, val_select, test_final)
    splits_cfg = [
        ("03_fourier_train_slow", "training", "train", 8.0, 0.25, seed + 101),
        ("04_fourier_train_fast", "training", "train", 5.0, 0.30, seed + 102),
        ("05_fourier_val_select", "validation", "val_select", 6.0, 0.26, seed + 103),
        ("06_fourier_test_final", "validation", "test_final", 6.0, 0.28, seed + 104),
    ]
    for name, split, role, dur, amp, sd in splits_cfg:
        run = generate_fourier_run(
            gripper,
            delay_steps=delay_steps,
            duration_s=dur,
            amplitude=amp,
            friction_model=true_friction_model,
            friction_params=true_fparams,
            armature=true_arm,
            payload=true_payload,
            stiffness=kp,
            damping=kd,
            max_delta_tau=10.0,
            noise_std_dq=2e-4,
            noise_std_tau=0.01,
            seed=sd,
        )
        run = _tag_ctrl(run, name, split, role)
        save_run(out / name, run, overwrite=overwrite)

    # 4. Wrist-optimized dynamic inertia runs (train & validation)
    w_train = generate_inertia_wrist_run(
        gripper, true_payload, duration_s=5.0, noise_std_tau=0.0, seed=seed + 201, experiment_id="inertia_wrist_train"
    )
    w_val = generate_inertia_wrist_run(
        gripper, true_payload, duration_s=5.0, noise_std_tau=0.0, seed=seed + 202, experiment_id="inertia_wrist_val"
    )
    save_run(out / "inertia_wrist_train", w_train, overwrite=overwrite)
    save_run(out / "inertia_wrist_val", w_val, overwrite=overwrite)
    return out
