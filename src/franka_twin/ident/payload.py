"""Offline flange payload identification from paired dwells and link-side impulses."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from hashlib import sha256
from typing import NamedTuple

import mujoco as mj
import numpy as np
from scipy.signal import butter, sosfiltfilt

from franka_twin.core.run import REQUIRED_KEYS, RunData, check_run_continuity, validate_run
from franka_twin.ident.friction import assert_disjoint_splits
from franka_twin.robot.safety import (
    PayloadSpec,
    RobotModel,
    assert_bare_desk_load,
    get_joint_limits,
)
from franka_twin.sim.dynamics import (
    DM4310_D435I_CAD_REF_MASS_KG,
    PANDA_ATTACHMENT_TO_FLANGE_Z_DEG,
    RigidBodyModel,
    inertia_3x3_to_mj_fullinertia,
    rot_z,
)


@dataclass(frozen=True)
class PayloadIdentificationResult:
    """Identified flange-frame payload parameters and validation diagnostics."""

    mass_kg: float
    com_flange_m: np.ndarray
    inertia_flange_3x3: np.ndarray
    inertia_source: str
    paired_bare: bool
    heldout_gravity_rms_nm: float
    condition_number: float | None = None
    loo_mass_std_kg: float | None = None
    loo_com_std_m: np.ndarray | None = None
    bidir_half_diff_rms_nm: float | None = None
    heldout_zero_rms_nm: float | None = None
    heldout_origin_com_rms_nm: float | None = None
    per_joint_heldout_rms_nm: np.ndarray | None = None
    dynamic_inertia_accepted: bool | None = None
    dynamic_inertia_reason: str | None = None
    warnings: list[str] = field(default_factory=list)
    static_accepted: bool = True

    def to_payload_spec(self) -> PayloadSpec:
        """Export the COM tensor in column-major order after physical checks."""
        spec = PayloadSpec(
            self.mass_kg,
            tuple(map(float, self.com_flange_m)),
            tuple(map(float, np.asarray(self.inertia_flange_3x3).reshape(9, order="F"))),
        )
        spec.validate()
        return spec


def _second_moment(inertia: np.ndarray) -> np.ndarray:
    return 0.5 * np.trace(inertia) * np.eye(3) - inertia


_MIN_SECOND_MOMENT = 1e-9


def project_physical_inertia(
    I_3x3: np.ndarray, *, min_second_moment=_MIN_SECOND_MOMENT
) -> np.ndarray:
    """Project the second mass moment into the strictly positive definite cone."""
    mat = np.asarray(I_3x3, dtype=float)
    if mat.shape != (3, 3) or not np.isfinite(mat).all():
        raise ValueError("Expected a finite 3x3 inertia")
    if not np.isfinite(min_second_moment) or min_second_moment < 0:
        raise ValueError("min_second_moment must be finite and nonnegative")
    values, axes = np.linalg.eigh(_second_moment((mat + mat.T) / 2))
    # Leave room for roundoff in both reconstructions and the strict publication test.
    floor = min_second_moment + 1e-12
    slack = 32 * np.finfo(float).eps * max(floor, values.max())
    second = (axes * np.maximum(values, floor + slack)) @ axes.T
    inertia = np.trace(second) * np.eye(3) - (second + second.T) / 2
    if (
        not np.isfinite(inertia).all()
        or np.linalg.eigvalsh(inertia)[0] <= 0
        or np.linalg.eigvalsh(_second_moment(inertia))[0] <= floor
    ):
        raise ValueError("Inertia projection failed the physical consistency check")
    return inertia


def sphere_inertia_prior(mass_kg: float, radius_m=0.045) -> np.ndarray:
    """Uniform solid sphere, about its center of mass."""
    if not np.isfinite([mass_kg, radius_m]).all() or mass_kg <= 0 or radius_m <= 0:
        raise ValueError("Expected positive finite mass and radius")
    return 0.4 * mass_kg * radius_m**2 * np.eye(3)


# Recover the nominal CAD tensor from the rounded flange example in §4.3.
_CAD_INERTIA_F = (
    np.array([[1665, -127, 193], [-127, 1737, -150], [193, -150, 1282]])
    * 1e-6
    * (DM4310_D435I_CAD_REF_MASS_KG / 0.757501)
)


def cad_dm4310_d435i_inertia_prior(mass_kg: float, *, frame="flange") -> np.ndarray:
    """DM4310, dual pts_2_0 and D435i at zero opening, about the assembly COM."""
    if not np.isfinite(mass_kg) or mass_kg <= 0:
        raise ValueError("Expected positive finite mass")
    inertia = _CAD_INERTIA_F * (mass_kg / DM4310_D435I_CAD_REF_MASS_KG)
    if frame == "flange":
        return inertia
    if frame == "attachment":
        rotation = rot_z(PANDA_ATTACHMENT_TO_FLANGE_Z_DEG)
        return rotation.T @ inertia @ rotation
    raise ValueError("frame must be flange or attachment")


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def _seven(value, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (7,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be a finite seven-vector")
    return vector


def _validate_data(run: RunData, dt: float, *, continuous: bool, allow_nonzero=False):
    # In-memory synthetic Runs acquire a schema version on save_run.
    validate_run(
        run,
        check_schema_version="schema_version" in run.meta,
        check_continuity=continuous,
        dt_nominal=dt,
    ).raise_for_errors()
    keys = ("m_ee", "m_load", "m_total")
    if allow_nonzero and not any(k in run.arrays for k in keys):
        return
    if not all(k in run.arrays for k in keys):
        raise ValueError("Expected all three mass channels m_ee, m_load, m_total")
    for masses in zip(*(run.arrays[k] for k in keys), strict=True):
        assert_bare_desk_load(*masses, allow_nonzero=allow_nonzero)


@dataclass(frozen=True)
class DwellObservation:
    run_id: str
    pair_id: str | int
    approach_dir: int
    target_q: np.ndarray
    q_mean: np.ndarray
    tau_J_mean: np.ndarray


@dataclass(frozen=True)
class PairedDwellPose:
    """All direction tuples are ordered (+1, -1). Keep both actual bare poses for g0."""

    pair_id: str | int
    bare: tuple[DwellObservation, DwellObservation]
    loaded: tuple[DwellObservation, DwellObservation]
    bare_post: tuple[DwellObservation, DwellObservation] | None = None
    bare_pre_post_rms_nm: float | None = None

    def bare_residual(self, index: int, rb: RigidBodyModel) -> np.ndarray:
        refs = [self.bare[index]]
        if self.bare_post is not None:
            refs.append(self.bare_post[index])
        return np.mean([obs.tau_J_mean - rb.gravity(obs.q_mean) for obs in refs], axis=0)


def _check_key(pair_id, direction):
    if (
        not isinstance(pair_id, (str, int, np.integer))
        or isinstance(pair_id, bool)
        or not str(pair_id).strip()
    ):
        raise ValueError("A dwell requires a nonempty pair_id")
    if isinstance(direction, (bool, np.bool_)) or direction not in (-1, 1):
        raise ValueError("A dwell requires approach_dir equal to +1 or -1")


def extract_dwell_observations(
    run: RunData,
    *,
    steady_window_s=0.15,
    max_ptp_rad=4.5e-4,
    max_vel_rad_s=0.003,
    dt_nominal=0.001,
    allow_nonzero_load=False,
    allow_packet_drops=False,
) -> list[DwellObservation]:
    """Extract the last steady window of each usable dwell in acquisition order."""
    _validate_data(
        run,
        dt_nominal,
        continuous=not allow_packet_drops,
        allow_nonzero=allow_nonzero_load,
    )
    blocks = [(0, run.num_samples)]
    if allow_packet_drops:
        from franka_twin.ident.latency import _consistent_clock_blocks

        blocks, _ = _consistent_clock_blocks(
            run.num_samples,
            run.arrays.get("t_abs"),
            run.arrays.get("dt"),
            run.arrays.get("t_robot_ms"),
            dt_nominal,
            1e-7,
        )
    run_id = run.meta.get("run_id", run.meta.get("experiment_id"))
    if run_id is None or not str(run_id).strip():
        raise ValueError("Dwell Run requires run_id or experiment_id")
    if (
        not np.isfinite([steady_window_s, max_ptp_rad, max_vel_rad_s]).all()
        or min(max_ptp_rad, max_vel_rad_s) < 0
    ):
        raise ValueError("Invalid steady window or dwell thresholds")
    length = round(steady_window_s / dt_nominal)
    if length < 40:
        raise ValueError("Steady window requires at least 40 samples")
    observations = []
    used = np.zeros(run.num_samples, dtype=bool)
    for seg in run.segments:
        if seg.get("role") != "dwell" or not seg.get("usable", True):
            continue
        pair_id, direction = seg.get("pair_id"), seg.get("approach_dir")
        _check_key(pair_id, direction)
        target = _seven(seg.get("target_q"), "target_q")
        start, end = seg.get("start"), seg.get("end")
        if start is None or end is None or end - start < length:
            raise ValueError(f"Dwell {pair_id} missing bounds or too short")
        if not allow_packet_drops:
            tail = slice(end - length, end)
        else:
            tail = None
            for a, b in reversed(blocks):
                lo, hi = max(start, a), min(end, b)
                if hi - lo >= length:
                    tail = slice(hi - length, hi)
                    break
            if tail is None:
                raise ValueError(
                    f"Dwell {pair_id} has no contiguous {length}-sample steady window"
                )
        if used[tail].any():
            raise ValueError("Overlapping dwell observations")
        used[tail] = True
        q, dq, tau = (np.asarray(run.arrays[k])[tail] for k in ("q", "dq", "tau_J"))
        if np.any(np.ptp(q, axis=0) > max_ptp_rad):
            raise ValueError(f"Dwell {pair_id} exceeds position peak-to-peak threshold")
        # All centered 40-sample windows fully supported by the steady tail.
        smooth = np.lib.stride_tricks.sliding_window_view(dq, 40, axis=0).mean(axis=-1)
        if np.any(np.abs(smooth) > max_vel_rad_s):
            raise ValueError(f"Dwell {pair_id} exceeds smoothed velocity threshold")
        observations.append(
            DwellObservation(
                str(run_id), pair_id, direction, target.copy(), q.mean(axis=0), tau.mean(axis=0)
            )
        )
    return observations


def _index_dwells(observations: Iterable[DwellObservation]):
    index = {}
    for obs in observations:
        _check_key(obs.pair_id, obs.approach_dir)
        _seven(obs.q_mean, "q_mean")
        _seven(obs.tau_J_mean, "tau_J_mean")
        _seven(obs.target_q, "target_q")
        directions = index.setdefault(obs.pair_id, {})
        if obs.approach_dir in directions:
            raise ValueError(f"Duplicate direction for pair_id {obs.pair_id}")
        directions[obs.approach_dir] = obs
    if not index or any(len(directions) != 2 for directions in index.values()):
        raise ValueError("Missing dwell or missing direction for pair_id")
    return {key: (d[1], d[-1]) for key, d in index.items()}


def pair_bare_and_loaded_dwells(
    bare_obs: Sequence[DwellObservation],
    loaded_obs: Sequence[DwellObservation],
    *,
    target_tol_rad=1e-6,
    bare_obs_post: Sequence[DwellObservation] | None = None,
) -> list[PairedDwellPose]:
    """Match complete bidirectional targets. Never match on measured joint angles."""
    if not np.isfinite(target_tol_rad) or target_tol_rad < 0:
        raise ValueError("Invalid target tolerance")
    groups = [bare_obs, loaded_obs]
    if bare_obs_post is not None:
        groups.append(bare_obs_post)
    seen_runs = set()
    seen_objects = set()
    indices = []
    for group in groups:
        index = _index_dwells(group)
        if indices and index.keys() != indices[0].keys():
            raise ValueError("Missing pair_id between bare and loaded Runs")
        run_ids = {o.run_id for o in group}
        objects = {id(o) for o in group}
        if seen_runs & run_ids or seen_objects & objects:
            raise ValueError("Self-pairing by run_id or observation is forbidden")
        seen_runs.update(run_ids)
        seen_objects.update(objects)
        indices.append(index)
    poses = []
    for key, bare in indices[0].items():
        targets = np.stack([o.target_q for index in indices for o in index[key]])
        if np.any(np.ptp(targets, axis=0) > target_tol_rad):
            raise ValueError(f"Inconsistent frozen target_q for pair_id {key}")
        post = indices[2][key] if bare_obs_post is not None else None
        drift = (
            None
            if post is None
            else _rms(np.stack([a.tau_J_mean - b.tau_J_mean for a, b in zip(bare, post)]))
        )
        poses.append(PairedDwellPose(key, bare, indices[1][key], post, drift))
    return poses


def _split_poses(ids, train_count, train_pair_ids, heldout_pair_ids):
    if train_pair_ids is None and heldout_pair_ids is None:
        if not isinstance(train_count, (int, np.integer)) or train_count <= 0:
            raise ValueError("train_count must be a positive integer")
        train, heldout = ids[:train_count], ids[train_count:]
    else:
        train = (
            list(train_pair_ids)
            if train_pair_ids is not None
            else [i for i in ids if i not in heldout_pair_ids]
        )
        heldout = (
            list(heldout_pair_ids)
            if heldout_pair_ids is not None
            else [i for i in ids if i not in train]
        )
    if (
        not train
        or not heldout
        or len(set(train + heldout)) != len(train + heldout)
        or set(train + heldout) != set(ids)
    ):
        raise ValueError("Require nonempty, disjoint train and heldout sets covering all pair_ids")
    return [ids.index(i) for i in train], [ids.index(i) for i in heldout]


def _fit_gravity(design, torque, fixed_mass):
    # Remove the first pose before centering to preserve exact zeros for repeated poses.
    delta = design - design[0]
    matrix = (delta - delta.mean(axis=0)).reshape(-1, 4)
    target = (torque - torque.mean(axis=0)).ravel()
    if fixed_mass is not None:
        target -= matrix[:, 0] * fixed_mass
        matrix = matrix[:, 1:]
    theta, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=None)
    if rank != matrix.shape[1]:
        raise ValueError(f"Gravity regressor rank {rank}, expected {matrix.shape[1]}")
    if fixed_mass is not None:
        theta = np.r_[fixed_mass, theta]
    if not np.isfinite(theta).all() or theta[0] <= 0:
        raise ValueError("Expected positive finite identified mass and finite first moments")
    cond = np.linalg.cond(matrix / np.linalg.norm(matrix, axis=0))
    return theta, float(cond)


def identify_static_payload(
    bare_run: RunData,
    loaded_run: RunData,
    rb_bare: RigidBodyModel,
    *,
    train_count=8,
    train_pair_ids=None,
    heldout_pair_ids=None,
    fixed_mass_kg=None,
    inertia_prior="cad_dm4310_d435i",
    allow_nonzero_load=False,
    allow_packet_drops=False,
    bare_run_post: RunData | None = None,
) -> PayloadIdentificationResult:
    """Fit mass and first moments using complete poses. Score uncentered heldout torques."""
    if fixed_mass_kg is not None and (not np.isfinite(fixed_mass_kg) or fixed_mass_kg <= 0):
        raise ValueError("fixed_mass_kg must be positive and finite")

    def extract(run):
        if run.meta.get("robot_model", rb_bare.robot_model) != rb_bare.robot_model:
            raise ValueError("Inconsistent robot model")
        return extract_dwell_observations(
            run,
            allow_nonzero_load=allow_nonzero_load,
            allow_packet_drops=allow_packet_drops,
        )

    poses = pair_bare_and_loaded_dwells(
        extract(bare_run),
        extract(loaded_run),
        bare_obs_post=None if bare_run_post is None else extract(bare_run_post),
    )
    train, held = _split_poses(
        [p.pair_id for p in poses], train_count, train_pair_ids, heldout_pair_ids
    )

    def targets(indices):
        for i in indices:
            pose = poses[i]
            for obs in (*pose.bare, *pose.loaded, *(pose.bare_post or ())):
                yield obs.target_q

    train_targets = np.stack(list(targets(train)))
    for target in targets(held):
        # Include equality even when subtracting two nonzero angles loses a few ulps.
        if np.any(np.max(np.abs(train_targets - target), axis=1) <= 1e-4 + 1e-15):
            raise ValueError("Train and heldout target_q must be disjoint within 1e-4 rad")
    torque = np.array(
        [
            [
                obs.tau_J_mean - rb_bare.gravity(obs.q_mean) - p.bare_residual(j, rb_bare)
                for j, obs in enumerate(p.loaded)
            ]
            for p in poses
        ]
    )
    design = np.array(
        [[rb_bare.payload_gravity_regressor(obs.q_mean) for obs in p.loaded] for p in poses]
    ).mean(axis=1)
    y = torque.mean(axis=1)
    theta, cond = _fit_gravity(design[train], y[train], fixed_mass_kg)
    mass = float(theta[0])
    warnings = []
    if bare_run_post is not None:
        drift = _rms(np.array([p.bare_pre_post_rms_nm for p in poses]))
        warnings.append(f"Bare pre/post torque difference RMS {drift:.6g} Nm")
    loo_std = None
    estimates = []
    for i in train:
        keep = [j for j in train if j != i]
        try:
            fit, _ = _fit_gravity(design[keep], y[keep], fixed_mass_kg)
        except ValueError as exc:
            warnings.append(f"Leave-one-out unavailable for pair_id {poses[i].pair_id}: {exc}")
            break
        estimates.append(np.r_[fit[0], fit[1:] / fit[0]])
    else:
        loo_std = np.std(estimates, axis=0)

    if inertia_prior == "cad_dm4310_d435i":
        inertia, source = cad_dm4310_d435i_inertia_prior(mass), "prior_cad_approximate"
    elif inertia_prior == "sphere":
        inertia, source = sphere_inertia_prior(mass), "prior_sphere_approximate"
    else:
        raise ValueError(f"Unknown inertia prior {inertia_prior!r}")
    residual = y[held] - design[held] @ theta
    zero = _rms(y[held])
    origin = _rms(y[held] - design[held, :, 0] * mass)
    rms = _rms(residual)
    accepted = bool(np.isfinite(rms) and rms < zero and rms <= origin)
    if not accepted:
        warnings.append("Heldout gravity did not pass both baseline comparisons")
    return PayloadIdentificationResult(
        mass,
        theta[1:] / mass,
        inertia,
        source,
        True,
        rms,
        condition_number=cond,
        loo_mass_std_kg=None if loo_std is None else float(loo_std[0]),
        loo_com_std_m=None if loo_std is None else loo_std[1:],
        bidir_half_diff_rms_nm=_rms((torque[:, 0] - torque[:, 1]) / 2),
        heldout_zero_rms_nm=zero,
        heldout_origin_com_rms_nm=origin,
        per_joint_heldout_rms_nm=np.sqrt(np.mean(residual**2, axis=0)),
        warnings=warnings,
        static_accepted=accepted,
    )


# Symmetric COM tensor basis in the same order as inertia_3x3_to_mj_fullinertia.
_BASIS = np.zeros((6, 3, 3))
for _matrix, (_i, _j) in zip(_BASIS, ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
    _matrix[_i, _j] = _matrix[_j, _i] = 1


class InertiaRegressorMetrics(NamedTuple):
    sigma_min: float
    cond: float


@dataclass(frozen=True)
class DynamicInertiaResult:
    """The payload always contains the selected tensor, including on fallback."""

    payload: PayloadIdentificationResult
    accepted: bool
    reason: str
    rank: int | None = None
    condition_number: float | None = None
    sigma_min: float | None = None
    heldout_rmse_nm: float | None = None
    prior_heldout_rmse_nm: float | None = None
    raw_principal_moments: tuple[float, float, float] | None = None
    projected_floor_count: int = 0

    @property
    def inertia_flange_3x3(self) -> np.ndarray:
        return self.payload.inertia_flange_3x3

    @property
    def inertia_source(self) -> str:
        return self.payload.inertia_source


def _usable_blocks(run: RunData, dt: float):
    """Intersect approved segments and clock blocks, excluding any flagged subinterval."""
    # Minimal in-memory inverse-dynamics trajectories have no command or load
    # telemetry. Recorded Runs, including save_run output, require all three masses.
    analytic = (
        run.meta.keys() == {"run_id", "schema_version"}
        and run.arrays.keys() == set(REQUIRED_KEYS)
        and not np.any(run.arrays["tau_cmd"])
    )
    _validate_data(run, dt, continuous=False, allow_nonzero=analytic)
    clock = check_run_continuity(run.arrays, dt_nominal=dt)
    n = run.num_samples
    usable = np.zeros(n, dtype=bool)
    excluded = np.zeros(n, dtype=bool)
    boundaries = {0, n}
    for segment in run.segments or [{}]:
        a, b = segment.get("start", 0), segment.get("end", n)
        boundaries.update((a, b))
        if segment.get("usable", True):
            usable[a:b] = True
        else:
            excluded[a:b] = True
    for a, b in clock.contiguous_blocks:
        boundaries.update((a, b))
    cuts = sorted(boundaries)
    for a, b in zip(cuts, cuts[1:]):
        if usable[a] and not excluded[a]:
            yield slice(a, b)


def _momentum_windows(mass, v, steps):
    """Sum M_k Δv_k by parts for batched matrices (sample, basis, joint, joint)."""
    m = mass.reshape(-1, steps, *mass.shape[1:])
    velocity = v[:-1].reshape(-1, steps, 7)
    end = np.einsum("nbij,nj->nbi", m[:, -1], v[steps::steps])
    start = np.einsum("nbij,nj->nbi", m[:, 0], velocity[:, 0])
    change = np.einsum("ntbij,ntj->nbi", np.diff(m, axis=1), velocity[:, 1:])
    return end - start - change


def _window_rows(rb, q, v, tau, steps, dt):
    """Build six impulse columns and optionally the measured minus seed impulse."""
    model, data = rb.model, rb.data
    site = model.site("flange").id
    body = model.site_bodyid[site]
    n = len(v) - 1
    jac = np.empty((n, 3, 7))
    jdot_v = np.empty((n, 3))
    jw, djw = np.empty((3, 7)), np.empty((3, 7))
    if tau is not None:
        mass, bias = np.empty((n, 1, 7, 7)), np.empty((n, 7))
    for k in range(n):
        data.qpos[:] = q[k]
        data.qvel[:] = v[k]
        if tau is not None:
            mj.mj_forward(model, data)
            mj.mj_fullM(model, data, mass[k, 0])
            bias[k] = data.qfrc_bias
        else:
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            mj.mj_comVel(model, data)
        mj.mj_jacBody(model, data, None, jw, body)
        mj.mj_jacDot(model, data, None, djw, data.xpos[body], body)
        # The flange site has identity orientation in the terminal link.
        rotation_t = data.xmat[body].reshape(3, 3).T
        jac[k] = rotation_t @ jw
        # d(R.T)/dt @ Jw @ v = -omega_F x omega_F = 0.
        jdot_v[k] = rotation_t @ (djw @ v[k])

    omega = np.einsum("nij,nj->ni", jac, v[:-1])
    angular = np.einsum("bij,nj->nbi", _BASIS, jdot_v)
    angular += np.cross(omega[:, None], np.einsum("bij,nj->nbi", _BASIS, omega))
    c = angular @ jac
    jt = jac.transpose(0, 2, 1)[:, None]
    basis_mass = jt @ (_BASIS @ jac[:, None])
    impulse = _momentum_windows(basis_mass, v, steps)
    impulse += dt * c.reshape(-1, steps, 6, 7).sum(axis=1)
    rows = impulse.transpose(0, 2, 1)
    if tau is not None:
        measured = dt * (tau[:-1] - bias).reshape(-1, steps, 7).sum(axis=1)
        residual = measured - _momentum_windows(mass, v, steps)[:, 0]
        rows = np.concatenate((rows, residual[..., None]), axis=2)

    speed = v[:-1].reshape(-1, steps, 7)
    nuisance = dt * np.stack(
        (np.full_like(speed[:, 0], steps), np.sign(speed).sum(axis=1), speed.sum(axis=1)), axis=-1
    )
    return rows, nuisance


def _assemble(rb, blocks, steps, dt, cutoff, margin, project):
    """Filter only inside blocks, then partition into windows sharing one endpoint."""
    if not isinstance(steps, (int, np.integer)) or steps <= 0:
        raise ValueError("window_steps must be a positive integer")
    if not isinstance(margin, (int, np.integer)) or margin < 0:
        raise ValueError("lpf_margin must be a nonnegative integer")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt_nominal must be positive")
    sos = None if cutoff is None else butter(4, cutoff, fs=1 / dt, output="sos")
    chunks, nuisance = [], []
    for q, v, tau in blocks:
        windows = (len(q) - 2 * margin - 1) // steps
        if windows < 1 or (sos is not None and len(q) <= 15):
            continue
        if sos is not None:
            signals = v if tau is None else np.column_stack((v, tau))
            filtered = sosfiltfilt(sos, signals, axis=0)
            v = filtered[:, :7]
            if tau is not None:
                tau = filtered[:, 7:]
        # Bound temporary storage for the six 7x7 matrices per sample.
        batch = max(1, 2048 // steps)
        for i in range(0, windows, batch):
            s = slice(margin + i * steps, margin + min(i + batch, windows) * steps + 1)
            rows, terms = _window_rows(rb, q[s], v[s], None if tau is None else tau[s], steps, dt)
            chunks.append(rows)
            nuisance.append(terms)
    if not chunks:
        raise ValueError("No complete usable dynamic windows")
    rows = np.concatenate(chunks)
    if project:
        # The 21-column nuisance matrix is block diagonal after sorting rows by joint.
        terms = np.concatenate(nuisance)
        for j in range(7):
            z = terms[:, j]
            u, singular, _ = np.linalg.svd(z, full_matrices=False)
            rtol = np.finfo(float).eps * max(z.shape)
            basis = u[:, singular > rtol * singular[0]]
            joint = rows[:, j]
            if basis.shape[1] == len(z):
                joint.fill(0)
                continue
            # A relative rank test on projection roundoff alone can report full rank.
            floor = rtol * np.linalg.norm(joint, axis=0)
            joint -= basis @ (basis.T @ joint)
            joint[:, np.linalg.norm(joint, axis=0) <= floor] = 0
    if not np.isfinite(rows).all():
        raise ValueError("Non-finite dynamic regression")
    return rows.reshape(-1, rows.shape[-1])


def _run_blocks(runs, rb, dt, *, with_torque):
    for run in runs:
        if run.meta.get("robot_model", rb.robot_model) != rb.robot_model:
            raise ValueError("Inconsistent robot model")
        for s in _usable_blocks(run, dt):
            q, v = (np.asarray(run.arrays[k], dtype=float)[s] for k in ("q", "dq"))
            tau = np.asarray(run.arrays["tau_J"], dtype=float)[s] if with_torque else None
            yield q, v, tau


def _metrics(matrix):
    singular = np.linalg.svd(matrix, compute_uv=False)
    smallest = float(singular[-1])
    cond = float(singular[0] / smallest) if smallest > 0 else np.inf
    return InertiaRegressorMetrics(smallest, cond)


def compute_inertia_regressor_metrics(
    runs,
    dq=None,
    *,
    robot_model: RobotModel = "panda",
    window_steps=40,
    lpf_cutoff_hz=20.0,
    lpf_margin=60,
    project_nuisance=True,
    dt_nominal=0.001,
) -> InertiaRegressorMetrics:
    """Return (sigma_min, cond) for a Run, sequence of Runs, or trajectory arrays q, dq."""
    rb = RigidBodyModel(robot_model)
    if dq is None:
        blocks = _run_blocks(
            [runs] if isinstance(runs, RunData) else runs, rb, dt_nominal, with_torque=False
        )
    else:
        q, v = np.asarray(runs, dtype=float), np.asarray(dq, dtype=float)
        if (
            q.ndim != 2
            or q.shape[1] != 7
            or q.shape != v.shape
            or not np.isfinite(q).all()
            or not np.isfinite(v).all()
        ):
            raise ValueError("Expected finite q, dq of matching shape (N, 7)")
        blocks = [(q, v, None)]
    return _metrics(
        _assemble(rb, blocks, window_steps, dt_nominal, lpf_cutoff_hz, lpf_margin, project_nuisance)
    )


def _check_independence(runs):
    identifiers, digests = set(), set()
    for run in runs:
        ids = {str(run.meta[k]) for k in ("run_id", "experiment_id") if k in run.meta}
        digest = sha256()
        for k in ("q", "dq", "tau_J"):
            digest.update(np.ascontiguousarray(run.arrays[k], dtype=float))
        if identifiers & ids or digest.digest() in digests:
            raise ValueError("Duplicate dynamic Run identity or data")
        identifiers.update(ids)
        digests.add(digest.digest())


def identify_dynamic_inertia(
    train_runs: Sequence[RunData],
    heldout_runs: Sequence[RunData],
    static_result: PayloadIdentificationResult,
    *,
    robot_model: RobotModel = "panda",
    window_steps=40,
    lpf_cutoff_hz=20.0,
    lpf_margin=60,
    project_nuisance=True,
    max_cond=1e6,
    dt_nominal=0.001,
) -> DynamicInertiaResult:
    """Estimate flange COM inertia. Only a strict improvement on raw holdout selects it."""
    diagnostics = {}

    def reject(reason):
        payload = replace(
            static_result, dynamic_inertia_accepted=False, dynamic_inertia_reason=reason
        )
        return DynamicInertiaResult(payload, False, reason, **diagnostics)

    if not static_result.static_accepted:
        return reject("Static payload validation failed")

    try:
        if not np.isfinite(max_cond) or max_cond <= 0:
            return reject("max_cond must be positive and finite")
        train_runs, heldout_runs = list(train_runs), list(heldout_runs)
        for run in train_runs + heldout_runs:
            if not run.arrays.keys() >= set(REQUIRED_KEYS):
                return reject("Missing required dynamic Run arrays")
        assert_disjoint_splits(train_runs, heldout_runs)
        _check_independence(train_runs + heldout_runs)
        seed_rb = RigidBodyModel(robot_model, payload=static_result.to_payload_spec())
        prior = np.array(inertia_3x3_to_mj_fullinertia(static_result.inertia_flange_3x3))

        def regression(runs, training):
            blocks = _run_blocks(runs, seed_rb, dt_nominal, with_torque=True)
            data = _assemble(
                seed_rb,
                blocks,
                window_steps,
                dt_nominal,
                lpf_cutoff_hz if training else None,
                lpf_margin,
                training and project_nuisance,
            )
            w = data[:, :6]
            # Projection is linear, so add back the projected seed contribution.
            return w, data[:, 6] + w @ prior

        design, y = regression(train_runs, True)
        rank = int(np.linalg.matrix_rank(design))
        sigma_min, cond = _metrics(design)
        diagnostics.update(rank=rank, sigma_min=sigma_min, condition_number=cond)
        if rank != 6:
            return reject(f"Inertia regressor rank {rank}, expected 6")
        if not np.isfinite(cond) or cond > max_cond:
            return reject(f"Inertia condition number {cond:.6g} exceeds {max_cond:.6g}")
        theta = np.linalg.lstsq(design, y, rcond=None)[0]
        raw_inertia = np.einsum("i,ijk->jk", theta, _BASIS)
        raw_principal = tuple(float(v) for v in np.linalg.eigvalsh(raw_inertia))
        s_raw = _second_moment(raw_inertia)
        s_eig = np.linalg.eigvalsh(s_raw)
        floor_count = int(np.sum(s_eig <= _MIN_SECOND_MOMENT))
        diagnostics.update(raw_principal_moments=raw_principal, projected_floor_count=floor_count)
        if floor_count == 3 or max(raw_principal) <= 0.0:
            return reject(
                "Unconstrained 6D inertia collapsed to the physical projection floor "
                "(non-physical principal moments)"
            )
        inertia = project_physical_inertia(raw_inertia)
        candidate = replace(
            static_result,
            inertia_flange_3x3=inertia,
            inertia_source="full_dynamic",
            dynamic_inertia_accepted=True,
            dynamic_inertia_reason="Improved heldout torque RMSE",
        )
        candidate.to_payload_spec()
        held, target = regression(heldout_runs, False)
        duration = dt_nominal * window_steps
        rmse = _rms((target - held @ inertia_3x3_to_mj_fullinertia(inertia)) / duration)
        baseline = _rms((target - held @ prior) / duration)
        diagnostics.update(heldout_rmse_nm=rmse, prior_heldout_rmse_nm=baseline)
        if not np.isfinite([rmse, baseline]).all() or rmse >= baseline:
            return reject("Heldout torque RMSE must be finite and strictly improve on the prior")
        return DynamicInertiaResult(
            candidate, True, candidate.dynamic_inertia_reason, **diagnostics
        )
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        return reject(str(exc))


def build_inertia_wrist_trajectory(
    q_center,
    *,
    duration_s=8.0,
    dt=0.001,
    seed=0,
    lower_limits=None,
    upper_limits=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Select a C2 wrist multisine by projected excitation on a coarser design grid.

    This offline Panda design bounds joint excursions. Geometry and tracking still
    require independent preflight checks.
    """
    center = _seven(q_center, "q_center")
    lower, upper = get_joint_limits("panda")
    if lower_limits is not None:
        lower = _seven(lower_limits, "lower_limits")
    if upper_limits is not None:
        upper = _seven(upper_limits, "upper_limits")
    clearance = np.minimum(center - lower, upper - center)
    if np.any(clearance < 0):
        raise ValueError("q_center lies outside joint limits")
    if not np.isfinite([duration_s, dt]).all() or min(duration_s, dt) <= 0:
        raise ValueError("Expected positive finite duration_s and dt")
    n = round(duration_s / dt)
    if n < 4 or dt >= 0.1:
        raise ValueError("Insufficient sampling for wrist multisine")
    t = np.arange(n + 1) * dt
    rate = np.pi / t[-1]
    sine, cosine = np.sin(rate * t[:, None]), np.cos(rate * t[:, None])
    envelope = sine**4
    de = 4 * rate * sine**3 * cosine
    dde = 4 * rate**2 * (3 * sine**2 * cosine**2 - sine**4)
    rng = np.random.default_rng(seed)
    amplitude = np.minimum(0.99 * clearance, [0.025] * 4 + [0.135] * 3)
    # Independent bands and phases prevent a common wrist rotation axis.
    frequencies = np.array(
        [
            [0.41, 0.53, 0.62, 0.74, 1.49, 1.67, 1.87],
            [0.83, 0.94, 1.07, 1.21, 2.41, 2.69, 2.93],
            [1.32, 1.47, 1.54, 1.63, 3.49, 3.79, 4.13],
        ]
    )
    stride = max(1, round(0.005 / dt))
    steps = max(1, round(0.04 / (dt * stride)))
    rb = RigidBodyModel()
    best_score = -np.inf
    for _ in range(4):
        pos, vel, acc = np.zeros((3, len(t), 7))
        for freq, weight in zip(frequencies, (0.5, 0.3, 0.2)):
            omega = 2 * np.pi * freq * rng.uniform(0.96, 1.04, 7)
            phase = t[:, None] * omega + rng.uniform(0, 2 * np.pi, 7)
            wave = weight * np.sin(phase)
            pos += wave
            vel += weight * omega * np.cos(phase)
            acc -= omega**2 * wave
        dq = de * pos + envelope * vel
        ddq = dde * pos + 2 * de * vel + envelope * acc
        scale = np.minimum(amplitude, 1.4 / np.maximum(np.abs(dq).max(axis=0), 1e-12))
        scale = np.minimum(
            scale, np.array([1.5] * 4 + [15.0] * 3) / np.maximum(np.abs(ddq).max(axis=0), 1e-12)
        )
        q = center + scale * envelope * pos
        dq *= scale
        ddq *= scale
        q[[0, -1]] = center
        dq[[0, -1]] = ddq[[0, -1]] = 0
        score = 0.0
        if n >= stride * steps * 5:
            blocks = [(q[::stride], dq[::stride], None)]
            w = _assemble(rb, blocks, steps, dt * stride, None, 0, True)
            sigma, cond = _metrics(w)
            score = sigma / np.sqrt(cond)
        if score > best_score:
            best_score = score
            best = q, dq, ddq
    return t, *best
