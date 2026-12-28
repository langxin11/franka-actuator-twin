"""Joint zero offsets from bidirectional gravity dwells and stationary camera views."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np

from franka_twin.ident.payload import DwellObservation, _index_dwells, pair_bare_and_loaded_dwells

ObservabilitySource = Literal["gravity_dwells", "handeye_ba", "joint_fusion"]


@dataclass(frozen=True)
class JointOffsetEstimate:
    """Estimated joint angle zero-offsets in radians (`q_true = q_raw + delta_q_rad`)."""

    delta_q_rad: np.ndarray
    std_rad: np.ndarray
    observable_mask: np.ndarray
    source: ObservabilitySource
    reprojection_rms_px: float | None = None
    gravity_residual_rms_nm: float | None = None

    def _checked(self):
        d, s, m = map(np.asarray, (self.delta_q_rad, self.std_rad, self.observable_mask))
        if (
            d.shape != (7,)
            or s.shape != (7,)
            or m.shape != (7,)
            or m.dtype.kind != "b"
            or d.dtype.kind not in "iuf"
            or s.dtype.kind not in "iuf"
            or not np.isfinite(d).all()
            or np.any(s < 0)
            or not np.isfinite(s[m]).all()
            or not np.isposinf(s[~m]).all()
            or np.any(d[~m] != 0)
            or m[0]
            or m[6]
            or self.source not in get_args(ObservabilitySource)
        ):
            raise ValueError("Invalid joint offset, uncertainty, mask or source")
        for value in (self.reprojection_rms_px, self.gravity_residual_rms_nm):
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError("Invalid RMS")
        return d, s, m

    def to_json_dict(self) -> dict:
        d, s, m = self._checked()
        return dict(
            delta_q_rad=d.tolist(),
            std_rad=[float(v) if ok else None for v, ok in zip(s, m)],
            observable_mask=m.tolist(),
            source=self.source,
            reprojection_rms_px=None
            if self.reprojection_rms_px is None
            else float(self.reprojection_rms_px),
            gravity_residual_rms_nm=None
            if self.gravity_residual_rms_nm is None
            else float(self.gravity_residual_rms_nm),
        )

    @classmethod
    def from_json_dict(cls, data: dict) -> JointOffsetEstimate:
        try:
            values = dict(data)
            std = values.pop("std_rad")
            if any(v is not None and (isinstance(v, bool) or not np.isfinite(v)) for v in std):
                raise ValueError("Expected null for unobservable uncertainties")
            result = cls(
                delta_q_rad=np.asarray(values.pop("delta_q_rad")),
                std_rad=np.array([np.inf if v is None else v for v in std]),
                observable_mask=np.asarray(values.pop("observable_mask")),
                **values,
            )
            result._checked()
            return result
        except (TypeError, KeyError) as exc:
            raise ValueError("Malformed joint offset estimate") from exc

    def deployable_delta_q(self, max_std_rad=0.01) -> np.ndarray:
        if not np.isfinite(max_std_rad) or max_std_rad < 0:
            raise ValueError("Invalid uncertainty threshold")
        d, s, m = self._checked()
        return np.where(m & (s <= max_std_rad), d, 0.0)


@dataclass(frozen=True)
class JointFusionResult:
    """Whitened training fit. Theta contains mass and the three flange first moments."""

    joint_offset: JointOffsetEstimate
    payload_theta: np.ndarray | None
    torque_bias_nm: np.ndarray | None
    X_flange_to_cam: np.ndarray | None
    board_poses_by_session: dict[str, np.ndarray]
    singular_values: np.ndarray
    joint_covariance_rad2: np.ndarray  # J2-J6, after eliminating all nuisance columns

    @property
    def payload_mass_kg(self):
        return None if self.payload_theta is None else float(self.payload_theta[0])

    @property
    def payload_com_flange_m(self):
        return (
            None if self.payload_theta is None else self.payload_theta[1:] / self.payload_theta[0]
        )


@dataclass(frozen=True)
class _Dwells:
    bare: list[tuple[DwellObservation, DwellObservation]]
    loaded: list[tuple[DwellObservation, DwellObservation]]

    def split(self, n):
        if (
            not isinstance(n, (int, np.integer))
            or isinstance(n, bool)
            or not 1 <= n <= len(self.bare)
        ):
            raise ValueError("Invalid dwell train_count")
        return _Dwells(self.bare[:n], self.loaded[:n]), _Dwells(self.bare[n:], self.loaded[n:])

    def terms(self, rb, d):
        """Average directions after evaluating each model at its own measured pose."""
        residuals, design = [], []
        for loaded, group in ((False, self.bare), (True, self.loaded)):
            for pair in group:
                residuals.append(
                    np.mean([obs.tau_J_mean - rb.gravity(obs.q_mean + d) for obs in pair], axis=0)
                )
                if loaded:
                    design.append(
                        np.mean(
                            [rb.payload_gravity_regressor(obs.q_mean + d) for obs in pair], axis=0
                        )
                    )
        return np.asarray(residuals), np.asarray(design)

    def residual(self, rb, d, theta, beta):
        torque, design = self.terms(rb, d)
        if self.loaded:
            torque[len(self.bare) :] -= design @ theta
        return torque - beta

    def nuisance(self, rb, d):
        """Conditional least squares for beta and theta on training poses only."""
        torque, design = self.terms(rb, d)
        mat = np.tile(np.eye(7), (len(torque), 1))
        if self.loaded:
            mat = np.column_stack(
                (mat, np.vstack((np.zeros((7 * len(self.bare), 4)), design.reshape(-1, 4))))
            )
        coef, _, rank, _ = np.linalg.lstsq(mat, torque.ravel(), rcond=1e-9)
        if rank < mat.shape[1]:
            raise ValueError("Rank deficient gravity nuisance parameters")
        theta = coef[7:] if self.loaded else None
        if theta is not None and theta[0] <= 0:
            raise ValueError("Expected positive payload mass")
        return theta, coef[:7]


def _dwells(rb, bare, loaded):
    if getattr(rb, "has_payload", False):
        raise ValueError("Expected a bare rigid body model")
    if bare is None:
        raise ValueError("Expected bare observations")
    if loaded is not None:
        paired = pair_bare_and_loaded_dwells(bare, loaded)
        return _Dwells([p.bare for p in paired], [p.loaded for p in paired])
    pairs = list(_index_dwells(bare).values())
    if any(np.max(np.abs(a.target_q - b.target_q)) > 1e-6 for a, b in pairs):
        raise ValueError("Inconsistent frozen target_q")
    return _Dwells(pairs, [])


def _rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def _gravity_fit(train, held, rb, min_col_norm, sigma):
    if not np.isfinite([min_col_norm, sigma]).all() or min_col_norm < 0 or sigma <= 0:
        raise ValueError("Invalid gravity noise or sensitivity threshold")
    d = np.zeros(7)
    std = np.full(7, np.inf)
    bare = _Dwells(train.bare, [])
    # Re-linearize the centered bare model to remove the small-angle truncation error.
    for step in range(15):
        r, _ = bare.terms(rb, d)
        h = np.stack(
            [
                np.mean([rb.gravity_jacobian(o.q_mean + d) for o in pair], axis=0)
                for pair in bare.bare
            ]
        )
        h -= h[0].copy()
        mat = (h - h.mean(axis=0)).reshape(-1, 7)
        if step == 0:
            axes = np.flatnonzero(np.linalg.norm(mat, axis=0)[1:6] >= min_col_norm) + 1
        if not len(axes):
            break
        u, s, vt = np.linalg.svd(mat[:, axes], full_matrices=False)
        keep = s > max(s[0] * 1e-7, 1e-8)
        # An individual coordinate must be orthogonal to every discarded direction.
        identifiable = np.linalg.norm(vt[~keep], axis=0) < 1e-7
        pinv = (vt[keep].T / s[keep]) @ u[:, keep].T
        update = pinv @ (r - r.mean(axis=0)).ravel()
        d[axes] += update
        std[axes] = np.where(identifiable, sigma * np.linalg.norm(pinv, axis=1), np.inf)
        if np.linalg.norm(update) < 1e-10:
            break
    else:
        raise ValueError("Gravity offset fit failed to converge")
    mask = np.isfinite(std)
    d[~mask] = 0
    _, beta = bare.nuisance(rb, d)
    rms = _rms(held.residual(rb, d, None, beta)) if held.bare else None
    return JointOffsetEstimate(d, std, mask, "gravity_dwells", gravity_residual_rms_nm=rms)


def identify_joint_offset_from_gravity(
    bare_dwells,
    rb_bare,
    *,
    loaded_dwells=None,
    payload=None,
    train_count=8,
    min_col_norm=0.5,
    sigma_tau_nm=0.05,
) -> JointOffsetEstimate:
    """Identify on bare targets. Optional paired load observations enter validation only."""
    data = _dwells(rb_bare, bare_dwells, loaded_dwells)
    train, held = data.split(train_count)
    result = _gravity_fit(train, _Dwells(held.bare, []), rb_bare, min_col_norm, sigma_tau_nm)
    if not held.loaded:
        return result
    d = result.delta_q_rad
    if payload is None:
        theta, beta = train.nuisance(rb_bare, d)
    else:
        com = payload.com_m if hasattr(payload, "com_m") else payload.com_flange_m
        theta = payload.mass_kg * np.r_[1.0, com]
        if not np.isfinite(theta).all() or theta[0] <= 0 or theta.shape != (4,):
            raise ValueError("Invalid payload")
        _, beta = _Dwells(train.bare, []).nuisance(rb_bare, d)
    rms = _rms(held.residual(rb_bare, d, theta, beta))
    return JointOffsetEstimate(
        d, result.std_rad, result.observable_mask, result.source, gravity_residual_rms_nm=rms
    )


def _fusion(rb, data, views, x_init, sigma_tau, sigma_px):
    from franka_twin.handeye.solve import (
        _Calibration,
        _central_jacobian,
        _joint_uncertainty,
        _optimize,
        _pixel_rms,
    )

    if min(sigma_tau, sigma_px) <= 0 or not np.isfinite([sigma_tau, sigma_px]).all():
        raise ValueError("Expected positive finite noise scales")
    if not views and not data.bare:
        raise ValueError("Fusion requires gravity or camera observations")
    visual = _Calibration(views, rb, x_init, np.zeros(7), False) if views else None
    start = np.zeros(5)
    if data.bare:
        theta, beta = data.nuisance(rb, np.zeros(7))
        start = np.r_[start, beta]
        if theta is not None:
            start = np.r_[start, theta]
    boundary = len(start)
    if visual:
        start = np.r_[start, np.zeros(visual.size)]

    def decode(p):
        return (
            np.r_[0.0, p[:5], 0.0],
            p[12:16] if data.loaded else None,
            p[5:12] if data.bare else None,
            p[boundary:],
        )

    def residual(p):
        d, theta, beta, params = decode(p)
        blocks = []
        if data.bare:
            blocks.append(data.residual(rb, d, theta, beta).ravel() / sigma_tau)
        if visual:
            blocks.append(visual.residual(params, d) / sigma_px)
        return np.concatenate(blocks)

    # Check the actual whitened data before robust weights or any refinement.
    jac = _central_jacobian(lambda dp: residual(start + dp), np.full(len(start), 1e-5))
    _joint_uncertainty(jac, 1.0)
    opt = _optimize(residual, start)
    d, theta, beta, params = decode(opt.x)
    if theta is not None and theta[0] <= 0:
        raise ValueError("Nonpositive fitted payload mass")
    uncertainty, s, cov = _joint_uncertainty(opt.jac, 1.0)
    torque = _rms(data.residual(rb, d, theta, beta)) if data.bare else None
    px = _pixel_rms(visual.residual(params, d)) if visual else None
    x, ys = visual.decode(params) if visual else (None, {})
    std = np.r_[np.inf, uncertainty, np.inf]
    estimate = JointOffsetEstimate(d, std, np.isfinite(std), "joint_fusion", px, torque)
    return JointFusionResult(estimate, theta, beta, x, ys, s, cov)


def identify_joint_offset_fusion(
    rb_bare,
    *,
    bare_dwells=None,
    loaded_dwells=None,
    handeye_sessions=None,
    X_init=None,
    sigma_tau_nm=0.05,
    sigma_px=0.5,
    fit_payload=True,
) -> JointFusionResult:
    """Fit all supplied training observations. With fit_payload=False use bare torques only."""
    from franka_twin.handeye.solve import _split_views

    data = _Dwells([], [])
    if bare_dwells is not None or loaded_dwells is not None:
        data = _dwells(rb_bare, bare_dwells, loaded_dwells if fit_payload else None)
    views, _, _ = _split_views(handeye_sessions or [], None, None)
    return _fusion(rb_bare, data, views, X_init, sigma_tau_nm, sigma_px)


def compare_joint_offset_modes(
    rb_bare,
    *,
    bare_dwells,
    handeye_sessions,
    localization_frame_ids,
    scoring_frame_ids,
    loaded_dwells=None,
    X_init=None,
    train_count=8,
    sigma_tau_nm=0.05,
    sigma_px=0.5,
) -> dict[str, dict]:
    """Fit nuisance parameters on identical training groups and score untouched targets."""
    from franka_twin.handeye.solve import _dispersion, _fit_visual, _score, _split_views

    train, held = _dwells(rb_bare, bare_dwells, loaded_dwells).split(train_count)
    views, loc, score = _split_views(handeye_sessions, localization_frame_ids, scoring_frame_ids)
    if not held.bare or not score:
        raise ValueError("Require held gravity and independent localization/scoring frames")
    gravity = _gravity_fit(train, _Dwells(held.bare, []), rb_bare, 0.5, sigma_tau_nm)
    fusion = _fusion(rb_bare, train, views, X_init, sigma_tau_nm, sigma_px)
    results = {}
    for mode in ("none", "gravity", "handeye", "fusion"):
        if mode == "fusion":
            estimate = fusion.joint_offset
            d = estimate.delta_q_rad
            x, ys = fusion.X_flange_to_cam, fusion.board_poses_by_session
            _, px, _, per_frame = _score(views, loc, score, rb_bare, d, x, ys)
            mm, deg = _dispersion([v.flange(rb_bare, d) @ x @ v.pnp for v in views.values()])
            theta, beta = fusion.payload_theta, fusion.torque_bias_nm
        else:
            fixed = gravity.delta_q_rad if mode == "gravity" else np.zeros(7)
            fit = _fit_visual(views, loc, score, rb_bare, X_init, mode == "handeye", np.inf, fixed)
            estimate = gravity if mode == "gravity" else fit.joint_offset
            d, x = estimate.delta_q_rad, fit.X_flange_to_cam
            px, per_frame = fit.heldout_reprojection_rms_px, fit.frame_rms_px
            mm, deg = fit.board_translation_disp_mm, fit.board_rotation_disp_deg
            theta, beta = train.nuisance(rb_bare, d)
        results[mode] = dict(
            joint_offset=estimate,
            X_flange_to_cam=x,
            heldout_reprojection_rms_px=px,
            heldout_gravity_rms_nm=_rms(held.residual(rb_bare, d, theta, beta)),
            frame_rms_px=per_frame,
            board_translation_disp_mm=mm,
            board_rotation_disp_deg=deg,
            payload_mass_kg=None if theta is None else float(theta[0]),
            payload_com_flange_m=None if theta is None else theta[1:] / theta[0],
        )
    return results
