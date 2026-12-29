"""Eye-in-Hand calibration using camera-to-flange X and board-to-base Y per session."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from franka_twin.handeye.capture import (
    CameraIntrinsics,
    HandEyeSession,
    build_board_object_points,
    validate_handeye_session,
)

if TYPE_CHECKING:
    from franka_twin.ident.joint_offset import JointOffsetEstimate


@dataclass(frozen=True)
class HandEyeSolveConfig:
    """Solver configuration for ChArUco intrinsics audit, AX=XB, and J2-J6 zero-offset BA."""

    session_dir: Path
    flange_yaw_deg: float = 45.0
    fit_joint_offsets: bool = True
    intrinsics_mode: str = "audit"


def _skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def _pose(r, t):
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = r, t
    return pose


def _check_pose(pose):
    t = np.asarray(pose, dtype=float)
    if (
        t.shape != (4, 4)
        or not np.isfinite(t).all()
        or not np.allclose(t[3], [0, 0, 0, 1])
        or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-8)
        or np.linalg.det(t[:3, :3]) <= 0
    ):
        raise ValueError("Expected a rigid 4x4 pose")
    return t


def _left_jacobian(w):
    angle = np.linalg.norm(w)
    a = _skew(w)
    b = 1 / 6 - angle**2 / 120 if angle < 1e-4 else (angle - np.sin(angle)) / angle**3
    return np.eye(3) + 0.5 * np.sinc(angle / (2 * np.pi)) ** 2 * a + b * (a @ a)


def se3_exp(xi) -> np.ndarray:
    """Exponential of a twist ordered (translation, rotation) in metres and radians."""
    v, w = np.asarray(xi, dtype=float).reshape(2, 3)
    return _pose(Rotation.from_rotvec(w).as_matrix(), _left_jacobian(w) @ v)


def se3_log(pose) -> np.ndarray:
    t = _check_pose(pose)
    w = Rotation.from_matrix(t[:3, :3]).as_rotvec()
    return np.r_[np.linalg.solve(_left_jacobian(w), t[:3, 3]), w]


def _distort(xy, coeffs):
    x, y = xy.T
    k1, k2, p1, p2, k3 = coeffs
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    return np.column_stack(
        (
            x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
            y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y,
        )
    )


def project_points(points_3d, K, dist_coeffs) -> np.ndarray:
    """Brown-Conrady projection of positive-depth camera coordinates."""
    p, k = np.asarray(points_3d, float), np.asarray(K, float)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all() or (p[:, 2] <= 0).any():
        raise ValueError("Expected finite camera points with positive depth")
    xy = _distort(p[:, :2] / p[:, 2:], dist_coeffs)
    return xy @ k[:2, :2].T + k[:2, 2]


def _project(pose, obj, camera):
    return project_points(obj @ pose[:3, :3].T + pose[:3, 3], camera.K, camera.dist_coeffs)


def _normalize(xy):
    center = xy.mean(axis=0)
    scale = np.sqrt(np.mean((xy - center) ** 2))
    if scale <= 0:
        raise ValueError("Degenerate planar points")
    transform = np.eye(3)
    transform[:2] /= scale
    transform[:2, 2] = -center / scale
    return (xy - center) / scale, transform


def _proper_rotation(matrix):
    u, _, vt = np.linalg.svd(matrix)
    return (u * [1, 1, np.linalg.det(u @ vt)]) @ vt


def solve_pnp_board(
    obj_pts, img_pts, intrinsics: CameraIntrinsics, *, init_pose=None
) -> np.ndarray:
    """Normalized planar DLT with inverse distortion, followed by pixel-space LM."""
    obj, img = np.asarray(obj_pts, float), np.asarray(img_pts, float)
    if (
        len(obj) < 4
        or obj.shape != (len(obj), 3)
        or img.shape != (len(obj), 2)
        or not np.isfinite(obj).all()
        or not np.allclose(obj[:, 2], 0)
        or not np.isfinite(img).all()
        or np.linalg.matrix_rank(obj - obj.mean(axis=0)) < 2
    ):
        raise ValueError("PnP requires four or more noncollinear z=0 correspondences")
    if init_pose is None:
        k = np.asarray(intrinsics.K)
        distorted = (img - k[:2, 2]) @ np.linalg.inv(k[:2, :2]).T
        xy = distorted.copy()
        for _ in range(12):
            xy += distorted - _distort(xy, intrinsics.dist_coeffs)
        plane, src = _normalize(obj[:, :2])
        uv, dst = _normalize(xy)
        a = np.column_stack((plane, np.ones(len(obj))))
        zero = np.zeros_like(a)
        design = np.vstack(
            (np.hstack((a, zero, -a * uv[:, 0:1])), np.hstack((zero, a, -a * uv[:, 1:])))
        )
        _, s, vt = np.linalg.svd(design, full_matrices=len(obj) == 4)
        if s[7] < 1e-10 * s[0]:
            raise ValueError("Degenerate homography")
        h = np.linalg.solve(dst, vt[-1].reshape(3, 3) @ src)
        h *= 2 * np.sign(h[2, 2]) / np.linalg.norm(h[:, :2], axis=0).sum()
        r = _proper_rotation(np.column_stack((h[:, :2], np.cross(h[:, 0], h[:, 1]))))
        init_pose = _pose(r, h[:, 2])
    seed = se3_log(init_pose)
    result = least_squares(
        lambda x: (_project(se3_exp(x), obj, intrinsics) - img).ravel(),
        seed,
        method="lm",
        xtol=1e-13,
        ftol=1e-13,
        gtol=1e-13,
    )
    if not result.success:
        raise ValueError("Board PnP failed to converge")
    return se3_exp(result.x)


def _motions(A, B):
    a, b = np.asarray(A, float), np.asarray(B, float)
    if a.shape != b.shape or a.ndim != 3 or a.shape[1:] != (4, 4) or len(a) < 2:
        raise ValueError("Expected paired relative motions (N,4,4)")
    for t in (a, b):
        axes = Rotation.from_matrix(t[:, :3, :3]).as_rotvec()
        if np.linalg.svd(axes, compute_uv=False)[1] < 1e-7:
            raise ValueError("Degenerate AX=XB rotation axes")
    return a, b


def _with_translation(a, b, r):
    matrix = (a[:, :3, :3] - np.eye(3)).reshape(-1, 3)
    rhs = (b[:, :3, 3] @ r.T - a[:, :3, 3]).ravel()
    t, _, rank, _ = np.linalg.lstsq(matrix, rhs, rcond=1e-9)
    if rank < 3:
        raise ValueError("Rank deficient AX=XB translation")
    return _pose(r, t)


def solve_ax_xb_tsai(A, B) -> np.ndarray:
    """Tsai-Lenz rotation from the vector/scalar quaternion ratio."""
    a, b = _motions(A, B)
    p, q = (Rotation.from_matrix(t[:, :3, :3]).as_quat(canonical=True)[:, :3] for t in (a, b))
    mat = np.vstack([_skew(v) for v in p + q])
    ratio, _, rank, _ = np.linalg.lstsq(mat, (q - p).ravel(), rcond=1e-10)
    if rank < 3:
        raise ValueError("Degenerate Tsai rotation")
    return _with_translation(a, b, Rotation.from_quat(np.r_[ratio, 1]).as_matrix())


def solve_ax_xb_park(A, B) -> np.ndarray:
    """Park-Martin rotation by orthogonal alignment of rotation logs."""
    a, b = _motions(A, B)
    u, v = (Rotation.from_matrix(t[:, :3, :3]).as_rotvec() for t in (a, b))
    return _with_translation(a, b, _proper_rotation(u.T @ v))


def _dual_vectors(t):
    q = Rotation.from_matrix(t[:3, :3]).as_quat(canonical=True)
    p = t[:3, 3]
    return q[:3], 0.5 * (p * q[3] + np.cross(p, q[:3]))


def _dual_block(p, q):
    return np.column_stack((p - q, _skew(p + q)))


def solve_ax_xb_daniilidis(A, B) -> np.ndarray:
    """Daniilidis dual quaternion nullspace with the unit and Study constraints."""
    a, b = _motions(A, B)
    blocks = []
    for left, right in zip(a, b):
        p, pd = _dual_vectors(left)
        q, qd = _dual_vectors(right)
        d = _dual_block(p, q)
        blocks.append(np.block([[d, np.zeros_like(d)], [_dual_block(pd, qd), d]]))
    _, s, vt = np.linalg.svd(np.vstack(blocks), full_matrices=False)
    if s[-3] <= s[0] * 1e-10:
        raise ValueError("Degenerate dual quaternion system")
    real, dual = vt[-2:, :4], vt[-2:, 4:]
    # The two isotropic directions of this quadratic form satisfy qr . qd = 0.
    gram = real @ dual.T
    vals, axes = np.linalg.eigh(gram + gram.T)
    if vals[0] > 0 or vals[1] < 0:
        raise ValueError("No real unit dual quaternion")
    weights = np.array([[np.sqrt(vals[1]), sign * np.sqrt(-vals[0])] for sign in (-1, 1)]) @ axes.T
    norms = np.linalg.norm(weights @ real, axis=1)
    if norms.max() < 1e-12:
        raise ValueError("Singular dual quaternion")
    w = weights[norms.argmax()] / norms.max()
    r, d = w @ real, w @ dual
    t = 2 * (r[0] * d[1:] - d[0] * r[1:] + np.cross(r[1:], d[1:]))
    return _pose(Rotation.from_quat(np.roll(r, -1)).as_matrix(), t)


def _mean_pose(poses):
    return _pose(
        Rotation.from_matrix(poses[:, :3, :3]).mean().as_matrix(), poses[:, :3, 3].mean(axis=0)
    )


def _dispersion(groups):
    distances, angles = [], []
    for poses in groups:
        mean = _mean_pose(poses)
        distances.extend(np.linalg.norm(poses[:, :3, 3] - mean[:3, 3], axis=1))
        angles.extend(Rotation.from_matrix(poses[:, :3, :3] @ mean[:3, :3].T).magnitude())
    return 1000 * _rms(distances), np.rad2deg(_rms(angles))


def _rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def initialize_handeye_ax_xb(flange_poses, board_in_cam_poses) -> tuple[np.ndarray, dict]:
    """Accept one pose sequence or matching session mappings. Pair only within sessions."""
    if isinstance(flange_poses, Mapping):
        if flange_poses.keys() != board_in_cam_poses.keys():
            raise ValueError("Unmatched AX=XB sessions")
        groups = [
            (np.asarray(p), np.asarray(board_in_cam_poses[k])) for k, p in flange_poses.items()
        ]
    else:
        groups = [(np.asarray(flange_poses), np.asarray(board_in_cam_poses))]
    a, b = [], []
    for p, z in groups:
        if p.shape != z.shape or p.ndim != 3 or p.shape[1:] != (4, 4) or not len(p):
            raise ValueError("Expected matching pose sequences")
        pi, zi = np.linalg.inv(p), np.linalg.inv(z)
        for i, j in combinations(range(len(p)), 2):
            a.append(pi[j] @ p[i])
            b.append(z[j] @ zi[i])
    solvers = {
        "tsai": solve_ax_xb_tsai,
        "park": solve_ax_xb_park,
        "daniilidis": solve_ax_xb_daniilidis,
    }
    candidates, failures = {}, {}
    for name, solver in solvers.items():
        try:
            x = solver(a, b)
            mm, deg = _dispersion([p @ x @ z for p, z in groups])
            candidates[name] = (x, mm, deg)
        except (ValueError, np.linalg.LinAlgError) as exc:
            failures[name] = str(exc)
    if not candidates:
        raise ValueError(f"Degenerate AX=XB data: {failures}")
    ranked = sorted(candidates, key=lambda key: np.hypot(*candidates[key][1:]))
    return candidates[ranked[0]][0], {
        "best_method": ranked[0],
        "failures": failures,
        "ranking": [
            dict(method=k, translation_disp_mm=candidates[k][1], rotation_disp_deg=candidates[k][2])
            for k in ranked
        ],
    }


@dataclass(frozen=True)
class VisualObservabilityResult:
    singular_values: np.ndarray
    rank: int
    observable_mask: np.ndarray
    nuisance_rank: int
    eps_rot: float
    eps_trans: float
    rel_tol: float

    def to_json_dict(self) -> dict[str, Any]:
        """Condition the observable subspace, excluding the joint gauge directions."""
        s = self.singular_values.tolist()
        smallest = s[self.rank - 1] if self.rank else 0
        condition = s[0] / smallest if smallest > 0 else np.inf
        return {
            "rank": int(self.rank),
            "singular_values_px_per_rad": [v if np.isfinite(v) else None for v in s],
            "condition_number": condition if np.isfinite(condition) else None,
        }


@dataclass(frozen=True)
class HandEyeBAResult:
    X_flange_to_cam: np.ndarray
    board_poses_by_session: dict[str, np.ndarray]
    joint_offset: JointOffsetEstimate
    train_reprojection_rms_px: float
    heldout_reprojection_rms_px: float | None
    board_translation_disp_mm: float
    board_rotation_disp_deg: float
    observability: VisualObservabilityResult
    warnings: list[str]
    frame_rms_px: dict[tuple[str, str | int], float]


@dataclass
class _Views:
    """Ragged per-frame corner sets flattened for a single batched projection."""

    q: np.ndarray
    points: list[np.ndarray]
    camera: CameraIntrinsics
    pixels: np.ndarray | None = None
    frame_ids: tuple = ()

    @classmethod
    def from_frames(cls, session, frames):
        board = build_board_object_points(session.board)
        return cls(
            np.stack([f.q_raw for f in frames]),
            [board[np.asarray(f.corner_ids)] for f in frames],
            session.intrinsics,
            np.vstack([f.image_points_px for f in frames]),
            tuple(f.frame_id for f in frames),
        )

    def __post_init__(self):
        self.q = np.asarray(self.q, float)
        if self.q.shape != (len(self.q), 7) or not len(self.q) or not np.isfinite(self.q).all():
            raise ValueError("Expected finite (N,7) poses")
        counts = [len(p) for p in self.points]
        self.rows = np.repeat(np.arange(len(self.q)), counts)
        self.bounds = np.cumsum([0, *counts])
        self.xyz = np.vstack(self.points)

    def flange(self, rb, delta):
        return np.stack([rb.flange_pose(q) for q in self.q + delta])

    def project(self, flange, x, y):
        poses = np.linalg.inv(flange @ x) @ y
        points = (
            np.einsum("ijk,ik->ij", poses[self.rows, :3, :3], self.xyz) + poses[self.rows, :3, 3]
        )
        return project_points(points, self.camera.K, self.camera.dist_coeffs)

    @cached_property
    def pnp(self):
        return np.stack(
            [
                solve_pnp_board(p, self.pixels[i:j], self.camera)
                for p, i, j in zip(self.points, self.bounds, self.bounds[1:])
            ]
        )


def _project_out(joint, nuisance):
    u, s, _ = np.linalg.svd(nuisance, full_matrices=False)
    basis = u[:, s > 1e-9 * s[0]]
    return joint - basis @ (basis.T @ joint), basis.shape[1]


def _central_jacobian(func, steps):
    return np.column_stack(
        [((func(d) - func(-d)) / (2 * h)).ravel() for d, h in zip(np.diag(steps), steps)]
    )


def _visual_rank(views, x, ys, rb, eps_rot=1e-5, eps_trans=1e-5, rel_tol=1e-7):
    if (
        not np.isfinite([eps_rot, eps_trans, rel_tol]).all()
        or min(eps_rot, eps_trans, rel_tol) <= 0
    ):
        raise ValueError("Expected positive finite differences and rank tolerance")

    pose_steps = [eps_trans] * 3 + [eps_rot] * 3
    blocks = []
    for i, (key, v) in enumerate(views.items()):
        y = ys[key]
        p = v.flange(rb, np.zeros(7))
        jd = _central_jacobian(lambda d: v.project(v.flange(rb, d), x, y), [eps_rot] * 7)
        jx = _central_jacobian(lambda d: v.project(p, se3_exp(d) @ x, y), pose_steps)
        jy = _central_jacobian(lambda d: v.project(p, x, se3_exp(d) @ y), pose_steps)
        boards = np.zeros((len(jy), 6 * len(views)))
        boards[:, 6 * i : 6 * i + 6] = jy
        blocks.append(np.column_stack((jd, jx, boards)))
    matrix = np.vstack(blocks)
    eff, nrank = _project_out(matrix[:, :7], matrix[:, 7:])
    _, s, vt = np.linalg.svd(eff, full_matrices=False)
    # An entirely unexcited set still has finite-difference roundoff.
    cutoff = max(s[0] * rel_tol, np.linalg.norm(matrix[:, :7]) * 1e-9)
    rank = int(np.sum(s > cutoff))
    mask = np.linalg.norm(vt[rank:], axis=0) < 1e-5
    mask[[0, 6]] = False
    return VisualObservabilityResult(s, rank, mask, nrank, eps_rot, eps_trans, rel_tol)


def compute_visual_joint_offset_observability(
    q_poses,
    X_init,
    Y_init,
    board_pts,
    intrinsics,
    rb_bare,
    *,
    eps_rot=1e-5,
    eps_trans=1e-5,
    rel_tol=1e-7,
) -> VisualObservabilityResult:
    """Unit-weight pixel sensitivity. For several boards use matching q and Y mappings."""
    if not isinstance(q_poses, Mapping):
        q_poses, Y_init = {0: q_poses}, {0: Y_init}
    if not q_poses or q_poses.keys() != Y_init.keys():
        raise ValueError("Mismatched pose and board sessions")
    views, ys = {}, {}
    for key, q in q_poses.items():
        points = board_pts[key] if isinstance(board_pts, Mapping) else board_pts
        camera = intrinsics[key] if isinstance(intrinsics, Mapping) else intrinsics
        views[key] = _Views(q, [np.asarray(points)] * len(q), camera)
        ys[key] = _check_pose(Y_init[key])
    return _visual_rank(views, _check_pose(X_init), ys, rb_bare, eps_rot, eps_trans, rel_tol)


def split_handeye_holdout(
    session: HandEyeSession, holdout_fraction: float, *, seed: int = 0
) -> tuple[list[int | str], list[int | str]]:
    """Reserve independent board-localization and scoring views, preserving capture IDs."""
    if not 0.0 < holdout_fraction < 0.8:
        raise ValueError("Require 0 < holdout_fraction < 0.8")
    n = len(session.frames)
    n_hold = max(2, int(round(n * holdout_fraction)))
    if n - n_hold < 6:
        raise ValueError("Holdout must leave at least six training views")
    if len({f.frame_id for f in session.frames}) != n:
        raise ValueError("Holdout requires unique frame IDs")
    indices = np.random.default_rng(seed).permutation(n)[:n_hold]
    mid = n_hold // 2

    def ids(group):
        # A session may contain both integer IDs and named captures.
        return sorted(
            (session.frames[i].frame_id for i in group),
            key=lambda fid: (isinstance(fid, str), fid),
        )

    return ids(indices[:mid]), ids(indices[mid:])


def _split_views(sessions, localization, scoring):
    all_frames = {}
    for session in sessions:
        errors = validate_handeye_session(session)
        if errors:
            raise ValueError("; ".join(errors))
        sid = session.session_id
        if sid in all_frames:
            raise ValueError("Duplicate session_id")
        all_frames[sid] = session
    keys = {(sid, f.frame_id) for sid, s in all_frames.items() for f in s.frames}

    def resolve(ids):
        if isinstance(ids, Mapping):
            ids = [(sid, i) for sid, group in ids.items() for i in group]
        chosen = set()
        for item in () if ids is None else ids:
            matches = [k for k in keys if k == item or k[1] == item]
            if len(matches) != 1 or matches[0] in chosen:
                raise ValueError(f"Unknown, repeated or ambiguous frame ID {item!r}")
            chosen.add(matches[0])
        return chosen

    loc, score = resolve(localization), resolve(scoring)
    if loc & score or {k[0] for k in loc} != {k[0] for k in score}:
        raise ValueError("Require disjoint localization and scoring frames for each held session")

    def subset(selected):
        out = {}
        for sid, session in all_frames.items():
            frames = [f for f in session.frames if (sid, f.frame_id) in selected]
            if frames:
                out[sid] = _Views.from_frames(session, frames)
        return out

    return subset(keys - loc - score), subset(loc), subset(score)


def _pixel_residual(views, rb, delta, x, ys):
    return np.concatenate(
        [(v.project(v.flange(rb, delta), x, ys[k]) - v.pixels).ravel() for k, v in views.items()]
    )


def _pixel_rms(residual):
    return float(np.sqrt(np.mean(np.sum(residual.reshape(-1, 2) ** 2, axis=1))))


def _optimize(fun, start):
    opt = least_squares(
        fun, start, loss="soft_l1", x_scale="jac", ftol=1e-12, xtol=1e-12, gtol=1e-12
    )
    # At the floating-point noise floor 2*(sqrt(1+r²)-1) rounds to zero.
    if opt.success and np.max(np.abs(opt.fun)) < 1e-6:
        opt = least_squares(fun, opt.x, method="lm", xtol=1e-13, gtol=1e-13, ftol=1e-13)
    if not opt.success or not np.isfinite(opt.x).all():
        raise ValueError(f"Calibration did not converge: {opt.message}")
    return opt


def _score(views, loc, score, rb, delta, x, ys):
    """Fit only held board poses. Scoring pixels are read after localization."""
    held = {}
    for k, v in loc.items():
        p = v.flange(rb, delta)
        seed = _mean_pose(p @ x @ v.pnp)

        def residual(d):
            return (v.project(p, x, se3_exp(d) @ seed) - v.pixels).ravel()

        held[k] = se3_exp(_optimize(residual, np.zeros(6)).x) @ seed
    per_frame = {}

    def evaluate(groups, boards):
        residuals = []
        for k, v in groups.items():
            r = v.project(v.flange(rb, delta), x, boards[k]) - v.pixels
            for fid, i, j in zip(v.frame_ids, v.bounds, v.bounds[1:]):
                per_frame[k, fid] = _pixel_rms(r[i:j])
            residuals.append(r)
        return _pixel_rms(np.vstack(residuals))

    train = evaluate(views, ys)
    if loc:
        evaluate(loc, held)  # Per-frame diagnostics only, never pooled with scoring pixels.
    test = evaluate(score, held) if score else None
    return train, test, held, per_frame


class _Calibration:
    """Common visual parameterization for standalone BA and whitened joint fitting."""

    def __init__(self, views, rb, x_init, delta, fit_offsets):
        self.views, self.rb = views, rb
        if sum(len(v.q) for v in views.values()) < 6:
            raise ValueError("Require at least six training views")
        p = {k: v.flange(rb, delta) for k, v in views.items()}
        z = {k: v.pnp for k, v in views.items()}
        if x_init is None:
            if max(map(len, p.values())) < 6:
                raise ValueError("Require six training views in one session to initialize X")
            x_init, _ = initialize_handeye_ax_xb(p, z)
        self.x = _check_pose(x_init)
        self.ys = {k: _mean_pose(p[k] @ self.x @ z[k]) for k in views}
        self.obs = _visual_rank(views, self.x, self.ys, rb)
        self.size = 6 * (len(views) + 1)
        if self.obs.nuisance_rank < self.size or (
            fit_offsets and (self.obs.rank != 5 or not self.obs.observable_mask[1:6].all())
        ):
            raise ValueError("Degenerate visual views or insufficient projected joint rank")

    def decode(self, params):
        x = se3_exp(params[:6]) @ self.x
        ys = {
            k: se3_exp(d) @ y
            for (k, y), d in zip(self.ys.items(), params[6:].reshape(-1, 6), strict=True)
        }
        return x, ys

    def residual(self, params, delta):
        return _pixel_residual(self.views, self.rb, delta, *self.decode(params))


def _joint_uncertainty(jac, scale):
    eff, rank = _project_out(jac[:, :5], jac[:, 5:])
    _, s, vt = np.linalg.svd(eff, full_matrices=False)
    floor = 1e-9 * np.linalg.norm(jac[:, :5])
    if rank != jac.shape[1] - 5 or len(s) < 5 or s[-1] <= max(1e-7 * s[0], floor):
        raise ValueError("Rank deficient joint or nuisance parameters")
    cov = (vt.T * (scale / s) ** 2) @ vt
    return np.sqrt(cov.diagonal()), s, cov


def _fit_visual(views, loc, score, rb, x_init, fit_offsets, max_std_rad, delta):
    from franka_twin.ident.joint_offset import JointOffsetEstimate

    model = _Calibration(views, rb, x_init, delta, fit_offsets)
    start = np.zeros(model.size + 5 * int(fit_offsets))

    def unpack(p):
        return (p[5:], np.r_[0.0, p[:5], 0.0]) if fit_offsets else (p, delta)

    opt = _optimize(lambda p: model.residual(*unpack(p)), start)
    params, dq = unpack(opt.x)
    std = np.full(7, np.inf)
    warnings = []
    if fit_offsets:
        scale = np.linalg.norm(opt.fun) / np.sqrt(len(opt.fun) - len(opt.x))
        std[1:6], _, _ = _joint_uncertainty(opt.jac, scale)
        if np.any(std[1:6] > max_std_rad):
            warnings.append("Joint uncertainty exceeds max_std_rad, correction withheld")
            # Return extrinsics and metrics consistent with the retained corrections.
            dq = np.where(std <= max_std_rad, dq, 0.0)
            params = _optimize(lambda p: model.residual(p, dq), params).x
    x, ys = model.decode(params)
    train, test, held, frame_rms = _score(views, loc, score, rb, dq, x, ys)
    mm, deg = _dispersion([v.flange(rb, dq) @ x @ v.pnp for v in views.values()])
    mask = np.isfinite(std) & (std <= max_std_rad)
    offset = JointOffsetEstimate(
        np.where(mask, dq, 0.0), np.where(mask, std, np.inf), mask, "handeye_ba", train
    )
    return HandEyeBAResult(
        x, ys | held, offset, train, test, mm, deg, model.obs, warnings, frame_rms
    )


def solve_handeye_ba(
    sessions: list[HandEyeSession],
    rb_bare,
    *,
    config: HandEyeSolveConfig | None = None,
    X_init=None,
    fit_joint_offsets=True,
    max_std_rad=0.05,
    localization_frame_ids=None,
    scoring_frame_ids=None,
) -> HandEyeBAResult:
    """Joint pixel BA. Holdout IDs may be unique IDs, (session, ID) pairs or a mapping.

    Unlisted views train X and the offsets. For a session used in both splits the
    returned board pose is the one localized independently for scoring.
    """
    if not np.isfinite(max_std_rad) or max_std_rad < 0:
        raise ValueError("Invalid max_std_rad")
    groups = _split_views(sessions, localization_frame_ids, scoring_frame_ids)
    fit = fit_joint_offsets and (config is None or config.fit_joint_offsets)
    return _fit_visual(*groups, rb_bare, X_init, fit, max_std_rad, np.zeros(7))


def render_handeye_report_md(result_payload: dict[str, Any]) -> str:
    """Render a single-session calibration from the saved JSON fields."""
    data = result_payload
    split = data["holdout_split"]
    obs = data["observability"]
    offset = data["joint_offset"]
    x = np.asarray(data["X_flange_to_cam"])
    rpy = Rotation.from_matrix(x[:3, :3]).as_euler("xyz", degrees=True)

    def fmt(value):
        return "—" if value is None else f"{value:.5g}"

    def vector(values):
        return ", ".join(map(fmt, values))

    groups = {
        "Training": split["train_frame_ids"],
        "Localization": split["localization_frame_ids"],
        "Scoring": split["scoring_frame_ids"],
    }
    counts = " / ".join(str(len(ids)) for ids in groups.values())
    lines = [
        "# Hand-eye calibration",
        "",
        f"- Session `{data['session_id']}`",
        f"- Frames (training / localization / scoring) {counts}",
        f"- `fit_joint_offsets` = `{data['fit_joint_offsets']}`",
        f"- Observability rank {obs['rank']} of 7",
        f"- Singular values (px/rad) {vector(obs['singular_values_px_per_rad'])}",
        f"- Condition number on observable directions {fmt(obs['condition_number'])}",
        "",
        "## Extrinsics and board dispersion",
        "",
        f"- `X_flange_to_cam` translation (mm) {vector(1000 * x[:3, 3])}",
        f"- Roll, pitch, yaw (RPY, fixed XYZ, deg) {vector(rpy)}",
        f"- Training board dispersion {fmt(data['board_translation_disp_mm'])} mm / "
        f"{fmt(data['board_rotation_disp_deg'])} deg",
        "",
        "## Reprojection RMS",
        "",
        "| Training (px) | Held-out scoring (px) |",
        "| ---: | ---: |",
        f"| {fmt(data['train_reprojection_rms_px'])} | {fmt(data['heldout_reprojection_rms_px'])} |",
        "",
        "## Joint offsets",
        "",
        "| Joint | Observable | delta_q (deg) | delta_q (mrad) | Std (deg) | Std (mrad) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for j, (ok, dq, std) in enumerate(
        zip(offset["observable_mask"], offset["delta_q_rad"], offset["std_rad"], strict=True), 1
    ):
        std_deg = np.rad2deg(std) if std is not None else None
        std_mrad = 1000 * std if std is not None else None
        lines.append(
            f"| J{j} | {'Yes' if ok else 'No'} | {fmt(np.rad2deg(dq))} | {fmt(1000 * dq)} "
            f"| {fmt(std_deg)} | {fmt(std_mrad)} |"
        )

    lines.extend(
        [
            "",
            "## Per-frame RMS",
            "",
            "The worst RMS in each group is **bold**. Only scoring frames contribute to held-out RMS.",
            "",
            "| Frame | Group | RMS (px) |",
            "| --- | --- | ---: |",
        ]
    )
    roles = {str(fid): role for role, ids in groups.items() for fid in ids}
    seen = set()
    for fid, rms in sorted(data["per_frame_rms_px"].items(), key=lambda pair: -pair[1]):
        role = roles[fid]
        value = fmt(rms) if role in seen else f"**{fmt(rms)}**"
        seen.add(role)
        label = fid.replace("|", r"\|").replace("\n", " ")
        lines.append(f"| {label} | {role} | {value} |")
    if data["warnings"]:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in data["warnings"])
    return "\n".join(lines) + "\n"
