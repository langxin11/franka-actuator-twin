"""Stationary ChArUco observations and portable, camera-independent session storage."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


@dataclass(frozen=True)
class HandEyeCaptureConfig:
    """Configuration for automated ChArUco capture over `franky` torque-mode control."""

    host: str = "172.16.1.2"
    profile_path: Path = Path("configs/dm4310_d435i.yaml")
    output_dir: Path = Path("data/handeye")
    settle_s: float = 1.0
    use_sim: bool = False


@dataclass(frozen=True)
class BoardSpec:
    squares_x: int = 12
    squares_y: int = 9
    square_length_m: float = 0.015
    marker_length_m: float = 0.01125
    dictionary: str = "auto"


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    K: np.ndarray
    dist_coeffs: np.ndarray  # k1, k2, p1, p2, k3


@dataclass(frozen=True)
class HandEyeFrame:
    frame_id: str | int
    session_id: str
    q_raw: np.ndarray
    corner_ids: np.ndarray
    image_points_px: np.ndarray
    exposure_t_s: float
    stationary_interval_s: tuple[float, float]
    max_vel_rad_s: float
    dictionary: str
    image_width: int
    image_height: int


@dataclass(frozen=True)
class HandEyeSession:
    session_id: str
    board: BoardSpec
    intrinsics: CameraIntrinsics
    frames: list[HandEyeFrame]
    frozen_dictionary: str | None = None


def _name(x):
    return isinstance(x, str) and bool(x.strip())


def _integer(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def _finite(x, shape):
    a = np.asarray(x)
    return a.shape == shape and a.dtype.kind in "iuf" and np.isfinite(a).all()


def _check_board(board):
    if not (
        all(_integer(n) and n >= 2 for n in (board.squares_x, board.squares_y))
        and _finite(board.marker_length_m, ())
        and _finite(board.square_length_m, ())
        and 0 < board.marker_length_m < board.square_length_m
        and _name(board.dictionary)
    ):
        raise ValueError("Invalid board dimensions, lengths (metres) or dictionary")


def build_board_object_points(board: BoardSpec) -> np.ndarray:
    """Row-major ChArUco IDs, x right and y down, centred on the physical board."""
    _check_board(board)
    y, x = np.indices((board.squares_y - 1, board.squares_x - 1), dtype=float)
    return (
        np.column_stack(
            (
                x.ravel() + 1 - board.squares_x / 2,
                y.ravel() + 1 - board.squares_y / 2,
                np.zeros(x.size),
            )
        )
        * board.square_length_m
    )


def validate_handeye_session(
    session: HandEyeSession, *, max_vel_tol_rad_s=0.003, min_corners=6
) -> list[str]:
    """Return all rejection reasons. The first decoded dictionary binds the session."""
    if not (
        _integer(min_corners)
        and min_corners >= 4
        and _finite(max_vel_tol_rad_s, ())
        and max_vel_tol_rad_s >= 0
    ):
        raise ValueError("Invalid validation thresholds")
    b, c = session.board, session.intrinsics
    errors = []
    try:
        _check_board(b)
    except ValueError as exc:
        return [str(exc)]
    count = (b.squares_x - 1) * (b.squares_y - 1)
    k = np.asarray(c.K)
    if not (
        all(_integer(n) and n > 0 for n in (c.width, c.height))
        and _finite(k, (3, 3))
        and _finite(c.dist_coeffs, (5,))
        and k[0, 0] > 0
        and k[1, 1] > 0
        and k[1, 0] == 0
        and np.array_equal(k[2], [0, 0, 1])
    ):
        errors.append("Invalid camera intrinsics")
    if not _name(session.session_id) or not session.frames:
        errors.append("Expected session_id and nonempty frames")
    frozen = session.frozen_dictionary
    if frozen is not None and (not _name(frozen) or frozen == "auto"):
        errors.append("Invalid frozen_dictionary")
    if b.dictionary != "auto":
        if frozen is not None and frozen != b.dictionary:
            errors.append("Board and frozen_dictionary disagree")
        frozen = b.dictionary
    names, times = set(), set()
    for i, frame in enumerate(session.frames):
        prefix = f"Frame {i}: "
        if frame.session_id != session.session_id:
            errors.append(prefix + "session_id mismatch")
        if not (_name(frame.frame_id) or _integer(frame.frame_id)):
            errors.append(prefix + "invalid frame_id")
        elif frame.frame_id in names:
            errors.append(prefix + "duplicate frame_id")
        else:
            names.add(frame.frame_id)
        if not (
            _integer(frame.image_width)
            and _integer(frame.image_height)
            and (frame.image_width, frame.image_height) == (c.width, c.height)
        ):
            errors.append(prefix + "image size differs from intrinsics")
        if not _finite(frame.q_raw, (7,)):
            errors.append(prefix + "invalid q_raw")
        ids = np.asarray(frame.corner_ids)
        if not (
            ids.ndim == 1
            and ids.dtype.kind in "iu"
            and ids.size >= min_corners
            and np.unique(ids).size == ids.size
            and np.all((ids >= 0) & (ids < count))
        ):
            errors.append(prefix + "invalid or insufficient corner_ids")
        if not _finite(frame.image_points_px, (ids.size, 2)):
            errors.append(prefix + "invalid image_points_px")
        t, span = frame.exposure_t_s, frame.stationary_interval_s
        if not (
            _finite(t, ()) and _finite(span, (2,)) and span[0] < span[1] and span[0] <= t <= span[1]
        ):
            errors.append(prefix + "invalid stationary interval or exposure")
        elif float(t) in times:
            errors.append(prefix + "duplicate exposure timestamp")
        else:
            times.add(float(t))
        if not (_finite(frame.max_vel_rad_s, ()) and 0 <= frame.max_vel_rad_s <= max_vel_tol_rad_s):
            errors.append(prefix + "max_vel_rad_s outside stationary tolerance")
        if frozen is None:
            frozen = frame.dictionary
        if not _name(frame.dictionary) or frame.dictionary == "auto" or frame.dictionary != frozen:
            errors.append(prefix + "missing or changed dictionary")
    return errors


def _require_valid(session):
    errors = validate_handeye_session(session)
    if errors:
        raise ValueError("; ".join(errors))


def _paths(path):
    path = Path(path)
    if path.suffix not in (".json", ".npz"):
        path = path / "session.json"
    return path.with_suffix(".json"), path.with_suffix(".npz")


_FRAME_ARRAYS = ("q_raw", "corner_ids", "image_points_px")


def save_handeye_session(path, session: HandEyeSession) -> None:
    """Write a JSON manifest and a matched numeric NPZ sidecar, without pickles."""
    _require_valid(session)
    manifest, archive = _paths(path)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    c = session.intrinsics
    arrays = dict(K=c.K, dist_coeffs=c.dist_coeffs)
    records = []
    for i, frame in enumerate(session.frames):
        record = asdict(frame)
        for key in _FRAME_ARRAYS:
            arrays[f"{i}_{key}"] = record.pop(key)
        record["stationary_interval_s"] = list(frame.stationary_interval_s)
        records.append(record)
    np.savez_compressed(archive, **arrays)
    metadata = dict(
        version=1,
        session_id=session.session_id,
        board=asdict(session.board),
        width=c.width,
        height=c.height,
        frames=records,
        frozen_dictionary=session.frames[0].dictionary,
        sha256=sha256(archive.read_bytes()).hexdigest(),
    )
    manifest.write_text(
        json.dumps(metadata, default=lambda x: x.item(), allow_nan=False, indent=2),
        encoding="utf-8",
    )


def load_handeye_session(path) -> HandEyeSession:
    manifest, archive = _paths(path)
    try:
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        if (
            meta.pop("version") != 1
            or meta.pop("sha256") != sha256(archive.read_bytes()).hexdigest()
            or set(meta["board"]) != {f.name for f in fields(BoardSpec)}
            or not _name(meta["frozen_dictionary"])
        ):
            raise ValueError("Invalid handeye manifest or mismatched NPZ")
        records = meta.pop("frames")
        with np.load(archive, allow_pickle=False) as data:
            expected = {"K", "dist_coeffs"} | {
                f"{i}_{key}" for i in range(len(records)) for key in _FRAME_ARRAYS
            }
            if set(data.files) != expected or len(data.files) != len(expected):
                raise ValueError("Unexpected handeye NPZ fields")
            camera = CameraIntrinsics(
                meta.pop("width"), meta.pop("height"), data["K"], data["dist_coeffs"]
            )
            frames = []
            for i, record in enumerate(records):
                record["stationary_interval_s"] = tuple(record["stationary_interval_s"])
                arrays = {key: data[f"{i}_{key}"] for key in _FRAME_ARRAYS}
                frames.append(HandEyeFrame(**record, **arrays))
        session = HandEyeSession(
            board=BoardSpec(**meta.pop("board")), intrinsics=camera, frames=frames, **meta
        )
        _require_valid(session)
        return session
    except (KeyError, TypeError, AttributeError, BadZipFile, EOFError) as exc:
        raise ValueError("Malformed handeye session") from exc


def detect_charuco_corners_in_image(
    image, board: BoardSpec, *, frozen_dictionary=None
) -> tuple[np.ndarray, np.ndarray, str]:
    """Return IDs, subpixel coordinates and the dictionary to pass on subsequent calls.

    Dictionaries with identical marker prefixes can tie on this board. Prefer
    the smallest compatible dictionary, then break ties by name.
    """
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("Install optional [handeye] extra") from exc
    if not hasattr(cv2, "aruco"):
        raise ImportError("Install optional [handeye] extra")
    _check_board(board)
    aruco = cv2.aruco
    if frozen_dictionary is not None and (
        frozen_dictionary == "auto" or board.dictionary not in ("auto", frozen_dictionary)
    ):
        raise ValueError("Conflicting frozen dictionary")
    name = frozen_dictionary if frozen_dictionary is not None else board.dictionary
    names = sorted(k for k in dir(aruco) if k.startswith("DICT_")) if name == "auto" else [name]
    best = None
    for key in names:
        if not _name(key) or not key.startswith("DICT_") or not hasattr(aruco, key):
            raise ValueError(f"Unknown ChArUco dictionary {key!r}")
        dictionary = aruco.getPredefinedDictionary(getattr(aruco, key))
        if len(dictionary.bytesList) < board.squares_x * board.squares_y // 2:
            continue
        target = aruco.CharucoBoard(
            (board.squares_x, board.squares_y),
            board.square_length_m,
            board.marker_length_m,
            dictionary,
        )
        corners, ids, *_ = aruco.CharucoDetector(target).detectBoard(image)
        if ids is None or len(ids) < 6:
            continue
        quality = (len(ids), -len(dictionary.bytesList))
        if best is None or quality > best[0]:
            best = (quality, ids.reshape(-1).astype(int), corners.reshape(-1, 2).astype(float), key)
    if best is None:
        raise ValueError("No valid ChArUco detection for the requested board and dictionary")
    return best[1:]
