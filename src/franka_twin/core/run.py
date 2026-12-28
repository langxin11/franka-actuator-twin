"""Synchronized v2 Run data, clock diagnostics and verified directory publication."""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np

SCHEMA_VERSION = 2
META_FILE = "meta.json"
SEGMENTS_FILE = "segments.json"
TIMESERIES_FILE = "timeseries.h5"


@dataclass(frozen=True)
class DatasetSpec:
    path: str
    shape_suffix: tuple[int, ...] = ()
    dtype: np.dtype = np.dtype("float64")
    required: bool = False


DATASET_SPECS = {
    "t_abs": DatasetSpec("/time/t_abs", required=True),
    "t_rel": DatasetSpec("/time/t_rel"),
    "dt": DatasetSpec("/time/dt", required=True),
    "t_robot_ms": DatasetSpec("/time/t_robot_ms", dtype=np.dtype("int64")),
    "q": DatasetSpec("/obs/q", (7,), required=True),
    "dq": DatasetSpec("/obs/dq", (7,), required=True),
    "tau_J": DatasetSpec("/obs/tau_J", (7,), required=True),
    "dtau_J": DatasetSpec("/obs/dtau_J", (7,)),
    "tau_ext": DatasetSpec("/obs/tau_ext", (7,)),
    "O_T_EE": DatasetSpec("/obs/O_T_EE", (16,)),
    "m_ee": DatasetSpec("/obs/m_ee"),
    "m_load": DatasetSpec("/obs/m_load"),
    "m_total": DatasetSpec("/obs/m_total"),
    "success_rate": DatasetSpec("/obs/success_rate"),
    "robot_mode": DatasetSpec("/obs/robot_mode", dtype=np.dtype("int32")),
    "tau_cmd": DatasetSpec("/cmd/tau_cmd", (7,), required=True),
    "tau_J_d": DatasetSpec("/cmd/tau_J_d", (7,)),
    "q_ref": DatasetSpec("/ref/q_ref", (7,)),
    "dq_ref": DatasetSpec("/ref/dq_ref", (7,)),
    "tau_ff": DatasetSpec("/ref/tau_ff", (7,)),
}
DATASET_PATHS = {key: spec.path for key, spec in DATASET_SPECS.items()}
REQUIRED_KEYS = tuple(key for key, spec in DATASET_SPECS.items() if spec.required)


@dataclass
class RunData:
    """In-memory representation of a single synchronized 1 kHz Run."""

    meta: dict[str, Any]
    segments: list[dict[str, Any]] = field(default_factory=list)
    arrays: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def num_samples(self) -> int:
        return len(self.arrays["t_abs"])


@dataclass
class ContinuityReport:
    is_contiguous_1khz: bool
    num_samples: int
    contiguous_blocks: list[tuple[int, int]]
    gap_indices: list[int]
    clock_regressions: list[int]
    duplicate_indices: list[int]
    robot_clock_mismatches: list[int]
    max_dt_error_s: float
    issues: list[str]


@dataclass
class RunValidationReport:
    num_samples: int
    issues: list[str]
    continuity: ContinuityReport | None

    @property
    def is_valid(self) -> bool:
        return not self.issues

    @property
    def ok(self) -> bool:
        return self.is_valid

    def raise_for_errors(self) -> None:
        if self.issues:
            raise ValueError("Invalid Run: " + ", ".join(self.issues))


def _valid_first_dt(value: float, nominal: float, tol: float) -> bool:
    return value >= 0 and (value == 0 or abs(value - nominal) <= tol)


def check_run_continuity(
    arrays: Mapping[str, np.ndarray],
    *,
    dt_nominal: float = 0.001,
    dt_tol: float = 1e-7,
    check_robot_clock: bool = True,
) -> ContinuityReport:
    """Split before every invalid transition, retaining both sides without interpolation."""
    if not np.isfinite([dt_nominal, dt_tol]).all() or dt_nominal <= 0 or dt_tol < 0:
        raise ValueError("Expected finite dt_nominal > 0 and dt_tol >= 0")
    t, dt = (np.asarray(arrays[key], dtype=float) for key in ("t_abs", "dt"))
    if t.ndim != 1 or t.shape != dt.shape:
        raise ValueError("t_abs and dt must be matching vectors")
    n = len(t)
    issues = []
    if not n:
        issues.append("Empty time series")
    elif not _valid_first_dt(dt[0], dt_nominal, dt_tol):
        issues.append("dt[0] must be zero or the nominal period")
    if not np.isfinite(t).all() or not np.isfinite(dt).all():
        issues.append("Non-finite timestamps or periods")

    with np.errstate(invalid="ignore", over="ignore"):
        elapsed = np.diff(t)
        period_error = np.abs(dt[1:] - dt_nominal)
        mismatch = np.abs(elapsed - dt[1:])
    gaps = np.flatnonzero(~((period_error <= dt_tol) & (mismatch <= dt_tol))) + 1
    backwards = np.flatnonzero(elapsed < 0) + 1
    duplicates = np.flatnonzero(elapsed == 0) + 1
    robot_bad = np.array([], dtype=int)
    if check_robot_clock and "t_robot_ms" in arrays:
        robot = np.asarray(arrays["t_robot_ms"])
        if robot.shape != (n,):
            raise ValueError("t_robot_ms must have the same shape as t_abs")
        if not np.isfinite(robot).all():
            issues.append("Non-finite robot clock")
        # Compare consecutive readings directly as unsigned differences can wrap.
        ticks = np.diff(robot)
        valid = (robot[1:] > robot[:-1]) & (ticks >= 1) & (ticks == np.rint(dt[1:] * 1000))
        robot_bad = np.flatnonzero(~valid) + 1

    for label, indices in (
        ("gaps", gaps),
        ("clock regressions", backwards),
        ("duplicates", duplicates),
        ("robot clock mismatches", robot_bad),
    ):
        if indices.size:
            issues.append(f"{indices.size} {label}, first at sample {indices[0]}")
    cuts = np.unique(np.concatenate(([0, n], gaps, backwards, duplicates, robot_bad))).tolist()
    return ContinuityReport(
        not issues,
        n,
        list(zip(cuts, cuts[1:])),
        gaps.tolist(),
        backwards.tolist(),
        duplicates.tolist(),
        robot_bad.tolist(),
        float(period_error.max(initial=0)),
        issues,
    )


def _is_index(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _contains_nonfinite(value: Any) -> bool:
    if isinstance(value, dict):
        return any(_contains_nonfinite(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return any(_contains_nonfinite(v) for v in value)
    return isinstance(value, (float, np.floating)) and not np.isfinite(value)


def _validate_segments(segments: Any, n: int, issues: list[str]) -> None:
    if not isinstance(segments, list):
        issues.append("segments must be a list of dictionaries")
        return
    for i, segment in enumerate(segments):
        if not isinstance(segment, dict):
            issues.append(f"segments[{i}] must be a dictionary")
            continue
        if not {"start", "end", "contiguous_start"}.intersection(segment):
            continue
        start, end = segment.get("start"), segment.get("end")
        history = segment.get("contiguous_start", 0)
        if not all(map(_is_index, (history, start, end))) or not 0 <= history <= start < end <= n:
            issues.append(f"segments[{i}] requires 0 <= contiguous_start <= start < end <= {n}")


def _safe_dtype(arr: np.ndarray, dtype: np.dtype) -> bool:
    if arr.dtype.kind not in "iuf":
        return False
    if np.can_cast(arr.dtype, dtype, casting="safe"):
        return True
    # Narrow integers only when every value fits (e.g. Python int robot modes).
    if dtype.kind in "iu" and arr.dtype.kind in "iu":
        limits = np.iinfo(dtype)
        return bool((arr >= limits.min).all() and (arr <= limits.max).all())
    return False


def validate_run(
    run: RunData,
    *,
    check_schema_version: bool = False,
    check_continuity: bool = True,
    dt_nominal: float = 0.001,
    dt_tol: float = 1e-7,
) -> RunValidationReport:
    """Collect structural errors and, optionally, failures of uninterrupted sampling."""
    issues = []
    if not isinstance(run.meta, dict):
        issues.append("meta must be a dictionary")
    elif check_schema_version:
        version = run.meta.get("schema_version")
        if not _is_index(version) or version != SCHEMA_VERSION:
            issues.append(f"Expected meta schema_version={SCHEMA_VERSION}")
    if _contains_nonfinite(run.meta) or _contains_nonfinite(run.segments):
        issues.append("Non-finite value in meta or segments")
    if not isinstance(run.arrays, Mapping):
        return RunValidationReport(0, [*issues, "arrays must be a mapping"], None)
    for key in REQUIRED_KEYS:
        if key not in run.arrays:
            issues.append(f"Missing required array {key}")
    arrays = {}
    for key, values in run.arrays.items():
        if key not in DATASET_SPECS:
            issues.append(f"Unknown timeseries key {key!r}")
            continue
        try:
            arrays[key] = np.asarray(values)
        except (TypeError, ValueError) as exc:
            issues.append(f"Invalid array {key}: {exc}")
    t = arrays.get("t_abs")
    n = len(t) if t is not None and t.ndim else 0
    if n == 0:
        issues.append("Expected N > 0")
    for key, arr in arrays.items():
        spec = DATASET_SPECS[key]
        shape = (n, *spec.shape_suffix)
        if arr.shape != shape:
            issues.append(f"{key} shape {arr.shape}, expected {shape}")
        if not _safe_dtype(arr, spec.dtype):
            issues.append(f"Cannot safely convert {key} from {arr.dtype} to {spec.dtype}")
        elif not np.isfinite(arr).all():
            issues.append(f"Non-finite values in {key}")
    _validate_segments(run.segments, n, issues)
    continuity = None
    if not issues:
        if check_continuity:
            continuity = check_run_continuity(arrays, dt_nominal=dt_nominal, dt_tol=dt_tol)
            issues.extend(continuity.issues)
        elif not _valid_first_dt(float(arrays["dt"][0]), dt_nominal, dt_tol):
            issues.append("dt[0] must be zero or the nominal period")
    return RunValidationReport(n, issues, continuity)


def is_run_dir(path: str | Path) -> bool:
    root = Path(path)
    return all((root / name).is_file() for name in (META_FILE, SEGMENTS_FILE, TIMESERIES_FILE))


def _publish(staging: Path, out: Path, overwrite: bool) -> None:
    if not overwrite or not out.exists():
        # A directory rename cannot clobber an existing non-empty directory.
        staging.rename(out)
        return
    # Linux atomic exchange keeps the previous Run visible until the commit.
    # Fail closed on filesystems without exchange support.
    exchange = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if exchange is None:
        raise OSError("Atomic directory replacement requires renameat2")
    at_fdcwd, rename_exchange = -100, 2
    if exchange(at_fdcwd, os.fsencode(staging), at_fdcwd, os.fsencode(out), rename_exchange):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), out)


def save_run(
    run_dir: str | Path,
    run: RunData,
    *,
    overwrite: bool = False,
    validate: bool = True,
) -> Path:
    """Validate, stage, read back and publish. Diagnostic Runs may have internal gaps."""
    out = Path(run_dir)
    if out.is_symlink() or (out.exists() and not out.is_dir()):
        raise FileExistsError(f"Expected a Run directory: {out}")
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise FileExistsError(f"Refusing to overwrite non-empty run directory: {out}")
    if validate:
        validate_run(run, check_continuity=False).raise_for_errors()
    n = run.num_samples
    meta = {**run.meta, "schema_version": SCHEMA_VERSION, "num_samples": n}
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".staging_{out.name}_", dir=out.parent))
    try:
        meta_json = json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False)
        segments_json = json.dumps(run.segments, indent=2, ensure_ascii=False, allow_nan=False)
        (staging / META_FILE).write_text(meta_json + "\n", encoding="utf-8")
        (staging / SEGMENTS_FILE).write_text(segments_json + "\n", encoding="utf-8")
        with h5py.File(staging / TIMESERIES_FILE, "w") as h5:
            h5.attrs["schema_version"] = SCHEMA_VERSION
            for key, values in run.arrays.items():
                spec = DATASET_SPECS[key]
                h5.create_dataset(
                    spec.path, data=np.asarray(values, dtype=spec.dtype), fletcher32=True
                )
        verified = load_run(staging)
        if (
            verified.meta != json.loads(meta_json)
            or verified.num_samples != n
            or verified.segments != json.loads(segments_json)
            or verified.arrays.keys() != run.arrays.keys()
            or any(arr.dtype != DATASET_SPECS[key].dtype for key, arr in verified.arrays.items())
        ):
            raise ValueError("Staged Run failed readback verification")
        _publish(staging, out, overwrite)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return out


def _check_dataset_path(name: str, obj: h5py.Dataset | h5py.Group) -> None:
    if isinstance(obj, h5py.Dataset) and f"/{name}" not in DATASET_PATHS.values():
        raise ValueError(f"Unknown HDF5 dataset /{name}")


def load_run(run_dir: str | Path, *, strict: bool = True) -> RunData:
    """Read v2 data. Strict mode enforces storage integrity independently of clock gaps."""
    root = Path(run_dir)
    if not is_run_dir(root):
        raise FileNotFoundError(f"Not a valid Run directory: {root}")
    try:
        meta = json.loads((root / META_FILE).read_text(encoding="utf-8"))
        segments = json.loads((root / SEGMENTS_FILE).read_text(encoding="utf-8"))
        arrays = {}
        with h5py.File(root / TIMESERIES_FILE, "r") as h5:
            if strict:
                version = h5.attrs.get("schema_version")
                if not _is_index(version) or version != SCHEMA_VERSION:
                    raise ValueError(f"Expected HDF5 schema_version={SCHEMA_VERSION}")
                h5.visititems(_check_dataset_path)
            for key, path in DATASET_PATHS.items():
                if path in h5:
                    arrays[key] = h5[path][()]
        run = RunData(meta, segments, arrays)
        if strict:
            validate_run(run, check_schema_version=True, check_continuity=False).raise_for_errors()
            count = meta.get("num_samples", run.num_samples)
            if not _is_index(count) or count != run.num_samples:
                raise ValueError("meta num_samples differs from t_abs length")
        return run
    except (OSError, RuntimeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Cannot read Run {root}: {exc}") from exc
