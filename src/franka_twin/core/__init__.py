"""Core data structures, hardware profiles, and unified HDF5 Run schema."""

from franka_twin.core.profile import (
    RobotProfile,
    check_profile_wheel_compatibility,
    detect_installed_franky_server_version,
    load_profile,
)
from franka_twin.core.run import (
    DATASET_PATHS,
    DATASET_SPECS,
    META_FILE,
    REQUIRED_KEYS,
    SCHEMA_VERSION,
    SEGMENTS_FILE,
    TIMESERIES_FILE,
    ContinuityReport,
    DatasetSpec,
    RunData,
    RunValidationReport,
    check_run_continuity,
    is_run_dir,
    load_run,
    save_run,
    validate_run,
)

__all__ = [
    "DATASET_PATHS",
    "DATASET_SPECS",
    "META_FILE",
    "REQUIRED_KEYS",
    "SCHEMA_VERSION",
    "SEGMENTS_FILE",
    "TIMESERIES_FILE",
    "ContinuityReport",
    "DatasetSpec",
    "RobotProfile",
    "RunData",
    "RunValidationReport",
    "check_profile_wheel_compatibility",
    "check_run_continuity",
    "detect_installed_franky_server_version",
    "is_run_dir",
    "load_profile",
    "load_run",
    "save_run",
    "validate_run",
]
