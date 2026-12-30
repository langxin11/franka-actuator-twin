"""Torque-mode `franky` robot interface, 1 kHz recorder, excitation, and runtime wrapper."""

from franka_twin.robot.ablation import (
    ABLATION_CONDITIONS,
    AblationMetrics,
    compare_ablation_runs,
    render_ablation_report_md,
    run_ablation_campaign,
    score_ablation_run,
)
from franka_twin.robot.campaign import (
    ALL_CAMPAIGN_STAGES,
    CampaignConfig,
    CampaignResult,
    CampaignStage,
    default_interactive_confirm,
    resolve_tool_geometry,
    run_acquisition_campaign,
)
from franka_twin.robot.client import (
    FrankaClient,
    RobotSnapshot,
    SessionState,
    TorqueTrackingSession,
)
from franka_twin.robot.excite import (
    ExcitationPlan,
    build_chirp_torque_profile,
    build_fourier_trajectory,
    build_resting_torque_step_profile,
    build_safe_step_profile,
    quintic_blend,
    validate_joint_trajectory,
)
from franka_twin.robot.netdiag import FCINetworkReport, inspect_fci_network
from franka_twin.robot.recorder import TorqueRunRecorder
from franka_twin.robot.ref_sync import ReferenceSyncReport, align_and_verify_reference
from franka_twin.robot.runtime import CalibratedFrankaRuntime, CalibratedParameters
from franka_twin.robot.safety import (
    ALLOWED_TORQUE_MOTIONS,
    LOOPBACK_HOSTS,
    PayloadSpec,
    affine_to_col_major_16,
    assert_bare_desk_load,
    assert_load_readback_matches,
    assert_loopback_host,
    assert_no_double_load,
    col_major_16_to_matrix,
    extract_active_errors,
    get_joint_limits,
    get_kinematic_limits,
)

__all__ = [
    "ABLATION_CONDITIONS",
    "AblationMetrics",
    "compare_ablation_runs",
    "render_ablation_report_md",
    "run_ablation_campaign",
    "score_ablation_run",
    "ALL_CAMPAIGN_STAGES",
    "CampaignConfig",
    "CampaignResult",
    "CampaignStage",
    "default_interactive_confirm",
    "resolve_tool_geometry",
    "run_acquisition_campaign",
    "TorqueTrackingSession",
    "build_safe_step_profile",
    "build_fourier_trajectory",
    "build_chirp_torque_profile",
    "validate_joint_trajectory",
    "ALLOWED_TORQUE_MOTIONS",
    "LOOPBACK_HOSTS",
    "SessionState",
    "assert_loopback_host",
    "assert_load_readback_matches",
    "extract_active_errors",
    "affine_to_col_major_16",
    "col_major_16_to_matrix",
    "CalibratedFrankaRuntime",
    "CalibratedParameters",
    "ExcitationPlan",
    "FCINetworkReport",
    "FrankaClient",
    "PayloadSpec",
    "ReferenceSyncReport",
    "RobotSnapshot",
    "TorqueRunRecorder",
    "align_and_verify_reference",
    "inspect_fci_network",
    "assert_bare_desk_load",
    "assert_no_double_load",
    "build_resting_torque_step_profile",
    "get_joint_limits",
    "get_kinematic_limits",
    "quintic_blend",
]
