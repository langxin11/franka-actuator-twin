"""Unified `franka-twin` CLI entry point."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from shlex import join, quote
from typing import Literal

from rich.console import Console

from franka_twin import __version__
from franka_twin.core import (
    configure_logging,
    fmt_duration,
    print_joint_table,
    print_kv_panel,
    print_next_steps,
    print_status_table,
)
from franka_twin.ident.friction import FRICTION_MODELS
from franka_twin.robot import ABLATION_CONDITIONS

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="franka-twin",
        description="Zero-ROS Franka actuator identification & MuJoCo digital twin (powered by franky).",
    )
    parser.add_argument("--version", action="version", version=f"franka-twin {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show debug diagnostics.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fci = sub.add_parser("panda-server", help="Run the local lockstep Panda FCI v5 simulator.")
    p_fci.add_argument("--mjcf", type=Path, help="Seven-joint Panda XML (default: Menagerie)")
    p_fci.add_argument("--params", type=Path, help="Path to calibrated_params.json")
    p_fci.add_argument(
        "--unregistered",
        action="store_true",
        help="Simulate physical payload without initial FCI registration",
    )
    p_fci.add_argument("--q", type=float, nargs=7, help="Initial physical joint angles in rad")
    p_fci.add_argument("--preview", action="store_true", help="Stream a read-only web preview.")
    p_fci.add_argument("--preview-port", type=int, default=8766, help="Preferred web port (8766).")

    preview = sub.add_parser("preview", help="Audit and replay joint targets offline in a browser.")
    preview.add_argument("--profile", default="configs/dm4310_d435i.yaml")
    preview.add_argument(
        "--tool-mjcf",
        type=Path,
        metavar="XML",
        help="Mount this tool MJCF at the flange in place of the profile tool.",
    )
    source = preview.add_mutually_exclusive_group()
    source.add_argument(
        "--stages",
        nargs="+",
        default=["dwells", "fourier", "wrist"],
        choices=["ready", "step", "dwells", "fourier", "wrist", "chirp", "all"],
        help="Ordered collect stages (default: dwells fourier wrist).",
    )
    source.add_argument("--poses", help="Hand-eye poses_deg or poses_rad JSON/YAML file.")
    preview.add_argument("--dwell-profile", help="Profile supplying dwell_poses_deg.")
    preview.add_argument("--fourier-amplitude", type=float, default=0.25, help="Amplitude in rad.")
    preview.add_argument(
        "--fourier-window",
        choices=["sin4", "flat_top"],
        default="sin4",
        help="Fourier trajectory envelope (default: sin4).",
    )
    preview.add_argument("--velocity-scale", type=float, default=0.35)
    preview.add_argument("--accel-scale", type=float, default=0.35)
    preview.add_argument(
        "--board-pos", metavar="X,Y,Z", help="Visual board centre in base coordinates (metres)."
    )
    preview.add_argument("--port", type=int, default=8765, help="Preferred web port (8765).")
    preview.add_argument("--strict-port", action="store_true", help="Fail if the port is busy.")
    preview.add_argument(
        "--check-only", action="store_true", help="Audit without launching Studio."
    )

    p_doc = sub.add_parser(
        "doctor",
        help="Check local Python/franky/RT environment and optional robot connectivity.",
    )
    p_doc.add_argument("--host", default=None, help="Optional robot FCI IP.")
    p_doc.add_argument(
        "--sim",
        action="store_true",
        help="Connect with RealtimeConfig.Ignore on explicit loopback only (franky-sim).",
    )
    p_doc.add_argument(
        "--model",
        default="panda",
        choices=["panda", "fr3"],
        help="Robot model used for joint limits and wheel compatibility checks.",
    )
    p_doc.add_argument(
        "--approve-collision-behavior",
        action="store_true",
        help="Acknowledge that constructing franky.Robot(host) writes collision thresholds.",
    )

    p_collect = sub.add_parser(
        "collect",
        help="Validate or run torque-mode identification acquisition campaign via franky.",
    )
    p_collect.add_argument(
        "--profile", default="configs/dm4310_d435i.yaml", help="Hardware YAML profile path."
    )
    p_collect.add_argument(
        "--host", default=None, help="Optional robot FCI IP override (defaults to profile host)."
    )
    p_collect.add_argument(
        "--sim",
        action="store_true",
        help="Loopback-only franky-sim mode (requires explicit loopback --host).",
    )
    p_collect.add_argument(
        "--execute",
        action="store_true",
        help="Execute on live hardware after explicit safety approval (default: offline dry-run).",
    )
    p_collect.add_argument(
        "--approve-collision-behavior",
        action="store_true",
        help="Acknowledge that connecting to real hardware writes collision thresholds.",
    )
    p_collect.add_argument(
        "--session",
        default=None,
        help="Output session directory for captured Run v2 bundles (required with --execute).",
    )
    p_collect.add_argument(
        "--resume",
        action="store_true",
        help="Continue an existing campaign (requires --execute and --session).",
    )
    p_collect.add_argument(
        "--stages",
        nargs="+",
        default=["ready", "step", "dwells", "fourier"],
        choices=["ready", "step", "dwells", "fourier", "wrist", "chirp", "all"],
        help="Ordered torque-mode acquisition stages to execute (default: ready step dwells fourier).",
    )
    p_collect.add_argument(
        "--load-state",
        default="auto",
        choices=["auto", "bare", "loaded"],
        help="Label dwell output as bare_dwells or loaded_dwells (default: auto from profile name).",
    )
    p_collect.add_argument(
        "--dwell-profile",
        default=None,
        help="Fallback profile supplying dwell_poses_deg (useful with configs/bare.yaml).",
    )
    p_collect.add_argument(
        "--step-joints",
        nargs="+",
        type=int,
        default=None,
        help="Optional subset of 0-based joint indices (0..6) for the step latency stage.",
    )
    p_collect.add_argument(
        "--fourier-amplitude",
        type=float,
        default=0.25,
        help="Conservative joint excitation amplitude in rad (default: 0.25).",
    )
    p_collect.add_argument(
        "--fourier-window",
        choices=["sin4", "flat_top"],
        default="sin4",
        help="Fourier excitation envelope (default: sin4).",
    )
    p_collect.add_argument(
        "--velocity-scale",
        type=float,
        default=0.35,
        help="Fraction of official joint velocity limits enforced at preflight (default: 0.35).",
    )
    p_collect.add_argument(
        "--accel-scale",
        type=float,
        default=0.35,
        help="Fraction of official joint acceleration limits enforced at preflight (default: 0.35).",
    )
    p_collect.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing Run v2 directories in --session.",
    )
    p_collect.add_argument(
        "--yes",
        action="store_true",
        help="Auto-confirm stages in loopback --sim mode ONLY (refused on live hardware).",
    )

    p_ab = sub.add_parser("ablation", help="Score or run closed-loop torque tracking comparisons.")
    mode = p_ab.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--score-dir", type=Path, help="Rescore condition Run v2 directories offline."
    )
    mode.add_argument("--execute", action="store_true", help="Run the selected torque conditions.")
    p_ab.add_argument("--profile", default="configs/dm4310_d435i.yaml")
    p_ab.add_argument("--params", type=Path, help="Calibration JSON (required for execution).")
    p_ab.add_argument(
        "--output", type=Path, help="Report and run directory (defaults to --score-dir offline)."
    )
    p_ab.add_argument(
        "--model", choices=["panda", "fr3"], help="Defaults to the recorded or profile model."
    )
    p_ab.add_argument(
        "--conditions",
        nargs="+",
        choices=ABLATION_CONDITIONS,
        help="Subset in baseline-first order. Baseline requires zero registered load.",
    )
    p_ab.add_argument("--friction-discount", type=float, default=0.5)
    p_ab.add_argument(
        "--fourier-amplitude", type=float, default=0.25, help="Excursion bound in rad."
    )
    p_ab.add_argument("--duration", type=float, default=6.0, help="Fourier duration in seconds.")
    p_ab.add_argument("--velocity-scale", type=float, default=0.35)
    p_ab.add_argument("--accel-scale", type=float, default=0.35)
    p_ab.add_argument("--load-registration", choices=["fci", "desk"], default="fci")
    p_ab.add_argument("--host", help="FCI host override. Required with --sim.")
    p_ab.add_argument("--sim", action="store_true", help="Use an explicit loopback host only.")
    p_ab.add_argument(
        "--yes", action="store_true", help="Auto-confirm in loopback simulation only."
    )
    p_ab.add_argument(
        "--approve-collision-behavior",
        action="store_true",
        help="Authorize writing collision thresholds on connection.",
    )
    p_ab.add_argument("--overwrite", action="store_true", help="Replace existing condition Runs.")
    p_ab.add_argument(
        "--verify-reference",
        action="store_true",
        help="Offline --score-dir only: causally align and verify references via control-law inversion.",
    )

    p_cal = sub.add_parser(
        "calibrate",
        help="Run offline latency, payload, M0-M5 friction, and L1-L3 calibration.",
    )
    p_cal.add_argument("--session", required=True, help="Captured or synthetic session directory.")
    p_cal.add_argument("--output", required=True, help="Output model/report directory.")
    p_cal.add_argument(
        "--models",
        nargs="+",
        default=list(FRICTION_MODELS.keys()),
        choices=list(FRICTION_MODELS.keys()),
    )
    p_cal.add_argument(
        "--no-neural", action="store_true", help="Skip M5 PyTorch neural friction training."
    )
    p_cal.add_argument(
        "--full-inertia", action="store_true", help="Fit full 6D COM inertia from dynamic tau_J."
    )
    p_cal.add_argument("--no-plot", action="store_true", help="Skip generating M2 figures.")
    p_cal.add_argument(
        "--delay-override",
        type=int,
        default=None,
        help="Optional integer 1 kHz delay override in ticks.",
    )
    p_cal.add_argument(
        "--armature-mode",
        choices=["default", "zero", "iv"],
        default="default",
        help="Rotor armature prior when not present in run metadata (default: default).",
    )
    p_cal.add_argument(
        "--estimate-bias",
        action="store_true",
        help="Estimate per-joint constant torque intercept bias on training windows.",
    )

    p_eval = sub.add_parser(
        "eval", help="Compare a calibration with bare-arm M0 on a held-out Run."
    )
    p_eval.add_argument("--run", required=True, type=Path, help="Run v2 directory.")
    p_eval.add_argument(
        "--params", required=True, type=Path, help="Path to calibrated_params.json."
    )
    p_eval.add_argument("--output", required=True, type=Path, help="Evaluation report directory.")
    p_eval.add_argument("--plot", action="store_true", help="Save comparison figures.")
    p_eval.add_argument(
        "--verify-reference",
        action="store_true",
        help="Causally align and verify per-tick references via control-law inversion before L3 replay.",
    )

    p_export = sub.add_parser("export-load", help="Export Desk, URDF and MJCF payload values.")
    p_export.add_argument(
        "--params", required=True, type=Path, help="Path to calibrated_params.json."
    )
    p_export.add_argument("--output", required=True, type=Path, help="Deployment file directory.")
    p_export.add_argument("--tool-name", default="calibrated_tool", help="MJCF tool body name.")

    p_off = sub.add_parser(
        "joint-offset",
        help="Identify joint angle zero-offsets from gravity dwells and/or handeye.",
    )
    p_off.add_argument("--dwell-run", default=None, help="Bare dwell Run v2 directory.")
    p_off.add_argument(
        "--loaded-dwell-run", default=None, help="Optional loaded dwell Run v2 directory."
    )
    p_off.add_argument(
        "--handeye-session", default=None, help="Eye-in-Hand ChArUco session directory."
    )
    p_off.add_argument("--model", default="panda", choices=["panda", "fr3"])
    p_off.add_argument("--output", required=True, help="Output JSON/report directory.")

    p_he = sub.add_parser("handeye", help="Zero-ROS Eye-in-Hand capture and ChArUco solver.")
    p_he.add_argument("action", choices=["capture", "solve", "auto"], help="Hand-eye sub-action.")
    p_he.add_argument("--session", required=True, help="Hand-eye session directory.")
    p_he.add_argument("--model", default="panda", choices=["panda", "fr3"])
    p_he.add_argument("--output", default=None, help="Optional output JSON and report directory.")
    solve = p_he.add_argument_group("handeye solve")
    solve.add_argument(
        "--holdout-fraction",
        type=float,
        default=0.0,
        help="Reserve a fraction below 0.8 for board localization and scoring (default 0).",
    )
    solve.add_argument(
        "--holdout-seed", type=int, default=0, help="Random seed for the holdout split (default 0)."
    )
    solve.add_argument(
        "--localization-frames",
        metavar="CSV",
        help="Integer frame IDs for board localization, paired with --scoring-frames.",
    )
    solve.add_argument(
        "--scoring-frames",
        metavar="CSV",
        help="Integer frame IDs for held-out scoring, paired with --localization-frames.",
    )
    solve.add_argument(
        "--no-fit-offsets", action="store_true", help="Fit extrinsics with fixed joint offsets."
    )
    p_he.add_argument(
        "--profile",
        default="configs/dm4310_d435i.yaml",
        help="Hardware YAML profile path (board spec, camera resolution, tool collision box).",
    )
    p_he.add_argument("--host", default=None, help="Optional robot FCI IP override.")
    p_he.add_argument(
        "--sim",
        action="store_true",
        help="Loopback-only franky-sim mode (requires explicit loopback --host).",
    )
    p_he.add_argument(
        "--approve-collision-behavior",
        action="store_true",
        help="Acknowledge that connecting to real hardware writes collision thresholds.",
    )
    p_he.add_argument(
        "--poses",
        default=None,
        help="JSON or YAML file containing poses_deg or poses_rad (N x 7) for 'handeye auto'.",
    )
    p_he.add_argument(
        "--desk-load-mode",
        default="runtime",
        choices=["runtime", "bare-only", "explicit-nonzero"],
        help=(
            "Desk/FCI load check mode for 'handeye auto' "
            "(default: runtime; allows single-source Desk/FCI load or zero, forbids double load)."
        ),
    )
    p_he.add_argument(
        "--confirm-per-pose",
        action="store_true",
        help="Confirm before each pose in 'handeye auto' instead of once after full preflight.",
    )
    p_he.add_argument(
        "--no-return-to-ready",
        action="store_true",
        help="Skip returning to profile ready_deg after completing 'handeye auto'.",
    )
    p_he.add_argument(
        "--settle-s", type=float, default=0.5, help="Stationary polling window in seconds."
    )
    p_he.add_argument(
        "--min-corners", type=int, default=12, help="Minimum ChArUco corners per frame."
    )
    p_he.add_argument(
        "--width", type=int, default=None, help="Optional color stream width override."
    )
    p_he.add_argument(
        "--height", type=int, default=None, help="Optional color stream height override."
    )
    p_he.add_argument(
        "--no-save-images",
        action="store_true",
        help="Do not write captured BGR PNGs under <session>/images/.",
    )

    p_sim = sub.add_parser(
        "sim2sim",
        help="Run offline MuJoCo M1/M2/M3 verification experiments and generate figures.",
    )
    p_sim.add_argument(
        "--suite",
        default="m1",
        choices=["m1", "m2", "m3", "all"],
        help="Verification suite to run (default: m1).",
    )
    p_sim.add_argument(
        "--output",
        default="outputs/m1_offline_experiment",
        help="Output directory for reports, synthetic runs, and figures.",
    )
    p_sim.add_argument("--delay", type=int, default=2, help="Ground-truth latency in 1 kHz ticks.")
    p_sim.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p_sim.add_argument(
        "--no-plot", action="store_true", help="Skip generating matplotlib/maniplot figures."
    )
    p_sim.add_argument(
        "--no-save-runs", action="store_true", help="Skip writing synthetic v2 Run directories."
    )
    return parser


def _check_realtime_kernel() -> str:
    rt_path = Path("/sys/kernel/realtime")
    if not rt_path.is_file():
        return "not PREEMPT_RT (/sys/kernel/realtime absent)"
    val = rt_path.read_text(encoding="utf-8").strip()
    return "PREEMPT_RT enabled (1)" if val == "1" else f"PREEMPT_RT disabled ({val})"


def _cmd_doctor(
    host: str | None,
    sim: bool,
    model: str,
    approve_collision_behavior: bool,
) -> int:
    import importlib

    from franka_twin.core.profile import detect_installed_franky_server_version
    from franka_twin.robot.safety import assert_loopback_host

    checks = []
    for pkg in ("franky", "mujoco", "numpy", "scipy", "h5py", "torch", "cv2", "pyrealsense2"):
        try:
            mod = importlib.import_module(pkg)
            loc = getattr(mod, "__file__", "installed")
            logger.debug("%s loaded from %s", pkg, loc)
            checks.append((pkg, "OK", str(getattr(mod, "__version__", "Installed"))))
        except ImportError:
            checks.append((pkg, "Missing", "Optional extra or missing package"))

    dist_ver, srv_ver = detect_installed_franky_server_version()
    checks.append(("franky-control", dist_ver or "missing", f"server_version={srv_ver}"))
    checks.append(("RT kernel", "Info", _check_realtime_kernel()))
    print_status_table(
        f"franka-twin {__version__} · Doctor", ("Check", "Status", "Details"), checks
    )

    if host:
        if sim:
            try:
                assert_loopback_host(host)
            except ValueError as exc:
                logger.error(f"  [REJECTED] {exc}")
                return 2
        else:
            from franka_twin.robot.netdiag import inspect_fci_network

            net = inspect_fci_network(host)
            print_status_table(
                f"FCI network check · {host} (read-only)",
                ("Check", "Status", "Details"),
                net.rows,
            )
            if not approve_collision_behavior:
                logger.error(
                    "  [REFUSED] Connecting to real hardware via franky.Robot(host) writes default "
                    "collision thresholds. Re-run with explicit --approve-collision-behavior only "
                    "when authorized on site."
                )
                return 2

        from franka_twin.robot import FrankaClient

        try:
            client = FrankaClient(
                host=host,
                model=model,  # type: ignore[arg-type]
                sim=sim,
                allow_collision_behavior_write=approve_collision_behavior,
            )
            snap = client.read_snapshot()
            print_kv_panel(
                "Robot snapshot",
                [
                    ("Host", host),
                    ("Mode", str(snap.robot_mode)),
                    ("Has errors", str(snap.has_errors)),
                    ("Errors", str(snap.current_errors)),
                    ("m_ee", f"{snap.m_ee:.4f} kg"),
                    ("m_load", f"{snap.m_load:.4f} kg"),
                    ("m_total", f"{snap.m_total:.4f} kg"),
                ],
            )
        except Exception as exc:
            logger.warning("host=%s connection failed: %s", host, exc)
            return 1
    return 0


def _execution_allowed(sim: bool, yes: bool, approve_collision_behavior: bool) -> bool:
    if yes and not sim:
        logger.error(
            "[REFUSED] --yes is forbidden on live hardware; interactive confirmation is mandatory."
        )
        return False
    if not sim and not approve_collision_behavior:
        logger.error(
            "[REFUSED] Live execution requires explicit --approve-collision-behavior and "
            "on-site SOP sign-off (see docs/real-robot-sop.md)."
        )
        return False
    if not sim:
        rt_status = _check_realtime_kernel()
        if rt_status != "PREEMPT_RT enabled (1)":
            logger.error(f"[REFUSED] Live execution requires PREEMPT_RT kernel ({rt_status}).")
            return False

    return True


def _motion_confirmation(sim: bool, yes: bool) -> Callable[[str], bool]:
    from franka_twin.robot import default_interactive_confirm

    confirm_fn = default_interactive_confirm
    if sim:
        confirm_fn = (
            (lambda _summary: True)
            if yes
            else partial(default_interactive_confirm, require_keyword=None)
        )
    return confirm_fn


def _cmd_collect(
    profile_path: str,
    host_override: str | None,
    sim: bool,
    execute: bool,
    approve_collision_behavior: bool,
    *,
    session: str | None = None,
    stages: Sequence[str] = ("ready", "step", "dwells", "fourier"),
    load_state: str = "auto",
    dwell_profile_path: str | None = None,
    step_joints: Sequence[int] | None = None,
    fourier_amplitude: float = 0.25,
    velocity_scale: float = 0.35,
    accel_scale: float = 0.35,
    overwrite: bool = False,
    yes: bool = False,
    resume: bool = False,
    verbose: bool = False,
    fourier_window: Literal["sin4", "flat_top"] = "sin4",
) -> int:
    import numpy as np

    from franka_twin.core import check_profile_wheel_compatibility, load_profile
    from franka_twin.robot import (
        ALL_CAMPAIGN_STAGES,
        CampaignConfig,
        FrankaClient,
        assert_loopback_host,
        build_fourier_trajectory,
        build_safe_step_profile,
        get_joint_limits,
        run_acquisition_campaign,
    )
    from franka_twin.robot.campaign import load_resume_manifest
    from franka_twin.sim import RigidBodyModel

    if resume and (not execute or not session):
        logger.error("[REJECTED] --resume requires --execute and --session.")
        return 2

    profile = load_profile(profile_path)
    target_host = (
        host_override if host_override is not None else ("" if sim else profile.robot_host)
    )

    if sim:
        try:
            assert_loopback_host(target_host)
        except ValueError as exc:
            logger.error(f"[REJECTED] --sim requires explicit loopback --host: {exc}")
            return 2

    compat_ok, compat_msg = check_profile_wheel_compatibility(profile)
    print_kv_panel(
        "Collect",
        [
            (
                "Profile",
                f"{profile.name} ({profile.robot_model}, server_v{profile.server_version})",
            ),
            ("Control", profile.control_mode),
            ("Fourier window", fourier_window),
            ("Mode", ("Simulation" if sim else "Live") if execute else "Dry-run"),
        ],
    )
    columns = ("Check", "Status", "Details")
    checks = [("Wheel compatibility", "OK" if compat_ok else "MISMATCH", compat_msg)]
    if not compat_ok and execute:
        print_status_table("Preflight", columns, checks)
        logger.error("[REJECTED] Refusing to execute with incompatible wheel/profile.")
        return 2

    tool_box_raw = profile.raw.get("fallback_collision_box_m")
    tool_box = tuple(float(v) for v in tool_box_raw) if tool_box_raw is not None else None
    rb = RigidBodyModel(profile.robot_model, tool_collision_box_m=tool_box)  # type: ignore[arg-type]
    colliding, contacts = rb.check_self_collision(profile.ready_rad)
    checks.append(
        (
            "Ready self-collision",
            "COLLISION" if colliding else "CLEAR",
            f"{len(contacts)} contacts, tool_box={tool_box}",
        )
    )

    step_cfg = profile.raw.get("latency_step", {})
    if step_cfg.get("enabled", False):
        amps = step_cfg.get("step_torque_Nm", [3.0, 3.0, 3.0, 3.0, 1.5, 1.5, 1.0])
        t_step, _ = build_safe_step_profile(
            0,
            float(amps[0]),
            baseline_s=float(step_cfg.get("baseline_s", 0.5)),
            step_duration_s=float(step_cfg.get("step_duration_s", 0.15)),
        )
        checks.append(
            (
                "Torque-step template",
                "OK",
                f"{len(t_step)} samples ({fmt_duration(t_step[-1])}), axes={step_cfg.get('joint_indices')}",
            )
        )
    else:
        checks.append(("Torque-step template", "Skipped", "Disabled in profile"))

    lower, upper = get_joint_limits(profile.robot_model)
    _, q_f, dq_f, ddq_f = build_fourier_trajectory(
        profile.ready_rad,
        duration_s=8.0,
        amplitude=0.18,
        window=fourier_window,
        lower_limits=lower + 0.05,
        upper_limits=upper - 0.05,
    )
    # Full dense stride=1 trajectory safety check (limits + arm & tool self-collision).
    traj_ok, traj_issues = rb.check_trajectory_safety(q_f, dq_f, ddq_f, stride=1, margin_rad=0.02)
    details = f"stride=1, n={len(q_f)}, max |dq|={np.max(np.abs(dq_f)):.3f} rad/s"
    if not traj_ok:
        details += f", {len(traj_issues)} issues: {traj_issues[:3]}"
    checks.append(("Fourier dense", "OK" if traj_ok else "REJECTED", details))
    print_status_table("Preflight", columns, checks)

    if not execute:
        print("Dry-run preflight complete. No robot connection was attempted.")
        print_next_steps(
            [
                ("Check environment", f"uv run franka-twin doctor --model {profile.robot_model}"),
                ("Review options", "uv run franka-twin collect --help"),
            ]
        )
        return 0 if (compat_ok and not colliding and traj_ok) else 1

    if colliding or not traj_ok:
        logger.error("[REJECTED] Campaign preflight failed.")
        return 2
    if not session:
        logger.error("[REJECTED] --execute requires --session <output_dir>.")
        return 2
    if not _execution_allowed(sim, yes, approve_collision_behavior):
        return 2

    expanded_stages = ALL_CAMPAIGN_STAGES if "all" in stages else tuple(stages)
    dwell_prof = load_profile(dwell_profile_path) if dwell_profile_path else None
    cfg = CampaignConfig(
        profile=profile,
        session_dir=Path(session),
        stages=expanded_stages,  # type: ignore[arg-type]
        load_state=load_state,  # type: ignore[arg-type]
        dwell_profile=dwell_prof,
        step_joints=tuple(int(j) for j in step_joints) if step_joints is not None else None,
        fourier_amplitude_rad=float(fourier_amplitude),
        fourier_window=fourier_window,
        velocity_scale=float(velocity_scale),
        accel_scale=float(accel_scale),
        overwrite=bool(overwrite),
        resume=resume,
    )
    if resume:
        try:
            load_resume_manifest(cfg, sim=sim)
        except ValueError as exc:
            logger.error("[REJECTED] %s", exc)
            return 2
    configure_logging(verbose=verbose, log_file=Path(session) / "campaign.log")
    client = FrankaClient(
        host=target_host,
        model=profile.robot_model,  # type: ignore[arg-type]
        sim=sim,
        allow_collision_behavior_write=approve_collision_behavior,
    )
    confirm_fn = _motion_confirmation(sim, yes)
    res = run_acquisition_campaign(client, cfg, confirm_fn=confirm_fn)
    print_kv_panel(
        "Campaign complete",
        [
            ("Session", str(res.session_dir)),
            ("Saved runs", ", ".join(res.saved_runs) or "—"),
            ("Executed stages", ", ".join(res.executed_stages) or "—"),
            ("Skipped stages", ", ".join(res.skipped_stages) or "—"),
            ("Manifest", str(res.manifest_path)),
        ],
    )
    console = Console()
    if res.skipped_stages or res.saved_runs:
        console.rule("Next steps", style="green")
    if res.skipped_stages:
        cmd = [
            "franka-twin",
            "collect",
            "--execute",
            "--resume",
            "--session",
            session,
            "--profile",
            profile_path,
            "--host",
            target_host,
            "--stages",
            *stages,
            "--load-state",
            load_state,
            "--fourier-amplitude",
            str(fourier_amplitude),
            "--velocity-scale",
            str(velocity_scale),
            "--accel-scale",
            str(accel_scale),
        ]
        cmd.append("--sim" if sim else "--approve-collision-behavior")
        if fourier_window != "sin4":
            cmd.extend(["--fourier-window", fourier_window])
        if dwell_profile_path:
            cmd.extend(["--dwell-profile", dwell_profile_path])
        if step_joints:
            cmd.extend(["--step-joints", *map(str, step_joints)])
        console.print(join(cmd), markup=False, highlight=False, soft_wrap=True)
    if res.saved_runs:
        console.print(
            f"franka-twin calibrate --session {quote(session)} --output outputs/calibration",
            markup=False,
            highlight=False,
            soft_wrap=True,
        )
    return 0


def _cmd_ablation(args: argparse.Namespace) -> int:
    from franka_twin.core import check_profile_wheel_compatibility, load_profile, load_run
    from franka_twin.robot import (
        CalibratedParameters,
        FrankaClient,
        assert_loopback_host,
        compare_ablation_runs,
        run_ablation_campaign,
    )
    from franka_twin.robot.ablation import format_reduction, write_ablation_report
    from franka_twin.sim import RigidBodyModel

    conditions = args.conditions or ABLATION_CONDITIONS
    output = args.output or args.score_dir
    if args.execute:
        if not args.params or not output:
            raise ValueError("--execute requires --params and --output")
        if args.sim:
            assert_loopback_host(args.host or "")
        if not _execution_allowed(args.sim, args.yes, args.approve_collision_behavior):
            return 2
        profile = load_profile(args.profile)
        compatible, reason = check_profile_wheel_compatibility(profile)
        if not compatible:
            raise ValueError(reason)
        params = CalibratedParameters.from_json(args.params)
        if not (args.model or profile.robot_model) == profile.robot_model == params.robot_model:
            raise ValueError("Robot model must match profile and calibration")
        if not params.approved and any(name != "baseline" for name in conditions):
            raise PermissionError("Non-baseline conditions require an approved calibration")
        client = FrankaClient(
            host=args.host if args.host is not None else profile.robot_host,
            model=profile.robot_model,
            sim=args.sim,
            allow_collision_behavior_write=args.approve_collision_behavior,
        )
        report = run_ablation_campaign(
            client,
            profile,
            params,
            output,
            conditions=conditions,
            friction_discount=args.friction_discount,
            fourier_amplitude_rad=args.fourier_amplitude,
            duration_s=args.duration,
            velocity_scale=args.velocity_scale,
            accel_scale=args.accel_scale,
            load_registration=args.load_registration,
            overwrite=args.overwrite,
            confirm_fn=_motion_confirmation(args.sim, args.yes),
        )
    else:
        runs = {
            name: load_run(args.score_dir / name)
            for name in conditions
            if args.conditions or (args.score_dir / name).exists()
        }
        if not runs:
            raise ValueError(f"No ablation Runs found in {args.score_dir}")
        params = CalibratedParameters.from_json(args.params) if args.params else None
        recorded = next(iter(runs.values())).meta.get("robot_model")
        model = args.model or recorded or (params.robot_model if params else "panda")
        report = compare_ablation_runs(
            runs,
            RigidBodyModel(model),
            params=params,
            verify_reference=bool(getattr(args, "verify_reference", False)),
        )
        write_ablation_report(output, report)

    rows = []
    for name, row in report["metrics"].items():
        delta = report["deltas_vs_baseline"].get(name, {})
        rows.append(
            (
                name,
                f"{row['joint_rmse_deg_all7']:.4f}",
                format_reduction(delta.get("joint_rmse_reduction_pct")),
                f"{row['ee_rmse_mm']:.3f}",
                format_reduction(delta.get("ee_rmse_reduction_pct")),
            )
        )
    print_status_table(
        "Closed-loop ablation · RMSE and reduction vs baseline",
        ("Condition", "All 7 (°)", "Joint Δ", "EE (mm)", "EE Δ"),
        rows,
        right_align=range(1, 5),
    )
    for warning in report["warnings"]:
        logger.warning("%s", warning)
    print_next_steps(
        [
            ("Review tracking", f"cat {quote(str(output / 'ablation_report.md'))}"),
            (
                "Inspect scores",
                f"python -m json.tool {quote(str(output / 'ablation_report.json'))}",
            ),
        ]
    )
    return 0


def _cmd_calibrate(
    session: str,
    output: str,
    models: Sequence[str],
    no_neural: bool,
    full_inertia: bool,
    no_plot: bool,
    delay_override: int | None = None,
    armature_mode: Literal["default", "zero", "iv"] = "default",
    estimate_bias: bool = False,
) -> int:
    from franka_twin.ident.pipeline import run_offline_calibration

    report = run_offline_calibration(
        session,
        output,
        models=tuple(models),  # type: ignore[arg-type]
        no_neural=no_neural,
        full_inertia=full_inertia,
        generate_plots=not no_plot,
        delay_override=delay_override,
        armature_mode=armature_mode,
        estimate_bias=estimate_bias,
    )
    _show_calibration(report, "Offline calibration")
    return 0


def _cmd_eval(
    run: Path, params: Path, output: Path, plot: bool, *, verify_reference: bool = False
) -> int:
    from franka_twin.sim.report import evaluate_run_against_params, score_cells

    report = evaluate_run_against_params(
        run, params, output, generate_plots=plot, verify_reference=verify_reference
    )
    coverage = report["coverage"]
    print_kv_panel(
        "Offline evaluation",
        [
            ("Run", str(run)),
            (
                "Capture",
                f"{coverage['num_samples']} samples, {fmt_duration(coverage['duration_s'])}",
            ),
            ("Calibrated", f"{report['friction_model']}, {report['delay_steps']} ticks"),
            ("Output", str(output)),
        ],
    )
    print_status_table(
        "All-7 · L1 torque RMSE (N·m), L2 endpoint MAE (°), L3 position RMSE (°)",
        ("Model", "L1", "L2 100 ms", "500 ms", "1 s", "L3"),
        [[name, *score_cells(scores)] for name, scores in report["models"].items()],
        right_align=range(1, 6),
    )
    for warning in report["warnings"]:
        logger.warning("%s", warning)
    print_next_steps(
        [
            ("Read report", f"cat {quote(str(output / 'report.md'))}"),
            ("Inspect scores", f"python -m json.tool {quote(str(output / 'eval_report.json'))}"),
        ]
    )
    return 0


def _cmd_export_load(params: Path, output: Path, tool_name: str) -> int:
    from franka_twin.core import export_calibrated_load

    desk = export_calibrated_load(params, output, tool_name=tool_name)
    source = desk["inertia_source"]
    print_kv_panel(
        "Payload export",
        [
            ("Tool", f"{tool_name} ({desk['robot_model']})"),
            ("Mass", f"{desk['mass_kg']:g} kg"),
            ("Inertia", source if source == "full_dynamic" else f"{source} (approximate)"),
            ("Approval", "Approved" if desk["approved"] else "Unapproved"),
            ("Output", str(output)),
        ],
    )
    print_next_steps(
        [
            ("Review checklist", f"cat {quote(str(output / 'deploy_summary.md'))}"),
            ("Registration", desk["anti_double_load_note"]),
        ]
    )
    return 0


def _show_report(
    title: str, rows: list[tuple[str, str]], path: Path, figures: Sequence[str] = ()
) -> None:
    if figures:
        rows.append(("Figures", ", ".join(figures)))
    print_kv_panel(title, rows)
    print_next_steps([("View report", f"python -m json.tool {quote(str(path))}")])


def _show_calibration(report: dict, title: str) -> None:
    winner = report["selected_model"]
    test = report["test_final"]
    rows = [
        ("Output", str(report["output_dir"])),
        ("Armature source", report["armature_source"]),
        (
            "Latency",
            f"{report['delay_steps']} ticks, momentum (20 ticks)={report['latency']['momentum_20tick']['best_lag']}",
        ),
    ]
    p = report["payload"]
    if p is None:
        rows.append(("Payload", "None (bare arm)"))
    else:
        rows.append(
            (
                "Payload",
                f"{p['mass_kg']:.4f} kg, held-out RMS {p['heldout_gravity_rms_nm']:.4f} N·m",
            )
        )
        rows.append(
            ("Inertia", f"{p['inertia_source']} (accepted={p['dynamic_inertia_accepted']})")
        )
    if ie := report["inertia_excitability"]:
        gain = ie["sigma_min_gain"]
        gain_text = "—" if gain is None else f"{gain:.2f}x"
        rows.append(
            (
                "Wrist gain",
                f"{gain_text} (Fourier={ie['fourier_sigma_min']:.4e}, wrist={ie['wrist_sigma_min']:.4e})",
            )
        )
    rows.append(("Selected model", f"{winner} (val_select)"))
    error = f"{test[winner]['l1']['rmse_nm']['all_7']:.4f} N·m"
    if "M0" in test and winner != "M0":
        error += f" (M0={test['M0']['l1']['rmse_nm']['all_7']:.4f} N·m)"
    rows.append(("Test L1 RMSE", error))
    for warning in report.get("warnings", []):
        logger.warning("%s", warning)
    _show_report(
        title, rows, Path(report["output_dir"]) / "calibration_report.json", report["figures"]
    )


def _run_m1_summary(output: Path, delay: int, seed: int, no_plot: bool, no_save_runs: bool) -> None:
    from franka_twin.sim.experiment import run_m1_offline_experiment

    summary = run_m1_offline_experiment(
        output,
        delay_steps=delay,
        seed=seed,
        save_runs=not no_save_runs,
        generate_plots=not no_plot,
    )
    step_sum = summary["step_7axis"]
    lag_sweep = summary["step_lag_sweep"]
    mom_clean = summary["momentum_clean"]
    mom_noisy = summary["momentum_noisy"]
    chirp_clean = summary["chirp_clean"]
    chirp_noisy = summary["chirp_noisy"]
    faults = summary["fault_rejections"]
    _show_report(
        "M1 offline experiment",
        [
            ("Output", str(summary["output_dir"])),
            (
                "Step (7 axes)",
                f"consensus={step_sum['consensus_delay_steps']} "
                f"(valid {step_sum['valid_count']}/{step_sum['total_count']}, truth={delay})",
            ),
            ("Lag sweep (0..10)", f"{lag_sweep['exact_matches']}/{lag_sweep['total']} exact"),
            (
                "Momentum",
                f"clean={mom_clean['best_lag']} (ambiguous={mom_clean['is_ambiguous']}), "
                f"noisy={mom_noisy['best_lag']} (ambiguous={mom_noisy['is_ambiguous']})",
            ),
            (
                "Chirp FRF (ZOH)",
                f"clean={chirp_clean['delay_steps']} ({chirp_clean['zoh_corrected_delay_ms']:.3f} ms), "
                f"noisy={chirp_noisy['delay_steps']} ({chirp_noisy['zoh_corrected_delay_ms']:.3f} ms)",
            ),
            ("Fault rejections", f"{sum(faults.values())}/{len(faults)}"),
        ],
        output / "summary.json",
        summary["figures"],
    )


def _run_m2_summary(output: Path, delay: int, seed: int, no_plot: bool) -> None:
    from franka_twin.ident.pipeline import run_offline_calibration
    from franka_twin.sim.synthetic import generate_m2_calibration_session

    session_dir = output / "session"
    generate_m2_calibration_session(
        session_dir, delay_steps=delay, true_friction_model="M3", seed=seed
    )
    report = run_offline_calibration(
        session_dir,
        output,
        models=("M0", "M1", "M2", "M3", "M4"),
        no_neural=True,
        full_inertia=True,
        generate_plots=not no_plot,
    )
    _show_calibration(report, "M2 offline calibration")


def _load_poses_and_center(path: str | Path) -> tuple[object, object]:
    import json

    import numpy as np
    import yaml

    p = Path(path)
    text = p.read_text(encoding="utf-8")
    raw = json.loads(text) if p.suffix.lower() == ".json" else yaml.safe_load(text)
    if isinstance(raw, dict):
        center = raw.get("board_center_in_base_m")
        if "poses_rad" in raw:
            return np.asarray(raw["poses_rad"], dtype=np.float64), center
        if "poses_deg" in raw:
            return np.deg2rad(np.asarray(raw["poses_deg"], dtype=np.float64)), center
    raise ValueError(
        f"Poses file {p} must be JSON/YAML containing 'poses_deg' or 'poses_rad' (N x 7)."
    )


def _cmd_preview(args: argparse.Namespace) -> int:
    import numpy as np

    from franka_twin.core import load_profile
    from franka_twin.handeye import BoardSpec, board_spec_from_profile
    from franka_twin.robot import ALL_CAMPAIGN_STAGES
    from franka_twin.sim import (
        RigidBodyModel,
        audit_preview_segments,
        build_collect_preview_segments,
        build_handeye_preview_segments,
        build_preview_scene,
        print_clearance_table,
        run_trajectory_web_preview,
    )

    profile = load_profile(args.profile)
    scales = dict(velocity_scale=args.velocity_scale, accel_scale=args.accel_scale)
    center = None
    if args.poses:
        poses, center = _load_poses_and_center(args.poses)
        # Match automated capture's move duration, including the final return to ready.
        segments = build_handeye_preview_segments(profile, poses, transition_s=3.5)
    else:
        segments = build_collect_preview_segments(
            profile,
            stages=ALL_CAMPAIGN_STAGES if "all" in args.stages else args.stages,
            dwell_profile=load_profile(args.dwell_profile) if args.dwell_profile else None,
            fourier_amplitude_rad=args.fourier_amplitude,
            fourier_window=args.fourier_window,
            **scales,
        )

    board_spec = None
    if args.board_pos is not None:
        center = args.board_pos.split(",")
    if center is not None:
        xyz = np.asarray(center, dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError("Expected a finite --board-pos x,y,z in metres")
        board = board_spec_from_profile(profile) if profile.raw.get("handeye") else BoardSpec()
        transform = np.eye(4)
        transform[:3, 3] = xyz
        board_spec = dict(
            squares_x=board.squares_x,
            squares_y=board.squares_y,
            square_length_m=board.square_length_m,
            T_base_board=transform,
        )
        print(f"Visual board at {xyz.tolist()} m (excluded from collision checks).")

    spec, tool_qpos, mode = build_preview_scene(
        profile, board_spec=board_spec, tool_mjcf=args.tool_mjcf
    )
    if mode == "fallback":
        print("Using fallback_collision_box_m. Install [gripper] for the detailed mesh.")
    model = spec.compile()
    reports = audit_preview_segments(
        RigidBodyModel(profile.robot_model),
        segments,
        collision_model=model,
        tool_qpos=tool_qpos,
        **scales,
    )
    passed = print_clearance_table(reports, label=profile.name)
    if not args.check_only:
        run_trajectory_web_preview(
            model,
            segments,
            reports,
            port=args.port,
            strict_port=args.strict_port,
            tool_qpos=tool_qpos,
        )
    return 0 if passed else 1


def _handeye_frame_ids(csv: str, frame_ids: set[int | str]) -> list[int | str]:
    """Resolve integer selectors against stored IDs, including numbered live captures."""
    try:
        numbers = sorted(int(item) for item in csv.split(","))
    except ValueError as exc:
        raise ValueError("Expected comma-separated integer frame IDs") from exc
    ids = []
    for number in numbers:
        matches = [fid for fid in (number, str(number), f"frame_{number:03d}") if fid in frame_ids]
        if len(matches) != 1:
            raise ValueError(f"Unknown or ambiguous frame ID {number}")
        ids.append(matches[0])
    return ids


def _solve_handeye(
    session: str,
    model: Literal["panda", "fr3"],
    output: str | None,
    *,
    holdout_fraction: float,
    holdout_seed: int,
    localization_frames: str | None,
    scoring_frames: str | None,
    fit_joint_offsets: bool,
) -> None:
    import json

    from franka_twin.handeye import load_handeye_session, solve_handeye_ba
    from franka_twin.handeye.solve import render_handeye_report_md, split_handeye_holdout
    from franka_twin.sim import RigidBodyModel

    if (localization_frames is None) != (scoring_frames is None):
        raise ValueError("Provide --localization-frames and --scoring-frames together")
    if not 0 <= holdout_fraction < 0.8:
        raise ValueError("--holdout-fraction must be in [0, 0.8)")
    if holdout_fraction and localization_frames is not None:
        raise ValueError("Cannot combine --holdout-fraction with explicit holdout frames")

    sess = load_handeye_session(session)
    frame_ids = [f.frame_id for f in sess.frames]
    if len(set(map(str, frame_ids))) != len(frame_ids):
        raise ValueError("Frame IDs must remain unique as JSON keys")

    loc_ids, score_ids = [], []
    if holdout_fraction:
        loc_ids, score_ids = split_handeye_holdout(sess, holdout_fraction, seed=holdout_seed)
    elif localization_frames is not None and scoring_frames is not None:
        available = set(frame_ids)
        loc_ids = _handeye_frame_ids(localization_frames, available)
        score_ids = _handeye_frame_ids(scoring_frames, available)
    held = set(loc_ids) | set(score_ids)
    train_ids = [fid for fid in frame_ids if fid not in held]
    rb = RigidBodyModel(model)
    res = solve_handeye_ba(
        [sess],
        rb,
        fit_joint_offsets=fit_joint_offsets,
        localization_frame_ids=loc_ids,
        scoring_frame_ids=score_ids,
    )
    payload = {
        "session_id": sess.session_id,
        "X_flange_to_cam": res.X_flange_to_cam.tolist(),
        "train_reprojection_rms_px": res.train_reprojection_rms_px,
        "heldout_reprojection_rms_px": res.heldout_reprojection_rms_px,
        "board_translation_disp_mm": float(res.board_translation_disp_mm),
        "board_rotation_disp_deg": float(res.board_rotation_disp_deg),
        "joint_offset": res.joint_offset.to_json_dict(),
        "fit_joint_offsets": fit_joint_offsets,
        "holdout_split": {
            "train_frame_ids": train_ids,
            "localization_frame_ids": loc_ids,
            "scoring_frame_ids": score_ids,
        },
        "observability": res.observability.to_json_dict(),
        "per_frame_rms_px": {str(fid): float(rms) for (_, fid), rms in res.frame_rms_px.items()},
        "warnings": res.warnings,
    }
    encoded = json.dumps(payload, indent=2, allow_nan=False)
    report = render_handeye_report_md(payload)
    out_dir = Path(output) if output else Path(session) / "solve_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path, report_path = out_dir / "handeye_result.json", out_dir / "report.md"
    result_path.write_text(encoded + "\n", encoding="utf-8")
    report_path.write_text(report, encoding="utf-8")

    _show_handeye_result(payload, result_path, report_path)


def _show_handeye_result(payload: dict, result_path: Path, report_path: Path) -> None:
    split = payload["holdout_split"]
    counts = " / ".join(
        str(len(split[f"{key}_frame_ids"])) for key in ("train", "localization", "scoring")
    )
    test = payload["heldout_reprojection_rms_px"]
    print_kv_panel(
        "Hand-eye BA complete",
        [
            ("Session", payload["session_id"]),
            ("Output", str(result_path)),
            ("Train / locate / score", counts),
            ("Joint offsets", "Fitted" if payload["fit_joint_offsets"] else "Fixed"),
            ("Observability rank", f"{payload['observability']['rank']} / 7"),
            ("Training RMS", f"{payload['train_reprojection_rms_px']:.4f} px"),
            ("Held-out RMS", "—" if test is None else f"{test:.4f} px"),
            *(("Warning", warning) for warning in payload["warnings"]),
        ],
    )
    offset = payload["joint_offset"]
    rows = []
    for j, (ok, dq, std) in enumerate(
        zip(offset["observable_mask"], offset["delta_q_rad"], offset["std_rad"], strict=True), 1
    ):
        uncertainty = "—" if std is None else f"{1000 * std:.3f}"
        rows.append([f"J{j}", "Yes" if ok else "No", f"{1000 * dq:.3f}", uncertainty])
    print_status_table(
        "Joint offsets",
        ["Joint", "Observable", "Offset (mrad)", "Std (mrad)"],
        rows,
        right_align=(2, 3),
    )
    print_next_steps(
        [
            ("Read report", f"cat {quote(str(report_path))}"),
            ("Inspect results", f"python -m json.tool {quote(str(result_path))}"),
        ]
    )


def _cmd_handeye(
    action: str,
    session: str,
    model: Literal["panda", "fr3"],
    output: str | None,
    *,
    profile_path: str = "configs/dm4310_d435i.yaml",
    host_override: str | None = None,
    sim: bool = False,
    approve_collision_behavior: bool = False,
    poses_path: str | None = None,
    desk_load_mode: Literal["runtime", "bare-only", "explicit-nonzero"] = "runtime",
    confirm_per_pose: bool = False,
    return_to_ready: bool = True,
    settle_s: float = 0.5,
    min_corners: int = 12,
    width: int | None = None,
    height: int | None = None,
    save_images: bool = True,
    holdout_fraction: float = 0.0,
    holdout_seed: int = 0,
    localization_frames: str | None = None,
    scoring_frames: str | None = None,
    no_fit_offsets: bool = False,
) -> int:
    if action == "solve":
        try:
            _solve_handeye(
                session,
                model,
                output,
                holdout_fraction=holdout_fraction,
                holdout_seed=holdout_seed,
                localization_frames=localization_frames,
                scoring_frames=scoring_frames,
                fit_joint_offsets=not no_fit_offsets,
            )
        except (ValueError, OSError) as exc:
            logger.error("Hand-eye solve failed: %s", exc)
            return 2
        return 0

    from franka_twin.core import load_profile
    from franka_twin.handeye import (
        RealSenseCameraBackend,
        board_spec_from_profile,
        run_automated_handeye_capture,
        run_interactive_handeye_capture,
    )
    from franka_twin.robot import FrankaClient, assert_loopback_host

    profile = load_profile(profile_path)
    target_host = (
        host_override if host_override is not None else ("" if sim else profile.robot_host)
    )
    if sim:
        try:
            assert_loopback_host(target_host)
        except ValueError as exc:
            logger.error(f"[REJECTED] --sim requires explicit loopback --host: {exc}")
            return 2
    elif not approve_collision_behavior:
        logger.error(
            "[REFUSED] Connecting to real hardware requires explicit --approve-collision-behavior "
            "(see docs/real-robot-sop.md)."
        )
        return 2

    poses_rad = None
    if action == "auto":
        if not poses_path:
            logger.error("[REJECTED] 'handeye auto' requires --poses <file.yaml|file.json>.")
            return 2
        try:
            poses_rad, _ = _load_poses_and_center(poses_path)
        except (ValueError, OSError) as exc:
            logger.error("Invalid --poses file: %s", exc)
            return 2

    he_cfg = profile.raw.get("handeye", {})
    cam_w = int(width if width is not None else he_cfg.get("image_width", 1280))
    cam_h = int(height if height is not None else he_cfg.get("image_height", 720))
    board = board_spec_from_profile(profile)
    # Start the RealSense camera BEFORE connecting to the robot so a missing USB
    # camera exits cleanly without touching FCI or writing collision thresholds.
    try:
        camera_ctx = RealSenseCameraBackend(width=cam_w, height=cam_h)
        camera_ctx.start()
    except (ImportError, RuntimeError, OSError) as exc:
        logger.error("[CAMERA] %s", exc)
        return 2

    try:
        client = FrankaClient(
            host=target_host,
            model=profile.robot_model,  # type: ignore[arg-type]
            sim=sim,
            allow_collision_behavior_write=approve_collision_behavior,
        )
        if action == "capture":
            sess = run_interactive_handeye_capture(
                client,
                camera_ctx,
                board,
                session,
                robot_model=profile.robot_model,
                settle_s=settle_s,
                min_corners=min_corners,
                save_images=save_images,
            )
        else:
            assert poses_rad is not None
            try:
                sess = run_automated_handeye_capture(
                    client,
                    camera_ctx,
                    board,
                    poses_rad,
                    session,
                    profile=profile,
                    desk_load_mode=desk_load_mode,
                    confirm_per_pose=confirm_per_pose,
                    return_to_ready=return_to_ready,
                    settle_s=settle_s,
                    min_corners=min_corners,
                    save_images=save_images,
                )
            except RuntimeError as exc:
                if "declined by operator" in str(exc):
                    logger.info("Hand-eye auto capture cancelled by operator; no motion sent.")
                    return 0
                raise
    finally:
        camera_ctx.stop()
    print_kv_panel(
        "Hand-eye capture",
        [
            ("Session", session),
            ("Frames", str(len(sess.frames))),
            ("Dictionary", str(sess.frozen_dictionary)),
        ],
    )
    print_next_steps(
        [
            (
                "Solve",
                f"uv run franka-twin handeye solve --session {quote(session)} --model {profile.robot_model}",
            )
        ]
    )
    return 0


def _cmd_joint_offset(
    dwell_run: str | None,
    loaded_dwell_run: str | None,
    handeye_session: str | None,
    model: str,
    output: str,
) -> int:
    import json

    from franka_twin.core import load_run
    from franka_twin.handeye import load_handeye_session
    from franka_twin.ident import (
        extract_dwell_observations,
        identify_joint_offset_from_gravity,
        identify_joint_offset_fusion,
    )
    from franka_twin.sim import RigidBodyModel

    if not dwell_run and not handeye_session:
        raise ValueError("Provide at least one of --dwell-run or --handeye-session")
    rb = RigidBodyModel(model)  # type: ignore[arg-type]
    bare_obs = (
        extract_dwell_observations(load_run(dwell_run, strict=True), allow_packet_drops=True)
        if dwell_run
        else None
    )
    loaded_obs = (
        extract_dwell_observations(load_run(loaded_dwell_run, strict=True), allow_packet_drops=True)
        if loaded_dwell_run
        else None
    )
    sessions = [load_handeye_session(handeye_session)] if handeye_session else None

    if sessions is not None:
        fusion = identify_joint_offset_fusion(
            rb, bare_dwells=bare_obs, loaded_dwells=loaded_obs, handeye_sessions=sessions
        )
        est = fusion.joint_offset
    else:
        assert bare_obs is not None
        est = identify_joint_offset_from_gravity(bare_obs, rb, loaded_dwells=loaded_obs)

    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "joint_offset.json"
    out_file.write_text(json.dumps(est.to_json_dict(), indent=2) + "\n", encoding="utf-8")
    print_kv_panel("Joint-offset complete", [("Output", str(out_file)), ("Source", est.source)])
    print_joint_table(
        [("Offset", est.delta_q_rad, ".4f"), ("Std", est.std_rad, ".4f")],
        title="Joint offsets (rad)",
    )
    print_next_steps([("View report", f"python -m json.tool {quote(str(out_file))}")])
    return 0


def _run_m3_summary(output: Path, seed: int, no_plot: bool) -> None:
    from franka_twin.sim.m3_experiment import run_m3_offline_experiment

    summary = run_m3_offline_experiment(output, seed=seed, generate_plots=not no_plot)
    obs = summary["observability"]
    sv_str = ", ".join(f"{v:.2f}" for v in obs["singular_values_px_per_rad"][:5])
    rows = [
        ("Output", str(summary["output_dir"])),
        ("15-pose rank", f"{obs['rank']} | top-5 SV: [{sv_str}] px/rad"),
        ("Clean J2–J6 max error", f"{summary['clean_ba']['max_j2_j6_error_rad']:.2e} rad"),
    ]
    for mode in ("none", "gravity", "handeye", "fusion"):
        if mode in summary["modes"]:
            entry = summary["modes"][mode]
            rows.append(
                (
                    f"Noisy ({mode})",
                    f"reprojection={entry['reprojection_rms_px']:.4f} px, "
                    f"gravity={entry['gravity_rms_nm']:.6f} N·m",
                )
            )
    _show_report("M3 hand-eye and joint offsets", rows, output / "summary.json", summary["figures"])


def _cmd_sim2sim(
    suite: str, output: str, delay: int, seed: int, no_plot: bool, no_save_runs: bool
) -> int:
    out = Path(output)
    if suite == "m1":
        _run_m1_summary(out, delay, seed, no_plot, no_save_runs)
    elif suite == "m2":
        _run_m2_summary(out, delay, seed, no_plot)
    elif suite == "m3":
        _run_m3_summary(out, seed, no_plot)
    else:
        _run_m1_summary(out / "m1", delay, seed, no_plot, no_save_runs)
        _run_m2_summary(out / "m2", delay, seed, no_plot)
        _run_m3_summary(out / "m3", seed, no_plot)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(verbose=args.verbose)
    logger.debug("Running %s", args.command)
    if args.command == "preview":
        try:
            return _cmd_preview(args)
        except KeyboardInterrupt:
            return 0
        except (ValueError, OSError, RuntimeError, ImportError) as exc:
            logger.error("Preview failed: %s", exc)
            return 2
    if args.command == "panda-server":
        from franka_twin.sim.fci.model import panda_config
        from franka_twin.sim.plant import ActuatorPlant

        try:
            from franka_twin.sim.fci.server import PandaServer
        except ImportError as exc:
            parser.error(f"Run with uv run --extra fci-sim franka-twin panda-server ({exc})")
        try:
            config = panda_config(args.mjcf, args.params, register_payload=not args.unregistered)
            plant = ActuatorPlant(config, initial_q=args.q)
            if args.preview:
                from franka_twin.sim import live_plant_preview

                with live_plant_preview(plant, port=args.preview_port) as observe:
                    PandaServer(plant, on_step=observe).run()
            else:
                PandaServer(plant).run()
        except KeyboardInterrupt:
            return 0
        except (ValueError, OSError, RuntimeError, TypeError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "doctor":
        return _cmd_doctor(args.host, args.sim, args.model, args.approve_collision_behavior)
    if args.command == "collect":
        return _cmd_collect(
            args.profile,
            args.host,
            args.sim,
            args.execute,
            args.approve_collision_behavior,
            session=args.session,
            stages=args.stages,
            load_state=args.load_state,
            dwell_profile_path=args.dwell_profile,
            step_joints=args.step_joints,
            fourier_amplitude=args.fourier_amplitude,
            fourier_window=args.fourier_window,
            velocity_scale=args.velocity_scale,
            accel_scale=args.accel_scale,
            overwrite=args.overwrite,
            yes=args.yes,
            resume=args.resume,
            verbose=args.verbose,
        )
    if args.command == "ablation":
        try:
            return _cmd_ablation(args)
        except (ValueError, OSError, RuntimeError) as exc:
            logger.error("Ablation failed: %s", exc)
            return 2
    if args.command == "calibrate":
        return _cmd_calibrate(
            args.session,
            args.output,
            args.models,
            args.no_neural,
            args.full_inertia,
            args.no_plot,
            delay_override=args.delay_override,
            armature_mode=args.armature_mode,
            estimate_bias=args.estimate_bias,
        )
    if args.command in ("eval", "export-load"):
        try:
            if args.command == "eval":
                return _cmd_eval(
                    args.run,
                    args.params,
                    args.output,
                    args.plot,
                    verify_reference=bool(getattr(args, "verify_reference", False)),
                )
            return _cmd_export_load(args.params, args.output, args.tool_name)
        except (ValueError, OSError, RuntimeError) as exc:
            logger.error("%s", exc)
            return 2
    if args.command == "joint-offset":
        return _cmd_joint_offset(
            args.dwell_run,
            args.loaded_dwell_run,
            args.handeye_session,
            args.model,
            args.output,
        )
    if args.command == "handeye":
        return _cmd_handeye(
            args.action,
            args.session,
            args.model,
            args.output,
            profile_path=args.profile,
            host_override=args.host,
            sim=args.sim,
            approve_collision_behavior=args.approve_collision_behavior,
            poses_path=args.poses,
            desk_load_mode=args.desk_load_mode,
            confirm_per_pose=args.confirm_per_pose,
            return_to_ready=not args.no_return_to_ready,
            settle_s=args.settle_s,
            min_corners=args.min_corners,
            width=args.width,
            height=args.height,
            save_images=not args.no_save_images,
            holdout_fraction=args.holdout_fraction,
            holdout_seed=args.holdout_seed,
            localization_frames=args.localization_frames,
            scoring_frames=args.scoring_frames,
            no_fit_offsets=args.no_fit_offsets,
        )
    if args.command == "sim2sim":
        return _cmd_sim2sim(
            args.suite,
            args.output,
            args.delay,
            args.seed,
            args.no_plot,
            args.no_save_runs,
        )
    raise SystemExit(f"Unknown command {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
