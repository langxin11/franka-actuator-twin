"""Check bare Panda geometry offline. An explicitly approved live snapshot writes collision settings."""

import argparse
from pathlib import Path

import numpy as np

from franka_twin.core import check_profile_wheel_compatibility, load_profile
from franka_twin.robot import (
    FrankaClient,
    assert_bare_desk_load,
    build_fourier_trajectory,
    default_interactive_confirm,
    get_joint_limits,
)
from franka_twin.sim import RigidBodyModel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", help="Approved bare Panda address. Omit for offline checks.")
    parser.add_argument("--approve-collision-behavior", action="store_true")
    args = parser.parse_args()
    if bool(args.host) != args.approve_collision_behavior:
        parser.error("Live checks require both --host and --approve-collision-behavior")

    profile = load_profile(Path(__file__).resolve().parents[1] / "configs/bare.yaml")
    compatible, message = check_profile_wheel_compatibility(profile)
    print(message)
    if not compatible or profile.name != "bare" or profile.robot_model != "panda":
        raise SystemExit("Requires the bare Panda profile and matching wheel")

    model = RigidBodyModel("panda")
    lower, upper = get_joint_limits("panda")
    _, q, dq, ddq = build_fourier_trajectory(
        profile.ready_rad,
        duration_s=8.0,
        amplitude=0.18,
        lower_limits=lower + 0.05,
        upper_limits=upper - 0.05,
    )
    ok, issues = model.check_trajectory_safety(q, dq, ddq, stride=1, margin_rad=0.02)
    if not ok:
        raise SystemExit(f"Offline trajectory rejected: {issues[:3]}")
    print(f"Offline trajectory checked at {len(q)} samples. No motion will be sent.")
    if not args.host:
        return

    # See docs/real-robot-sop.md. Even constructing the client writes collision thresholds.
    rt = Path("/sys/kernel/realtime")
    if not rt.is_file() or rt.read_text().strip() != "1":
        raise SystemExit("PREEMPT_RT required for live checks")
    if not default_interactive_confirm(
        f"Confirm bare flange and SOP sign-off. Connect to {args.host} and write collision thresholds?"
    ):
        raise SystemExit("Cancelled before connection")
    client = FrankaClient(
        host=args.host, model="panda", sim=False, allow_collision_behavior_write=True
    )
    state = client.read_snapshot()
    print("Mode", state.robot_mode, "joint angles (deg)", np.rad2deg(state.q))
    print("m_ee, m_load, m_total (kg)", state.m_ee, state.m_load, state.m_total)
    if state.has_errors:
        raise SystemExit(f"Robot error: {state.current_errors}")
    assert_bare_desk_load(state.m_ee, state.m_load, state.m_total)


if __name__ == "__main__":
    main()
