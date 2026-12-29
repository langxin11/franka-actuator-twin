"""Compare synthetic offset estimates or solve a recorded hand-eye session offline."""

import argparse
from datetime import datetime
from pathlib import Path

from franka_twin.handeye import load_handeye_session, solve_handeye_ba
from franka_twin.sim import RigidBodyModel, run_m3_offline_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", nargs="?", type=Path, help="Recorded hand-eye session directory")
    args = parser.parse_args()

    if args.session is not None:
        session = load_handeye_session(args.session)
        print(f"{len(session.frames)} frames from {session.session_id}")
        robot = RigidBodyModel("panda")
        result = solve_handeye_ba([session], robot, fit_joint_offsets=True)
        print("Flange to camera transform", result.X_flange_to_cam, sep="\n")
        print("Training reprojection RMS (px)", result.train_reprojection_rms_px)
        print("Joint offsets (mrad)", 1000 * result.joint_offset.delta_q_rad)
        return

    output = Path("outputs") / datetime.now().strftime("handeye_%Y%m%d_%H%M%S_%f")
    summary = run_m3_offline_experiment(output, seed=42, generate_plots=True)
    print("Observable joints", summary["observability"]["observable_mask"])
    for mode, scores in summary["modes"].items():
        print(f"{mode:10s} J2-J6 RMSE {scores['j2_j6_rmse_mrad']:.4f} mrad")
    print("Report and figures", output)


if __name__ == "__main__":
    main()
