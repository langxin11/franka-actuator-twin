"""Compare classical friction models using synthetic or recorded calibration data."""

import argparse
from datetime import datetime
from pathlib import Path

from franka_twin.ident.pipeline import run_offline_calibration
from franka_twin.sim import generate_m2_calibration_session


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "session", nargs="?", type=Path, help="Existing session, read without modification"
    )
    args = parser.parse_args()

    output = Path("outputs") / datetime.now().strftime("calibration_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    session = args.session
    if session is None:
        # Generate once. Pass this directory on the next run to compare other models.
        session = output / "session"
        print("Generating synthetic data in", session, flush=True)
        generate_m2_calibration_session(
            session, delay_steps=2, true_friction_model="M3", seed=42, overwrite=False
        )
    elif not session.is_dir():
        parser.error(f"Missing session directory: {session}")

    print("Fitting models and writing reports to", output, flush=True)
    report = run_offline_calibration(
        session,
        output,
        models=("M0", "M1", "M2", "M3", "M4"),
        full_inertia=True,
        no_neural=True,
        generate_plots=True,
    )
    # Selection uses the validation split. Only compare final errors after selection.
    print("Estimated delay (ticks)", report["delay_steps"])
    print("Selected on validation", report["selected_model"])
    for model, scores in report["test_final"].items():
        print(f"{model}  test L1 RMSE {scores['l1']['rmse_nm']['all_7']:.5f} Nm")
    for warning in report["warnings"]:
        print(warning)


if __name__ == "__main__":
    main()
