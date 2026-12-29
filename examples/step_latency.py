"""Estimate latency from a synthetic J4 step or one recorded step directory."""

import argparse
from pathlib import Path

from franka_twin.core import load_profile, load_run
from franka_twin.ident import estimate_step_latency_detailed
from franka_twin.sim import generate_step_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, help="Run directory containing meta.json")
    parser.add_argument(
        "--allow-packet-drops",
        action="store_true",
        help="Use only the continuous step block if all clocks agree on packet loss",
    )
    args = parser.parse_args()

    if args.run:
        run = load_run(args.run, strict=True)
        joint = run.meta.get("joint_index")
    else:
        profile = load_profile(Path(__file__).resolve().parents[1] / "configs/bare.yaml")
        joint = 3
        run = generate_step_run(
            profile,
            joint_index=joint,
            step_torque_nm=3.0,
            delay_steps=2,
            noise_std_dq=3e-4,
            seed=42,
        )

    # Use command, state and all three clocks from the same control callbacks.
    data = run.arrays
    result = estimate_step_latency_detailed(
        data["tau_cmd"],
        data["dq"],
        expected_joint=joint,
        dt=data["dt"],
        t_abs=data["t_abs"],
        t_robot_ms=data["t_robot_ms"],
        allow_packet_drops=args.allow_packet_drops,
    )
    print(
        f"J{result.joint_index + 1}  command at {result.edge_index}, response at {result.onset_index}"
    )
    print(f"Delay {result.delay_steps} ticks ({result.delay_s * 1000:.3f} ms)")
    for warning in result.warnings:
        print(warning)


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        raise SystemExit(f"Step rejected: {exc}") from exc
