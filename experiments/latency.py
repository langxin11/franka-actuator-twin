"""Compare seven-axis steps, momentum balance and chirp estimates on simulated runs."""

from datetime import datetime
from pathlib import Path

from franka_twin.sim import run_m1_offline_experiment


def main() -> None:
    output = Path("outputs") / datetime.now().strftime("latency_%Y%m%d_%H%M%S_%f")
    print("Saving runs and figures to", output, flush=True)
    summary = run_m1_offline_experiment(
        output, delay_steps=2, seed=42, save_runs=True, generate_plots=True
    )
    print("Injected delay (ticks)", summary["ground_truth_delay_steps"])
    print("Seven-axis consensus", summary["step_7axis"]["consensus_delay_steps"])
    for case in ("momentum_clean", "momentum_noisy"):
        result = summary[case]
        print(case, "ambiguous" if result["is_ambiguous"] else result["best_lag"])
    for case in ("chirp_clean", "chirp_noisy"):
        print(case, summary[case]["delay_steps"])


if __name__ == "__main__":
    main()
