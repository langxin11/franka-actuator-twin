"""Run a bare Panda J4 step against a private local FCI simulator. Requires the fci-sim extra."""

from datetime import datetime
from pathlib import Path
from threading import Event, Thread

from franka_twin.core import check_profile_wheel_compatibility, load_profile, load_run
from franka_twin.robot import CampaignConfig, FrankaClient, run_acquisition_campaign
from franka_twin.sim import ActuatorPlant
from franka_twin.sim.fci.model import panda_config
from franka_twin.sim.fci.server import HOST, PandaServer

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    profile = load_profile(ROOT / "configs/bare.yaml")
    compatible, message = check_profile_wheel_compatibility(profile)
    if not compatible:
        raise RuntimeError(message)

    # The simulator starts at the bare profile's ready pose. J4 has zero-based index 3.
    session = ROOT / "outputs" / datetime.now().strftime("sim_j4_%Y%m%d_%H%M%S_%f")
    config = CampaignConfig(
        profile=profile,
        session_dir=session,
        stages=("step",),
        step_joints=(3,),
    )
    server = PandaServer(ActuatorPlant(panda_config()))
    server.init()  # Stop here if the local port is already occupied.
    stop = Event()
    worker = Thread(target=server.run, args=(stop,), daemon=True)
    worker.start()
    try:
        client = FrankaClient(host=HOST, model="panda", sim=True)
        print("Initial joint angles (rad)", client.read_snapshot().q)
        # Automatic confirmation is only for this local simulation.
        result = run_acquisition_campaign(client, config, confirm_fn=lambda summary: True)
        for polarity in ("pos", "neg"):
            path = result.saved_runs[f"step_j4_{polarity}"]
            run = load_run(path, strict=True)
            print(f"{path} ({run.num_samples} synchronized samples)")
    finally:
        stop.set()
        worker.join(timeout=3)
        if worker.is_alive():
            raise RuntimeError("Local simulator failed to stop")


if __name__ == "__main__":
    main()
