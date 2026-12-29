"""Segment, reference and evaluation regressions."""

from pathlib import Path


def test_replay_rejects_invalid_reference_and_segments() -> None:
    from franka_twin.core import RunData, load_profile
    from franka_twin.ident import estimate_momentum_latency
    from franka_twin.sim import (
        JointImpedanceConfig,
        PlantConfig,
        RigidBodyModel,
        evaluate_l3_closed_loop,
        generate_fourier_run,
    )

    repo_root = Path(__file__).resolve().parents[1]
    bare = load_profile(repo_root / "configs" / "bare.yaml")
    rb = RigidBodyModel("panda")

    # 1. String "false" for reference_active must NOT pass L3 gate
    fourier = generate_fourier_run(bare, delay_steps=2, duration_s=1.0, seed=9)
    bad_ref = RunData(
        meta={**fourier.meta, "reference_active": "false"},
        segments=fourier.segments,
        arrays=fourier.arrays,
    )
    l3 = evaluate_l3_closed_loop(
        bad_ref, PlantConfig(delay_steps=2), JointImpedanceConfig(10.0, 1.0)
    )
    assert not l3.scorable

    unusable = RunData(
        meta=dict(fourier.meta),
        segments=[{"start": 0, "end": fourier.num_samples, "usable": False}],
        arrays=fourier.arrays,
    )
    rejected = estimate_momentum_latency(unusable, rb, max_lag=6)
    assert rejected.best_lag is None and rejected.is_ambiguous

    # 2. Overlapping usable=False sub-interval must exclude samples inside a wider usable=True segment
    wide_with_hole = RunData(
        meta=dict(fourier.meta),
        segments=[
            {"id": 1, "role": "fourier", "start": 0, "end": fourier.num_samples, "usable": True},
            {"id": 2, "role": "bad", "start": 50, "end": fourier.num_samples - 50, "usable": False},
        ],
        arrays=fourier.arrays,
    )
    mom = estimate_momentum_latency(wide_with_hole, rb, max_lag=5, window_steps=10)
    assert mom.best_lag is None and mom.is_ambiguous is True


def test_shallow_contact_invalidates_friction() -> None:
    import numpy as np

    from franka_twin.sim import ActuatorPlant, PlantConfig

    # Shallow non-excluded contact penetration (<= 0.0 m) triggers contact_detected
    p = ActuatorPlant(PlantConfig(friction_model="M3"))
    q0 = p.q_raw
    q1 = np.array([0.66, 1.72, 0.255, -2.4, -2.64, 3.69, -2.52])
    for _ in range(48):
        q = 0.5 * (q0 + q1)
        _, pairs = p.true_rb.check_self_collision(q)
        if any(d < -0.00005 for _, _, d in pairs):
            q1 = q
        else:
            q0 = q
    p.reset(q)
    assert p.contact_detected is True
    assert p.last_friction_valid is False
