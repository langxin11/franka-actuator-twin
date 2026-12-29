"""Offline rigid-body, direct torque, friction and observation timing checks."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest
from numpy.testing import assert_allclose

from franka_twin.core.profile import load_profile
from franka_twin.core.run import DATASET_PATHS, RunData
from franka_twin.ident import estimate_step_latency
from franka_twin.ident.pipeline import _json_safe
from franka_twin.robot.safety import PayloadSpec
from franka_twin.sim import (
    PANDA_TORQUE_LIMITS,
    ActuatorPlant,
    JointImpedanceConfig,
    JointImpedanceController,
    PlantConfig,
    RigidBodyModel,
    TorqueStopController,
    box_qp_kkt_residual,
    frames_to_run_data,
    inertia_3x3_to_mj_fullinertia,
    rot_z,
    solve_friction_box_qp,
)
from franka_twin.sim.plant import plant_config_from_params

PROFILE = load_profile(Path(__file__).resolve().parents[1] / "configs/dm4310_d435i.yaml")
READY = PROFILE.ready_rad
DWELLS = READY + np.deg2rad(PROFILE.raw["dwell_poses_deg"][:8])
ZERO = np.zeros(7)
INERTIA = np.array([[1665, -127, 193], [-127, 1737, -150], [193, -150, 1282]]) * 1e-6
TOOL = PayloadSpec(0.757501, (0.003673, -0.003648, 0.048509), tuple(INERTIA.ravel(order="F")))


@pytest.fixture(scope="module")
def bare():
    return RigidBodyModel()


def test_dwell_observability(bare):
    def centered(fn):
        stack = np.stack([fn(q) for q in DWELLS])
        return (stack - stack.mean(axis=0)).reshape(56, -1)

    jac = centered(bare.gravity_jacobian)
    assert_allclose(
        np.linalg.norm(jac, axis=0), [0, 21.99, 16.46, 17.37, 3.09, 3.89, 0.18], atol=0.05
    )
    reg = centered(bare.payload_gravity_regressor)
    assert np.linalg.cond(reg / np.linalg.norm(reg, axis=0)) == pytest.approx(2.04, abs=0.01)


def test_payload_and_link_dynamics(bare):
    rb = RigidBodyModel(payload=TOOL)
    assert rb.model.nu == 0
    assert_allclose(
        inertia_3x3_to_mj_fullinertia(INERTIA), np.array([1665, 1737, 1282, -127, 193, -150]) * 1e-6
    )
    body = rb.model.body("payload")
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, body.iquat)
    R = rotation.reshape(3, 3)
    assert_allclose(R @ np.diag(body.inertia) @ R.T, INERTIA, atol=1e-9)
    theta = TOOL.mass_kg * np.r_[1, TOOL.com_m]
    for q in DWELLS:
        assert_allclose(
            bare.payload_gravity_regressor(q) @ theta,
            rb.gravity(q) - bare.gravity(q),
            atol=1e-10,
            rtol=0,
        )
    q = DWELLS[1]
    v = np.linspace(-0.4, 0.2, 7)
    acc = np.arange(7) - 2
    mass = rb.mass_matrix(q)
    assert np.all(np.linalg.eigvalsh(mass) > 0)
    assert_allclose(rb.inverse_dynamics(q, v, acc), mass @ acc + rb.bias_forces(q, v), atol=1e-12)
    # d(Mv)/dt - grad_q T at constant velocity is the Coriolis/centrifugal term.
    eps = 1e-5
    mdot = (rb.mass_matrix(q + eps * v) - rb.mass_matrix(q - eps * v)) / (2 * eps)
    assert_allclose(mdot @ v - rb.kinetic_energy_grad_q(q, v), rb.coriolis(q, v), atol=1e-8)


def test_geometry_collision_and_fr3(bare):
    expected = np.eye(4)
    expected[:3, :3] = rot_z(135)
    for q in DWELLS:
        assert_allclose(bare.attachment_pose(q), bare.flange_pose(q) @ expected, atol=1e-14)
    assert bare.check_self_collision(READY) == (False, [])
    hit, contacts = bare.check_self_collision([0.66, 1.72, 0.255, -2.4, -2.64, 3.69, -2.52])
    assert hit and any(a == "link0" and b == "link7" and d < 0 for a, b, d in contacts)
    fr3 = RigidBodyModel("fr3")
    assert_allclose(fr3.attachment_pose(READY), fr3.flange_pose(READY))
    assert np.isfinite(fr3.gravity(READY)).all()
    for rb in (bare, fr3):
        m = rb.model
        assert m.nu == 0
        for x in (
            m.dof_armature,
            m.dof_damping,
            m.dof_dampingpoly,
            m.dof_frictionloss,
            m.body_gravcomp,
        ):
            assert not np.any(x)


def test_m0_hover_and_unforced_energy():
    plant = ActuatorPlant(PlantConfig(friction_model="M0", payload=TOOL, registered_payload=TOOL))
    assert plant.model.nu == 7
    assert plant.model.opt.timestep == 0.001
    for _ in range(100):
        frame = plant.step(ZERO)
    assert_allclose(plant.dq, ZERO, atol=1e-14)
    assert_allclose(frame["tau_J"], plant.true_rb.gravity(READY), atol=1e-12)
    assert frame["m_total"] == frame["m_load"] == TOOL.mass_kg
    assert frame["m_ee"] == 0

    # Disable only firmware gravity support for free motion under gravity.
    plant.reg_rb.model.opt.gravity[:] = 0
    plant.reset(READY, np.linspace(-0.2, 0.2, 7))

    def energy():
        mj.mj_forward(plant.model, plant.data)
        mj.mj_energyPos(plant.model, plant.data)
        mj.mj_energyVel(plant.model, plant.data)
        return plant.data.energy.copy()

    before = energy()
    for _ in range(100):
        plant.step(ZERO)
    after = energy()
    assert after[1] > before[1] + 1
    assert after.sum() == pytest.approx(before.sum(), rel=5e-4)


@pytest.mark.parametrize("model", ["M0", "M3"])
def test_raw_angles_load_torque_and_run_schema(model):
    offset = np.linspace(-0.01, 0.02, 7)
    armature = np.linspace(0.1, 0.2, 7)
    bias = np.linspace(-0.1, 0.1, 7)
    plant = ActuatorPlant(
        PlantConfig(
            friction_model=model,
            joint_offset_rad=offset,
            armature=armature,
            bias_torque_nm=bias,
            payload=TOOL,
        )
    )
    q = DWELLS[2]
    plant.reset(q)
    first = plant.step(np.full(7, 100.0), q_ref=READY, dq_ref=offset, tau_ff=bias)
    assert set(first) == set(DATASET_PATHS)
    assert first["m_ee"] == first["m_load"] == first["m_total"] == 0
    assert_allclose(first["tau_cmd"], PANDA_TORQUE_LIMITS)
    assert_allclose(first["q"], q - offset)
    assert_allclose(first["O_T_EE"], plant.true_rb.flange_pose(q).ravel(order="F"))
    assert_allclose(first["tau_J"], plant.true_rb.gravity(q))
    assert_allclose(first["tau_J_d"], ZERO)
    mass = plant.true_rb.mass_matrix(q) + np.diag(armature)
    net = PANDA_TORQUE_LIMITS + plant.bare_rb.gravity(q - offset) - plant.true_rb.gravity(q) - bias
    acc = np.linalg.solve(mass, net)
    second = plant.step(ZERO)
    assert_allclose(second["dq"], acc * 0.001, atol=1e-12)
    assert_allclose(second["tau_J_d"], PANDA_TORQUE_LIMITS)
    assert_allclose(
        second["tau_J"],
        plant.true_rb.inverse_dynamics(second["q"] + offset, second["dq"], acc),
        atol=1e-11,
    )
    assert_allclose(second["dtau_J"], (second["tau_J"] - first["tau_J"]) * 1000)
    run = frames_to_run_data([first, second], {"backend": "sim"}, [{"start": 0, "stop": 2}])
    assert isinstance(run, RunData) and run.num_samples == 2
    assert run.meta["backend"] == "sim" and run.segments[0]["stop"] == 2
    assert run.arrays["O_T_EE"].shape == (2, 16)
    assert_allclose(run.arrays["t_robot_ms"], [0, 1])
    for key, value in zip(("q_ref", "dq_ref", "tau_ff"), (READY, offset, bias), strict=True):
        assert_allclose(run.arrays[key][0], value)


@pytest.mark.parametrize("model", ["M1", "M2"])
def test_native_damping_and_decay(model):
    params = dict(coulomb=0.1, viscous=2)
    d2, d3 = (3, 5) if model == "M2" else (0, 0)
    if model == "M2":
        params.update(d2=d2, d3=d3)
    plant = ActuatorPlant(PlantConfig(friction_model=model, friction_params=params))
    v = np.array([-2, -1, -0.5, 0, 0.5, 1, 2])
    plant.reset(READY, v)
    assert_allclose(plant.model.dof_frictionloss, 0.1)
    assert_allclose(plant.model.dof_damping, 2)
    assert_allclose(plant.model.dof_dampingpoly, np.tile([d2, d3], (7, 1)))
    assert_allclose(plant.data.qfrc_passive, -(2 * v + d2 * np.abs(v) * v + d3 * v**3), atol=1e-13)
    initial = v @ plant.true_rb.mass_matrix(READY) @ v
    for _ in range(150):
        plant.step(ZERO)
    assert plant.dq @ plant.true_rb.mass_matrix(plant.data.qpos) @ plant.dq < 0.8 * initial


def test_coupled_qp_mixed_bounds_and_fixed_axes():
    rng = np.random.default_rng(56)
    for _ in range(100):
        A = rng.normal(size=(7, 7))
        mass = A.T @ A + 0.01 * np.eye(7)
        w = rng.normal(size=7)
        lo, hi = -rng.random(7), rng.random(7)
        lo[0] = hi[0] = 0
        f = solve_friction_box_qp(mass, w, lo, hi)
        assert np.all((lo <= f) & (f <= hi))
        assert box_qp_kkt_residual(mass, w, f, lo, hi) < 1e-9
    # One saturated axis shifts the optimum on a free, coupled axis.
    assert_allclose(solve_friction_box_qp([[2, 1], [1, 2]], [2, 0], -1, 1), [1, -0.5])


@pytest.mark.parametrize("model", ["M3", "M4"])
def test_box_friction_stick_slip_and_direction(model):
    if model == "M3":
        params = dict(coulomb_neg=1.5, coulomb_pos=0.8, viscous_neg=0.4, viscous_pos=0.25)
    else:
        params = dict(coulomb=0.3, stribeck_delta=0.5, v_stribeck=0.2, viscous=0.25)
    plant = ActuatorPlant(
        PlantConfig(friction_model=model, friction_params=params, armature=np.full(7, 0.1))
    )
    assert not np.any(plant.model.dof_damping)
    assert not np.any(plant.model.dof_frictionloss)
    drive = np.linspace(-0.7, 0.7, 7)
    for _ in range(30):
        plant.step(drive)
    assert_allclose(plant.dq, ZERO, atol=1e-13)
    assert_allclose(plant.last_friction, drive, atol=1e-12)
    for sign in (1, -1):
        v = np.full(7, sign * 0.2)
        plant.reset(READY, v)
        mass = plant.true_rb.mass_matrix(READY) + np.eye(7) * 0.1
        w = mass @ v / 0.001 - plant.true_rb.coriolis(READY, v)
        if model == "M3":
            shift = (0.25 if sign > 0 else 0.4) * v
            lo, hi = shift - 1.5, shift + 0.8
        else:
            dry = 0.3 + 0.5 * np.exp(-1)
            lo, hi = 0.25 * v - dry, 0.25 * v + dry
        plant.step(ZERO)
        f = plant.last_friction
        assert box_qp_kkt_residual(mass, w, f, lo, hi) < 1e-9
        assert_allclose(f, hi if sign > 0 else lo, atol=1e-12)
        assert_allclose(plant.dq, 0.001 * np.linalg.solve(mass, w - f), atol=1e-13)
        assert_allclose(plant.data.qpos, READY + 0.001 * plant.dq)
        assert_allclose(
            plant.data.site("flange").xpos, plant.true_rb.flange_pose(plant.data.qpos)[:3, 3]
        )


def m5_params():
    rng = np.random.default_rng(52)

    def network(inputs, outputs):
        return {
            "w1": rng.normal(0, 0.3, (7, 12, inputs)),
            "b1": rng.normal(0, 0.3, (7, 12)),
            "w2": rng.normal(0, 0.3, (7, outputs, 12)),
            "b2": rng.normal(0, 0.3, (7, outputs)),
        }

    return dict(
        feature_version=1,
        cg_scale=np.arange(1.0, 8.0),
        v_transition=0.005,
        dynamic=network(4, 1),
        static=network(3, 2),
    )


def test_m5_json_prediction_and_box_qp(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    p = m5_params()
    bundle = dict(
        friction_model="M5",
        friction_params=p,
        armature=np.full(7, 0.1),
        joint_offset_rad=np.full(7, 0.01),
        delay_steps=0,
        payload=None,
    )
    config = plant_config_from_params(json.loads(json.dumps(_json_safe(bundle), allow_nan=False)))
    plant = ActuatorPlant(config)
    v = np.array([-0.2, -0.005, -0.002, 0, 0.001, 0.005, 0.2])
    plant.reset(READY, v)
    bias = plant.true_rb.bias_forces(READY, v)
    g = plant.reg_rb.gravity(plant.q_raw)
    mass = plant.true_rb.mass_matrix(READY) + np.diag(config.armature)
    u = np.linspace(-1.5, 1.5, 7)
    w = u + g - bias + mass @ v / config.dt

    def forward(net, j, x):
        hidden = np.tanh(net["w1"][j] @ x + net["b1"][j])
        return np.logaddexp(0, net["w2"][j] @ hidden + net["b2"][j])

    direction = np.array([-1, -1, 0, 0, 0, 1, 1])
    bounds = np.empty((7, 2))
    for j, speed in enumerate(abs(v)):
        q, cg = READY[j] / 2, bias[j] / p["cg_scale"][j]
        static = forward(p["static"], j, [q, direction[j], cg])
        blend = np.exp(-((speed / p["v_transition"]) ** 2))
        for i, sign in enumerate((-1, 1)):
            dynamic = forward(p["dynamic"], j, [q, sign, cg, speed])[0]
            bounds[j, i] = sign * (blend * static[i] + (1 - blend) * dynamic)
    assert_allclose(plant._friction_bounds(READY, v, bias), bounds.T, atol=1e-13)
    prediction = plant.predict_step_friction(READY, v, u, g)
    assert_allclose(plant._last_motion_dir, ZERO)
    plant.step(u)
    assert_allclose(plant._last_motion_dir, direction)
    assert_allclose(plant.last_friction, prediction, atol=1e-12)
    assert box_qp_kkt_residual(mass, w, prediction, *bounds.T) < 1e-9
    assert_allclose(plant.dq, config.dt * np.linalg.solve(mass, w - prediction))
    assert plant.dq @ prediction >= 0


def test_m5_direction_memory_is_local_to_rollout(bare):
    plant = ActuatorPlant(PlantConfig(friction_model="M5", friction_params=m5_params()))
    v = np.linspace(-0.009, 0.009, 7)
    plant.reset(READY, v)
    mass = bare.mass_matrix(READY)
    gravity = bare.gravity(READY)
    # Cancel incoming momentum in one step, then drive against the static upper bounds.
    plant.step(bare.coriolis(READY, v) - mass @ v / plant.config.dt)
    assert_allclose(plant.dq, ZERO, atol=1e-13)
    _, cold = plant._friction_bounds(READY, ZERO, gravity)
    _, warm = plant._friction_bounds(READY, ZERO, gravity, last_dir=np.sign(v))
    assert not np.allclose(cold, warm)
    drive = mass @ np.ones(7)
    plant.predict_step_friction(READY, -v, ZERO, gravity)
    assert_allclose(plant.predict_step_friction(READY, ZERO, cold + drive, gravity), cold)
    plant.step(warm + drive)
    assert_allclose(plant.last_friction, warm)
    plant.reset(READY)
    assert_allclose(plant._last_motion_dir, ZERO)
    plant.step(cold + drive)
    assert_allclose(plant.last_friction, cold)


def test_m5_smooth_blend_and_stable_softplus():
    p = m5_params()
    for name in ("static", "dynamic"):
        p[name]["w2"].fill(0)
    p["static"]["b2"][:] = [1.0, 1000.0]
    p["dynamic"]["b2"].fill(-1000.0)
    plant = ActuatorPlant(PlantConfig(friction_model="M5", friction_params=p))
    v = np.array([0, 0.001, 0.002, 0.004, 0.005, 0.01, 0.2])
    blend = np.exp(-((v / 0.005) ** 2))
    with np.errstate(over="raise"):
        lo, hi = plant._friction_bounds(READY, v, ZERO)
    assert_allclose(-lo, blend * np.logaddexp(0, 1), atol=1e-15)
    assert_allclose(hi, blend * 1000, atol=1e-15)
    assert np.all(np.diff(lo) > 0) and np.all(np.diff(hi) < 0)
    assert np.all((lo < 0) & (hi > 0))


@pytest.mark.parametrize(
    "key, value",
    [
        ("feature_version", 2),
        ("feature_version", True),
        ("cg_scale", np.ones(6)),
        ("cg_scale", [1] * 6 + [0]),
        ("cg_scale", [1] * 6 + [np.inf]),
        ("v_transition", -1),
        ("v_transition", np.nan),
        ("v_transition", [0.005]),
        ("dynamic.w1", np.zeros((7, 12, 3))),
        ("dynamic.b1", np.zeros((7, 1, 12))),
        ("static.w2", np.zeros((7, 1, 12))),
        ("static.b2", np.full((7, 2), np.nan)),
        ("dynamic.extra", 0),
        ("static", {}),
        ("extra", 1),
        ("dynamic", None),
    ],
)
def test_m5_rejects_invalid_parameters(key, value):
    params = m5_params()
    branch, _, field = key.rpartition(".")
    target = params[branch] if branch else params
    if value is None:
        del target[field]
    else:
        target[field] = value
    with pytest.raises(ValueError, match="M5"):
        ActuatorPlant(PlantConfig(friction_model="M5", friction_params=params))


@pytest.mark.parametrize("delay", range(11))
def test_pre_step_fifo_latency(delay):
    plant = ActuatorPlant(PlantConfig(friction_model="M0", delay_steps=delay))
    cmd = np.zeros((125, 7))
    cmd[100:, 3] = 3
    run = frames_to_run_data((plant.step(u) for u in cmd), meta={"backend": "sim"})
    a = run.arrays
    assert_allclose(a["tau_J_d"][1:], cmd[:-1])
    assert_allclose(a["tau_cmd"], cmd)
    assert np.flatnonzero(a["dq"][:, 3])[0] == 100 + delay + 1
    assert estimate_step_latency(a["tau_cmd"], a["dq"], noisy=False) == (delay, 3)
    plant.reset(READY)
    for _ in range(delay + 1):
        frame = plant.step(ZERO)
        assert_allclose(frame["dq"], ZERO)
        assert_allclose(frame["tau_J_d"], ZERO)


def test_impedance_composition_coriolis_and_friction_clipping(bare):
    cfg = JointImpedanceConfig(
        stiffness=np.arange(1, 8),
        damping=np.full(7, 2.0),
        constant_torque_offset=np.full(7, 0.1),
        max_delta_tau=100.0,
        max_position_error=0.1,
        compensate_coriolis=True,
        friction_comp=dict(coulomb=0.7, viscous=0.2, velocity_epsilon=0.05, max_torque=0.5),
    )
    with pytest.raises(ValueError, match="rb_model"):
        JointImpedanceController(cfg)
    ctrl = JointImpedanceController(cfg, rb_model=bare)
    v = np.array([-0.3, -0.02, -0.01, 0, 0.01, 0.02, 0.3])
    ff = np.arange(7) * 0.01
    actual = ctrl.compute_torque(READY, v, READY + 0.2, -v, ff)
    comp = np.clip(0.7 * np.tanh(v / 0.05) + 0.2 * v, -0.5, 0.5)
    expected = 0.1 * cfg.stiffness - 4 * v + 0.1 + ff + comp + bare.coriolis(READY, v)
    assert_allclose(actual, expected, atol=1e-12)


def test_soft_limits_and_command_slew():
    ctrl = JointImpedanceController(
        JointImpedanceConfig(
            ZERO, ZERO, -np.ones(7), np.ones(7), joint_limit_max_torque=0.5, max_delta_tau=0.25
        )
    )
    q = np.array([-0.95, 0.95, -0.99, 0.99, 0, 0, 0])
    v = np.array([0, 0, -1, 1, 0, 0, 0])
    assert_allclose(ctrl.compute_torque(q, v, q), [0.2, -0.2, 0.25, -0.25, 0, 0, 0])
    assert_allclose(ctrl.compute_torque(q, v, q), [0.2, -0.2, 0.5, -0.5, 0, 0, 0])
    ctrl.reset(np.ones(7))
    assert_allclose(ctrl.compute_torque(ZERO, ZERO, ZERO), 0.75)
    assert_allclose(ctrl.compute_torque(ZERO, ZERO, ZERO, tau_J_d=-np.ones(7)), -0.75)


def test_stop_ramp_speed_gate_timeout_and_slew(bare):
    stop = TorqueStopController(
        damping=np.full(7, 2.0),
        ramp_duration=0.004,
        max_duration=0.01,
        velocity_epsilon=0.02,
        compensate_coriolis=True,
        rb_model=bare,
    )
    initial = np.linspace(-1, 1, 7)
    stop.reset(initial)
    v = np.linspace(-0.2, 0.2, 7)
    target = -2 * v + bare.coriolis(READY, v)
    for k in range(5):
        assert_allclose(
            stop.compute_torque(READY, v), (1 - k / 4) * initial + k / 4 * target, atol=1e-12
        )
        assert not stop.motion_finished
    assert_allclose(stop.compute_torque(READY, ZERO), ZERO, atol=1e-12)
    assert stop.motion_finished
    stop.reset()
    assert not stop.motion_finished
    assert_allclose(stop.compute_torque(READY, ZERO, tau_J_d=initial), initial)
    stop.compute_torque(READY, ZERO, elapsed_s=0.003)
    assert not stop.motion_finished
    stop.compute_torque(READY, ZERO, elapsed_s=0.004)
    assert stop.motion_finished
    stop.reset()
    assert_allclose(stop.compute_torque(READY, v, elapsed_s=0.01, tau_J_d=np.full(7, 5.0)), 4.0)
    assert stop.motion_finished


def test_fr3_closed_loop_stop_after_impedance():
    plant = ActuatorPlant(
        PlantConfig(robot_model="fr3", friction_model="M0", armature=np.full(7, 0.1), delay_steps=2)
    )
    damping = np.full(7, 10.0)
    ctrl = JointImpedanceController(JointImpedanceConfig(np.full(7, 100.0), damping))
    ref = plant.q_raw
    ref[3] += 0.03
    for _ in range(60):
        cmd = ctrl.compute_torque(plant.q_raw, plant.dq, ref, tau_J_d=plant.tau_J_d)
        plant.step(cmd, q_ref=ref)
    assert plant.dq[3] > 0.1

    stop = TorqueStopController(
        damping=damping, ramp_duration=0.02, max_duration=1.0, velocity_epsilon=0.01
    )
    stop.reset(plant.tau_J_d)
    for k in range(1000):
        cmd = stop.compute_torque(plant.q_raw, plant.dq, tau_J_d=plant.tau_J_d)
        if k == 0:
            assert_allclose(cmd, plant.tau_J_d)
        assert np.max(np.abs(cmd - plant.tau_J_d)) <= 1.0 + 1e-12
        frame = plant.step(cmd)
        if stop.motion_finished:
            break
    assert stop.motion_finished
    assert np.max(np.abs(frame["dq"])) < stop.velocity_epsilon
