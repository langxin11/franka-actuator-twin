"""Offline coverage for excitation, held-out replay and flange payload exports."""

import json
import xml.etree.ElementTree as ET
from dataclasses import asdict, replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from franka_twin import cli
from franka_twin.core import export_calibrated_load, load_profile, load_run, save_run
from franka_twin.ident.pipeline import _json_safe
from franka_twin.robot import (
    CalibratedParameters,
    CampaignConfig,
    build_fourier_trajectory,
    get_joint_limits,
    run_acquisition_campaign,
)
from franka_twin.robot.safety import DEFAULT_JOINT_DAMPING, DEFAULT_JOINT_STIFFNESS
from franka_twin.sim import (
    cad_scaled_dm4310_payload,
    default_m1_friction_params,
    default_m3_friction_params,
    default_panda_armature,
    evaluate_run_against_params,
    generate_fourier_run,
    render_calibration_report_md,
    render_eval_report_md,
)
from franka_twin.sim.plant import plant_config_from_params
from test_campaign_ux_and_resume import client as client
from test_m2_mujoco_plant import m5_params


def test_flat_top_excitation_and_derivatives():
    center = load_profile("configs/bare.yaml").ready_rad
    default = build_fourier_trajectory(center)
    for a, b in zip(default, build_fourier_trajectory(center, window="sin4"), strict=True):
        assert a.tobytes() == b.tobytes()

    t, q, dq, ddq = build_fourier_trajectory(center, window="flat_top")
    np.testing.assert_array_equal(q[[0, -1]], [center, center])
    np.testing.assert_array_equal(dq[[0, -1]], 0)
    np.testing.assert_array_equal(ddq[[0, -1]], 0)
    np.testing.assert_allclose(np.gradient(q, t, axis=0, edge_order=2), dq, atol=3e-6)
    # Jerk can jump at the two joins, giving first-order differences there.
    err = np.abs(np.gradient(dq, t, axis=0, edge_order=2) - ddq)
    joins = np.isclose(t, 0.96) | np.isclose(t, 7.04)
    assert err[joins].max() < 0.003
    assert err[~joins].max() < 1e-4
    mid = (t >= 2) & (t <= 6)
    assert np.sqrt(np.mean(dq**2)) > np.sqrt(np.mean(default[2] ** 2))
    assert np.sum(dq[mid] ** 2) > np.sum(default[2][mid] ** 2)
    assert np.sum((q[mid] - center) ** 2) > np.sum((default[1][mid] - center) ** 2)


@pytest.mark.parametrize("fraction", [0.125, 0.5])
def test_flat_top_plateau_and_limits(fraction):
    lo, hi = get_joint_limits()
    center = hi - 0.01
    t, q, dq, ddq = build_fourier_trajectory(
        center,
        window="flat_top",
        taper_fraction=fraction,
        num_harmonics=1,
        lower_limits=lo,
        upper_limits=hi,
    )
    assert (q >= lo).all() and (q <= hi).all()
    middle = (t >= fraction * t[-1]) & (t <= (1 - fraction) * t[-1])
    omega = 2 * np.pi / t[-1]
    phase = omega * t[middle, None] + np.random.default_rng(0).uniform(0, 2 * np.pi, 7)
    np.testing.assert_allclose(q[middle], center + 0.0099 * np.sin(phase), atol=1e-14, rtol=0)
    np.testing.assert_allclose(dq[middle], 0.0099 * omega * np.cos(phase), atol=1e-14)
    np.testing.assert_allclose(ddq[middle], -0.0099 * omega**2 * np.sin(phase), atol=1e-14)


def test_window_validation():
    with pytest.raises(ValueError, match="window"):
        build_fourier_trajectory(np.zeros(7), window="other")
    for fraction in [0, -0.01, 0.501, np.nan, np.inf]:
        with pytest.raises(ValueError, match="taper_fraction"):
            build_fourier_trajectory(np.zeros(7), window="flat_top", taper_fraction=fraction)


@pytest.mark.integration
def test_campaign_fourier_window(tmp_path, client):
    parser = cli.build_parser()
    assert parser.parse_args(["collect"]).fourier_window == "sin4"
    args = parser.parse_args(["collect", "--fourier-window", "flat_top"])
    profile = load_profile("configs/bare.yaml")
    profile.raw["fourier"]["splits"] = [{"name": "test", "stretch": 1.0}]
    cfg = CampaignConfig(
        profile,
        tmp_path,
        stages=("fourier",),
        fourier_window=args.fourier_window,
        fourier_base_duration_s=5,
        fourier_amplitude_rad=0.05,
    )
    result = run_acquisition_campaign(client, cfg, confirm_fn=lambda _: True)
    assert json.loads(result.manifest_path.read_text())["fourier_window"] == "flat_top"
    assert load_run(result.saved_runs["test"]).meta["fourier_window"] == "flat_top"
    with pytest.raises(ValueError, match="fourier_window"):
        run_acquisition_campaign(client, replace(cfg, resume=True, fourier_window="sin4"))


@pytest.fixture
def params(tmp_path):
    path = tmp_path / "calibrated_params.json"
    data = {
        "robot_model": "panda",
        "delay_steps": 2,
        "joint_offset_rad": [0.0] * 7,
        "armature": default_panda_armature().tolist(),
        "friction_model": "M1",
        "friction_params": {k: v.tolist() for k, v in default_m1_friction_params().items()},
        "payload": {**asdict(cad_scaled_dm4310_payload()), "inertia_source": "full_dynamic"},
        "warnings": [],
    }
    path.write_text(json.dumps(data))
    return path


def test_torque_bias_is_replay_only(params):
    data = json.loads(params.read_text())
    data["bias_torque_nm"] = [-1.0] + [0.0] * 6
    params.write_text(json.dumps(data))
    replay = plant_config_from_params(data)
    np.testing.assert_array_equal(replay.bias_torque_nm, data["bias_torque_nm"])
    runtime = CalibratedParameters.from_json(params)
    assert "bias_torque_nm" not in asdict(runtime)
    assert runtime.franky_friction_approx is None
    assert runtime.friction_params == data["friction_params"]


def test_export_flange_inertia(params, tmp_path, capsys):
    out = tmp_path / "tool"
    desk = export_calibrated_load(params, out, tool_name='A & "B"')
    payload = cad_scaled_dm4310_payload()
    inertia = np.array(payload.inertia_col_major).reshape(3, 3, order="F")
    assert desk == json.loads((out / "desk_load.json").read_text())
    assert desk["robot_model"] == "panda" and desk["inertia_source"] == "full_dynamic"
    assert desk["approved"] is False
    assert "m_ee == 0" in desk["anti_double_load_note"]
    assert desk["mass_kg"] == payload.mass_kg
    np.testing.assert_array_equal(desk["F_x_Cload_m"], payload.com_m)
    np.testing.assert_array_equal(desk["I_load_col_major"], payload.inertia_col_major)
    np.testing.assert_array_equal(desk["I_load_3x3"], inertia)
    summary = (out / "deploy_summary.md").read_text()
    for text in ["Unapproved", "full_dynamic", "m_ee == 0", "set_load"]:
        assert text in summary

    urdf = ET.parse(out / "tool_inertial.urdf.xml").getroot()
    assert urdf.tag == "inertial"
    assert float(urdf.find("mass").get("value")) == payload.mass_kg
    np.testing.assert_array_equal(
        np.fromstring(urdf.find("origin").get("xyz"), sep=" "), payload.com_m
    )
    for i, j in zip(*np.triu_indices(3)):
        key = "i" + "xyz"[i] + "xyz"[j]
        assert float(urdf.find("inertia").get(key)) == inertia[i, j]

    body = ET.parse(out / "tool_body.mjcf.xml").getroot()
    assert body.tag == "body" and body.get("name") == 'A & "B"'
    mj = body.find("inertial")
    assert float(mj.get("mass")) == payload.mass_kg
    np.testing.assert_array_equal(np.fromstring(mj.get("pos"), sep=" "), payload.com_m)
    np.testing.assert_array_equal(
        np.fromstring(mj.get("fullinertia"), sep=" "),
        inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]],
    )

    data = json.loads(params.read_text())
    data["payload"]["inertia_source"] = "prior_cad_approximate"
    data["approved"] = True
    params.write_text(json.dumps(data))
    dest = tmp_path / "cli"
    assert (
        cli.main(
            ["export-load", "--params", str(params), "--output", str(dest), "--tool-name", "tool"]
        )
        == 0
    )
    assert "Next steps" in capsys.readouterr().out
    assert "approximate prior" in (dest / "deploy_summary.md").read_text()
    assert json.loads((dest / "desk_load.json").read_text())["approved"] is True
    xml = (dest / "tool_body.mjcf.xml").read_text()
    model = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{xml}</worldbody></mujoco>")
    assert model.body("tool").mass[0] == payload.mass_kg


def test_explicit_zero_load_compiles(params, tmp_path):
    data = json.loads(params.read_text())
    data["payload"] = {"mass_kg": 0, "com_m": [0] * 3, "inertia_col_major": [0] * 9}
    params.write_text(json.dumps(data))
    desk = export_calibrated_load(params, tmp_path)
    assert desk["inertia_source"] == "unknown"
    xml = (tmp_path / "tool_body.mjcf.xml").read_text()
    model = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{xml}</worldbody></mujoco>")
    assert model.body("calibrated_tool").mass[0] == 0


def test_export_rejects_invalid_payload(params, tmp_path):
    data = json.loads(params.read_text())
    original = data["payload"]
    # Diagonal entries pass triangle checks, but principal moments are 1, 1, 4.
    tensor = np.eye(3) + np.ones((3, 3))
    out = tmp_path / "invalid"
    for change, reason in [
        ({"inertia_col_major": tensor.ravel().tolist()}, "triangle"),
        ({"inertia_col_major": [0] * 9}, "positive definite"),
        ({"inertia_col_major": list(range(9))}, "symmetric"),
        ({"mass_kg": -0.1}, "mass"),
        ({"mass_kg": 0}, "zero inertia"),
        ({"mass_kg": 3.1}, "mass"),
        ({"mass_kg": float("nan")}, "mass"),
        ({"com_m": [0, 0, float("inf")]}, "COM"),
    ]:
        params.write_text(json.dumps({**data, "payload": {**original, **change}}))
        with pytest.raises(ValueError, match=reason):
            export_calibrated_load(params, out)
    params.write_text(json.dumps({**data, "payload": None}))
    assert cli.main(["export-load", "--params", str(params), "--output", str(out)]) == 2
    assert not out.exists()


@pytest.mark.integration
def test_evaluate_matching_run(params, tmp_path, capsys):
    run = generate_fourier_run(
        load_profile("configs/bare.yaml"),
        duration_s=1.25,
        amplitude=0.05,
        payload=cad_scaled_dm4310_payload(),
    )
    run.meta.update(
        reference_active=True,
        stiffness=DEFAULT_JOINT_STIFFNESS.tolist(),
        damping=DEFAULT_JOINT_DAMPING.tolist(),
        split="validation",
        role="test_final",
    )
    run_dir = save_run(tmp_path / "held out", run)
    out = tmp_path / "eval"
    args = ["eval", "--run", str(run_dir), "--params", str(params), "--output", str(out), "--plot"]
    assert cli.main(args) == 0
    assert "Next steps" in capsys.readouterr().out
    report = json.loads((out / "eval_report.json").read_text())
    assert report["figures"] and all(Path(f).is_file() for f in report["figures"])
    c = report["coverage"]
    assert c["continuity_ok"] and c["duration_s"] == 1.25 and c["num_samples"] == 1251
    for key, unit in [("q", "rad"), ("dq", "rad_s")]:
        for op in ["min", "max"]:
            np.testing.assert_array_equal(
                c[f"{key}_{op}_{unit}"], getattr(run.arrays[key], op)(axis=0)
            )
    nominal = report["models"]["Nominal"]
    calibrated = report["models"]["Calibrated"]
    assert calibrated["l1"]["rmse_nm"]["all_7"] < 0.01 * nominal["l1"]["rmse_nm"]["all_7"]
    assert calibrated["l2"]["horizons"]["1000"]["endpoint_mae_deg"]["all_7"] < 1e-6
    assert calibrated["l3"]["scorable"] and calibrated["l3"]["q_rmse_deg"]["all_7"] < 1e-6
    md = (out / "report.md").read_text()
    assert md == render_eval_report_md(report)
    for token in ["Nominal", "Calibrated", "J1–J4", "J5–J7", "All-7", "| J7 |", "Warnings"]:
        assert token in md


def test_m5_calibrated_parameters_and_closed_loop_replay(params, tmp_path):
    weights = m5_params()
    data = json.loads(params.read_text())
    data.update(
        friction_model="M5",
        friction_params=weights,
        delay_steps=0,
        armature_source="explicit_prior",
        command_lpf_cutoff_hz=None,
        warnings=["Check coverage"],
    )
    params.write_text(json.dumps(_json_safe(data), allow_nan=False))
    bundle = CalibratedParameters.from_json(params)
    assert bundle.friction_model == "M5" and not bundle.approved
    assert bundle.franky_friction_approx is None
    assert bundle.friction_params == _json_safe(weights)
    run = generate_fourier_run(
        load_profile("configs/bare.yaml"),
        duration_s=1.01,
        amplitude=0.04,
        delay_steps=0,
        friction_model="M5",
        friction_params=weights,
        payload=cad_scaled_dm4310_payload(),
    )
    run.meta.update(
        reference_active=True,
        stiffness=DEFAULT_JOINT_STIFFNESS.tolist(),
        damping=DEFAULT_JOINT_DAMPING.tolist(),
        split="validation",
        role="test_final",
    )
    path = save_run(tmp_path / "run", run)
    out = tmp_path / "eval"
    report = evaluate_run_against_params(path, params, out)
    assert report == json.loads((out / "eval_report.json").read_text())
    assert "Calibrated · M5" in (out / "report.md").read_text()
    assert "Check coverage" in report["warnings"]
    scores = report["models"]["Calibrated"]
    assert np.isfinite(scores["l1"]["rmse_nm"]["all_7"])
    assert scores["l2"]["horizons"]["1000"]["endpoint_mae_deg"]["all_7"] < 1e-8
    assert scores["l3"]["scorable"] and scores["l3"]["q_rmse_deg"]["all_7"] < 1e-8
    data["friction_params"] = default_m3_friction_params()
    params.write_text(json.dumps(_json_safe(data)))
    with pytest.raises(ValueError, match="M5"):
        evaluate_run_against_params(path, params, out)


def test_eval_bare_and_missing_reference(params, tmp_path):
    run = generate_fourier_run(load_profile("configs/bare.yaml"), duration_s=0.2, amplitude=0.001)
    path = save_run(tmp_path / "run", run)
    data = json.loads(params.read_text())
    data.update(payload=None, warnings=["Check calibration"])
    params.write_text(json.dumps(data))
    report = evaluate_run_against_params(path, params, tmp_path)
    assert json.loads((tmp_path / "eval_report.json").read_text()) == report
    assert not report["models"]["Calibrated"]["l3"]["scorable"]
    assert "Check calibration" in report["warnings"]
    assert "reference_active" in (tmp_path / "report.md").read_text()
    for key, value, match in [("friction_model", "M5", "M5"), ("robot_model", "fr3", "mismatch")]:
        params.write_text(json.dumps({**data, key: value}))
        with pytest.raises(ValueError, match=match):
            evaluate_run_against_params(path, params, tmp_path)


def test_calibration_markdown():
    scores = {
        "l1": {"rmse_nm": {"all_7": 0.123}},
        "l2": {"horizons": {1000: {"endpoint_mae_deg": {"all_7": 0.456}}}},
        "l3": {"scorable": False, "q_rmse_deg": None},
    }
    report = {
        "selected_model": "M3",
        "delay_steps": 2,
        "latency": {"step": {"delay_steps": 2}, "momentum_20tick": {"best_lag": 2}},
        "payload": {
            "mass_kg": 0.75,
            "com_flange_m": [0.01, 0, 0.05],
            "inertia_source": "full_dynamic",
            "heldout_gravity_rms_nm": 0.007,
        },
        "friction_train_rmse_nm": {"M5": [0.1] * 7},
        "val_select": {"M0": scores, "M3": scores},
        "test_final": {"M0": scores, "M3": scores},
        "warnings": ["Check coverage"],
        "figures": ["figure.pdf"],
    }
    md = render_calibration_report_md(report)
    assert md == render_calibration_report_md(json.loads(json.dumps(report)))
    for value in [
        "step",
        "momentum_20tick",
        "full_dynamic",
        "0.007",
        "val_select",
        "test_final",
        "M0",
        "M3",
        "M5",
        "0.123",
        "0.456",
        "Check coverage",
        "figure.pdf",
    ]:
        assert value in md
    assert "None" not in md and "nan" not in md
    assert "no `test_final` scores for M5" in md
    for split in ("val_select", "test_final"):
        report[split]["M5"] = scores
    md = render_calibration_report_md(report)
    assert md.count("| M5 | All-7 | 0.123 | — | — | 0.456 | — |") == 2
    assert "M5 was fitted" not in md and "cannot replay" not in md
