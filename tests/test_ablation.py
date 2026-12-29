"""Offline closed-loop scoring and torque-only campaign checks."""

import json
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import franky
import numpy as np
import pytest

from franka_twin import cli
from franka_twin.core import RunData, load_profile, load_run, save_run
from franka_twin.robot import (
    ABLATION_CONDITIONS,
    CalibratedParameters,
    FrankaClient,
    PayloadSpec,
    compare_ablation_runs,
    render_ablation_report_md,
    run_ablation_campaign,
    score_ablation_run,
)
from franka_twin.sim import RigidBodyModel
from test_live_campaign_and_handeye import GRIPPER_PROFILE, _FakeRobot, _install_fake_franky

PROFILE = load_profile(GRIPPER_PROFILE)
SHORT = dict(duration_s=1.2, fourier_amplitude_rad=0.01, hold_s=0.04)


@pytest.fixture(scope="module")
def rb():
    return RigidBodyModel("panda")


@pytest.fixture
def params():
    return CalibratedParameters(
        delay_steps=2,
        payload=PayloadSpec(0.5, (0.0, 0.01, 0.04), tuple((np.eye(3) * 0.002).flatten())),
        joint_offset_rad=np.arange(1, 8) * 0.001,
        observable_mask=np.array([False, True, True, True, True, True, False]),
        friction_model="M3",
        friction_params={},
        franky_friction_approx={
            "coulomb": [0.4] * 7,
            "viscous": [0.2] * 7,
            "max_torque": [0.6] * 7,
        },
        approved=True,
    )


def synthetic_run(scale=1.0, n=120):
    ref = np.tile(PROFILE.ready_rad, (n, 1))
    zeros = np.zeros_like(ref)
    return RunData(
        meta={"robot_model": "panda", "reference_sync_verified": True},
        arrays={
            "t_abs": np.arange(n) * 0.001,
            "dt": np.r_[0.0, np.full(n - 1, 0.001)],
            "q": ref + np.deg2rad(scale * np.arange(1, 8)),
            "q_ref": ref,
            "dq_ref": zeros.copy(),
            "dq": zeros.copy(),
            "tau_J": zeros.copy(),
            "tau_cmd": zeros.copy(),
        },
    )


def test_tracking_groups_flange_and_reductions(rb):
    run = synthetic_run()
    score = score_ablation_run(run, rb, condition="baseline")
    assert score.num_samples == 120 and score.continuity_ok
    np.testing.assert_allclose(score.per_joint_rmse_deg, np.arange(1, 8))
    assert score.joint_rmse_deg_j14 == pytest.approx(np.sqrt(30 / 4))
    assert score.joint_rmse_deg_j57 == pytest.approx(np.sqrt(110 / 3))
    assert score.joint_rmse_deg_all7 == pytest.approx(np.sqrt(140 / 7))
    expected_mm = 1000 * np.linalg.norm(
        rb.flange_pose(run.arrays["q"][0])[:3, 3] - rb.flange_pose(PROFILE.ready_rad)[:3, 3]
    )
    assert score.ee_rmse_mm == pytest.approx(expected_mm)
    assert score.ee_peak_mm == pytest.approx(expected_mm)
    assert score.reversal_peak_deg == 0
    assert score.standstill_jitter_deg == pytest.approx(0, abs=1e-12)
    assert score.bidir_stop_error_deg is None
    report = compare_ablation_runs({"payload": synthetic_run(0.5), "baseline": run}, rb)
    assert report["conditions"] == ["baseline", "payload"]
    delta = report["deltas_vs_baseline"]["payload"]
    assert delta["joint_rmse_reduction_pct"] == pytest.approx(50)
    assert delta["ee_rmse_reduction_pct"] > 0
    md = render_ablation_report_md(report)
    assert "| Condition | J1–J4" in md and "| baseline |" in md
    assert "| payload |" in md and "+50.0%" in md and "None" not in md
    assert "## Warnings" in md and "No paired dwell" in md


def test_reversal_windows_quiet_intervals_paired_stops_and_saturation(rb):
    run = synthetic_run(0)
    a = run.arrays
    a["dq_ref"][20:59, 2] = 0.1
    a["dq_ref"][60:100, 2] = -0.1
    a["q"][:20] += np.deg2rad(1.0)
    a["q"][100:] -= np.deg2rad(1.0)
    a["q"][::2] += np.deg2rad(0.2)
    a["q"][1::2] -= np.deg2rad(0.2)
    a["q"][85, 2] += np.deg2rad(3.2)
    a["q"][86, 2] += np.deg2rad(8.0)  # Outside the 25-sample window.
    a["tau_cmd"][0, :4] = -0.95 * 87
    a["tau_cmd"][1, 6] = 0.95 * 12
    a["tau_cmd"][2, 6] = 0.949 * 12
    run.segments = [
        dict(role="dwell", pair_id="p", approach_dir=1, start=0, end=20),
        dict(role="dwell", pair_id="p", approach_dir=-1, start=100, end=120),
        dict(role="dwell", pair_id="unpaired", approach_dir=-1, start=85, end=87),
    ]
    score = score_ablation_run(run, rb, condition="payload")
    assert score.reversal_peak_deg == pytest.approx(3.0)
    assert score.standstill_jitter_deg == pytest.approx(0.2)
    assert score.bidir_stop_error_deg == pytest.approx(2.0)
    assert score.torque_saturation_pct == pytest.approx(100 * 2 / 120)

    a["dq_ref"][[19, 100], 2] = [1e-3, -1e-3]
    a["t_abs"][60:] += 0.001
    report = compare_ablation_runs({"payload": run}, rb)
    row = report["metrics"]["payload"]
    assert row["standstill_jitter_deg"] == row["reversal_peak_deg"] == 0
    assert not row["continuity_ok"]
    assert report["deltas_vs_baseline"] == {}
    assert "## Warnings" in render_ablation_report_md(report)


def test_masked_offsets_and_zero_baseline(rb, params):
    run = synthetic_run(0)
    offset = np.where(params.observable_mask, params.joint_offset_rad, 0)
    run.arrays["q"] -= offset
    original = run.arrays["q"].copy()
    report = compare_ablation_runs(
        {"baseline": synthetic_run(0), "payload": run, "payload_offset": run}, rb, params=params
    )
    assert report["metrics"]["payload"]["joint_rmse_deg_all7"] > 0
    assert report["metrics"]["payload_offset"]["joint_rmse_deg_all7"] == pytest.approx(0)
    assert report["metrics"]["payload_offset"]["ee_rmse_mm"] == pytest.approx(0)
    assert report["deltas_vs_baseline"]["payload"]["ee_rmse_reduction_pct"] is None
    np.testing.assert_array_equal(run.arrays["q"], original)
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("missing", ["q_ref", "dq_ref"])
def test_missing_reference(rb, missing):
    run = synthetic_run()
    del run.arrays[missing]
    with pytest.raises(ValueError, match=missing):
        score_ablation_run(run, rb, condition="baseline")


def test_long_run_only_subsamples_flange(rb):
    run = synthetic_run(0, 3000)
    run.arrays["q"][1, 1] += np.deg2rad(1)
    model = Mock(wraps=rb)
    result = score_ablation_run(run, model, condition="baseline")
    assert result.per_joint_rmse_deg[1] == pytest.approx(1 / np.sqrt(3000))
    assert model.flange_pose.call_count == 2000


@pytest.fixture
def client(monkeypatch, rb):
    _install_fake_franky(monkeypatch)
    sys.modules["franky"].FrictionCompensationParams = franky.FrictionCompensationParams
    robot = _FakeRobot(rb, PROFILE.ready_rad)

    def set_load(mass, com, inertia):
        assert robot.state.m_ee == 0 and not robot.is_in_control
        robot.state.m_load = robot.state.m_total = mass
        robot.state.F_x_Cload = com
        robot.state.I_load = inertia

    robot.set_load = Mock(side_effect=set_load)
    now = 100.0

    def sleep(seconds):
        nonlocal now
        ticks = max(1, round(seconds * 1000))
        robot.step_ticks(ticks)
        now += ticks / 1000

    clock = SimpleNamespace(monotonic=lambda: now, sleep=sleep)
    monkeypatch.setattr("franka_twin.robot.campaign.time", clock)
    monkeypatch.setattr("franka_twin.robot.client.time", clock)
    return FrankaClient(robot=robot, host="127.0.0.1", sim=True)


@pytest.mark.integration
def test_approved_campaign_and_offline_rescore(client, params, tmp_path, monkeypatch, capsys):
    prompts = []
    preflights = []
    original = RigidBodyModel.check_trajectory_safety

    def record(model, q, dq, ddq, **kwargs):
        assert kwargs["stride"] == 1
        preflights.append(q.copy())
        return original(model, q, dq, ddq, **kwargs)

    monkeypatch.setattr(RigidBodyModel, "check_trajectory_safety", record)
    offset = np.where(params.observable_mask, params.joint_offset_rad, 0)

    def confirm(summary):
        assert len(preflights) >= 2
        assert client.robot.set_load.call_count == max(0, len(prompts) - 1)
        prompts.append(summary)
        return True

    conditions = ABLATION_CONDITIONS[:3]
    report = run_ablation_campaign(
        client, PROFILE, params, tmp_path, conditions=conditions, confirm_fn=confirm, **SHORT
    )
    assert len(prompts) == 3 and all(c in msg for c, msg in zip(conditions, prompts))
    np.testing.assert_allclose(preflights[1], preflights[0] - offset)
    assert len(preflights[0]) == 1281
    assert np.ptp(preflights[0][:41], axis=0).max() == 0
    assert np.ptp(preflights[0][-41:], axis=0).max() == 0
    assert client.robot.set_load.call_count == 2
    assert len(client.robot.move_calls) == 6
    assert report["conditions"] == list(conditions)
    assert report == json.loads((tmp_path / "ablation_report.json").read_text())
    assert (tmp_path / "ablation_report.md").read_text() == render_ablation_report_md(report)
    for i, name in enumerate(conditions):
        run = load_run(tmp_path / name, strict=True)
        assert run.meta["schema_version"] == 2 and run.meta["motion_finished_seen"]
        assert run.meta["condition"] == name
        assert client.robot.move_calls[2 * i].kwargs["friction"] is None
        assert client.robot.move_calls[2 * i + 1].kwargs["_is_stop"]
        np.testing.assert_allclose(run.arrays["m_load"], 0 if i == 0 else 0.5)
        expected = run.arrays["q"] + (offset if i == 2 else 0)
        np.testing.assert_allclose(run.arrays["q_ref"], expected, atol=1e-12)
        assert report["metrics"][name]["joint_rmse_deg_all7"] == pytest.approx(0, abs=1e-10)

    monkeypatch.setattr("franka_twin.robot.FrankaClient", Mock(side_effect=AssertionError))
    out = tmp_path / "rescore"
    assert cli.main(["ablation", "--score-dir", str(tmp_path), "--output", str(out)]) == 0
    assert json.loads((out / "ablation_report.json").read_text())["metrics"] == report["metrics"]
    text = capsys.readouterr().out
    assert "Closed-loop ablation" in text and "Next steps" in text


def test_friction_and_desk_readback(client, params, tmp_path):
    state = client.robot.state
    state.m_ee = state.m_total = params.payload.mass_kg
    state.F_x_Cee, state.I_ee = params.payload.com_m, params.payload.inertia_col_major
    run_ablation_campaign(
        client,
        PROFILE,
        params,
        tmp_path,
        conditions=["payload_offset_friction"],
        confirm_fn=lambda _: True,
        load_registration="desk",
        friction_discount=0.25,
        **SHORT,
    )
    client.robot.set_load.assert_not_called()
    friction = client.robot.move_calls[0].kwargs["friction"]
    np.testing.assert_allclose(friction.coulomb, 0.1)
    np.testing.assert_allclose(friction.viscous, 0.05)
    np.testing.assert_allclose(friction.max_torque, 0.15)


def test_rejections_before_confirmation(client, params, tmp_path):
    confirm = Mock(return_value=True)
    for invalid, error, message in [
        (replace(params, approved=False), PermissionError, "approved"),
        (replace(params, joint_offset_rad=np.full(7, 4.0)), RuntimeError, "preflight"),
    ]:
        with pytest.raises(error, match=message):
            run_ablation_campaign(client, PROFILE, invalid, tmp_path, confirm_fn=confirm, **SHORT)
    client.robot.state.m_ee = client.robot.state.m_total = 0.5
    with pytest.raises(RuntimeError, match="m_ee"):
        run_ablation_campaign(
            client, PROFILE, params, tmp_path, conditions=["payload"], confirm_fn=confirm, **SHORT
        )
    confirm.assert_not_called()
    client.robot.set_load.assert_not_called()
    assert not client.robot.move_calls


def test_decline_and_fault_never_retry(client, params, tmp_path):
    confirm = Mock(return_value=False)
    report = run_ablation_campaign(client, PROFILE, params, tmp_path, confirm_fn=confirm, **SHORT)
    assert confirm.call_count == 4 and report["skipped_conditions"] == list(ABLATION_CONDITIONS)
    assert not report["metrics"] and not client.robot.move_calls
    client.robot.set_load.assert_not_called()
    client.robot._fail_on_move_index = 0
    with pytest.raises(RuntimeError, match="joint_reflex"):
        run_ablation_campaign(
            client,
            PROFILE,
            replace(params, approved=False),
            tmp_path / "fault",
            conditions=["baseline"],
            confirm_fn=lambda _: True,
            **SHORT,
        )
    assert len(client.robot.move_calls) == 1 and client.robot.recover_calls == 0


def test_cli_offline_and_refusals(params, tmp_path, monkeypatch):
    connect = Mock(side_effect=AssertionError("Unexpected connection"))
    monkeypatch.setattr("franka_twin.robot.FrankaClient", connect)
    monkeypatch.setattr(cli, "_check_realtime_kernel", lambda: "disabled")
    assert cli.main(["ablation", "--score-dir", str(tmp_path)]) == 2
    save_run(tmp_path / "baseline", synthetic_run())
    save_run(tmp_path / "payload", synthetic_run(0.4))
    assert cli.main(["ablation", "--score-dir", str(tmp_path)]) == 0
    assert "+60.0%" in (tmp_path / "ablation_report.md").read_text()
    bundle = tmp_path / "params.json"
    params.to_json(bundle)
    base = ["ablation", "--execute", "--profile", str(GRIPPER_PROFILE)]
    assert cli.main(base) == 2
    base += ["--params", str(bundle), "--output", str(tmp_path / "runs")]
    for flags in (
        [],
        ["--yes", "--approve-collision-behavior"],
        ["--approve-collision-behavior"],
        ["--sim"],
        ["--sim", "--host", "172.16.1.2"],
    ):
        assert cli.main([*base, *flags]) == 2
    connect.assert_not_called()


@pytest.mark.integration
def test_cli_sim_yes(client, params, tmp_path, monkeypatch):
    connect = Mock(return_value=client)
    monkeypatch.setattr("franka_twin.robot.FrankaClient", connect)
    bundle = tmp_path / "params.json"
    params.to_json(bundle)
    assert (
        cli.main(
            [
                "ablation",
                "--execute",
                "--profile",
                str(GRIPPER_PROFILE),
                "--params",
                str(bundle),
                "--output",
                str(tmp_path),
                "--conditions",
                "baseline",
                "--sim",
                "--host",
                "127.0.0.1",
                "--yes",
            ]
        )
        == 0
    )
    assert connect.call_args.kwargs["sim"] and len(client.robot.move_calls) == 2


def test_payload_readback_failure_aborts_before_motion(client, params, tmp_path):
    client.robot.set_load = Mock()  # The reported payload never changes.
    confirm = Mock(return_value=True)
    with pytest.raises(RuntimeError, match="readback"):
        run_ablation_campaign(
            client,
            PROFILE,
            params,
            tmp_path,
            conditions=["payload", "payload_offset"],
            confirm_fn=confirm,
            **SHORT,
        )
    confirm.assert_called_once()
    client.robot.set_load.assert_called_once()
    assert not client.robot.move_calls and client.robot.recover_calls == 0


def test_cli_live_requires_exact_run(client, params, tmp_path, monkeypatch):
    connect = Mock(return_value=client)
    monkeypatch.setattr("franka_twin.robot.FrankaClient", connect)
    monkeypatch.setattr(cli, "_check_realtime_kernel", lambda: "PREEMPT_RT enabled (1)")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    prompt = Mock(side_effect=["RUN ", "RUN"])
    monkeypatch.setattr("builtins.input", prompt)
    bundle = tmp_path / "params.json"
    params.to_json(bundle)
    args = [
        "ablation",
        "--execute",
        "--profile",
        str(GRIPPER_PROFILE),
        "--approve-collision-behavior",
        "--params",
        str(bundle),
        "--output",
        str(tmp_path),
        "--conditions",
        "baseline",
        "payload",
        "--duration",
        "1.2",
        "--fourier-amplitude",
        "0.01",
    ]
    assert cli.main(args) == 0
    assert prompt.call_count == 2 and "Type RUN" in prompt.call_args.args[0]
    assert connect.call_args.kwargs["allow_collision_behavior_write"]
    assert not connect.call_args.kwargs["sim"]
    assert not (tmp_path / "baseline").exists()
    assert load_run(tmp_path / "payload").meta["condition"] == "payload"
    assert len(client.robot.move_calls) == 2
