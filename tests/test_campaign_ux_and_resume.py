"""Offline campaign prompts, checkpoints and CLI tests."""

import json
import math
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from franka_twin import cli
from franka_twin.core.profile import load_profile
from franka_twin.core.run import is_run_dir, load_run
from franka_twin.robot.campaign import (
    CampaignConfig,
    _write_manifest_atomic,
    default_interactive_confirm,
    run_acquisition_campaign,
)
from franka_twin.robot.client import FrankaClient
from franka_twin.sim import RigidBodyModel
from test_live_campaign_and_handeye import BARE_PROFILE, _FakeRobot, _install_fake_franky


def test_noninteractive_refused(monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    with pytest.raises(RuntimeError, match="TTY"):
        default_interactive_confirm("stage")


@pytest.mark.parametrize("answer", ["", "y", "yes", "run", "RUN ", "RUN"])
def test_live_keyword(monkeypatch, answer):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    prompt = Mock(return_value=answer)
    monkeypatch.setattr("builtins.input", prompt)
    assert default_interactive_confirm("stage") is (answer == "RUN")
    prompt.assert_called_once_with("Type RUN to proceed (anything else skips): ")


@pytest.mark.parametrize("answer", ["y", "yes", " RUN "])
def test_sim_prompt(monkeypatch, answer):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: answer)
    assert default_interactive_confirm("stage", require_keyword=None)


@pytest.fixture
def client(monkeypatch):
    _install_fake_franky(monkeypatch)
    robot = _FakeRobot(RigidBodyModel("panda"), load_profile(BARE_PROFILE).ready_rad)
    now = 100.0

    def sleep(seconds):
        nonlocal now
        ticks = max(1, round(seconds * 1000))
        robot.step_ticks(ticks)
        now += ticks / 1000

    clock = SimpleNamespace(monotonic=lambda: now, sleep=sleep)
    monkeypatch.setattr("franka_twin.robot.campaign.time", clock)
    monkeypatch.setattr("franka_twin.robot.client.time", clock)
    return FrankaClient(host="127.0.0.1", sim=True, robot=robot)


@pytest.mark.parametrize("limit", [None, 0.75])
def test_campaign_records_tracking_torque_limit(client, tmp_path, monkeypatch, limit):
    if limit is not None:
        motion = sys.modules["franky"].JointImpedanceTrackingMotion
        params = SimpleNamespace(safety=SimpleNamespace(max_delta_tau=limit))
        monkeypatch.setattr(motion, "params", params, raising=False)
    cfg = CampaignConfig(
        load_profile(BARE_PROFILE),
        tmp_path,
        stages=("step",),
        step_joints=(0,),
        step_polarities=(1,),
        step_period_s=0.05,
    )
    result = run_acquisition_campaign(client, cfg, confirm_fn=lambda _: True)
    recorded = load_run(result.saved_runs["step_j1_pos"]).meta["max_delta_tau"]
    assert math.isfinite(recorded) and recorded > 0
    assert recorded == (1.0 if limit is None else limit)


@pytest.mark.integration
def test_stage_level_confirmation_runs_subruns_continuously(client, tmp_path):
    cfg = CampaignConfig(
        load_profile(BARE_PROFILE),
        tmp_path,
        stages=("ready", "step", "fourier", "wrist", "chirp"),
        step_joints=(0, 3),
        step_polarities=(1, -1),
        fourier_amplitude_rad=0.10,
        fourier_base_duration_s=5.0,
        wrist_duration_s=8.0,
        chirp_duration_s=1.0,
        ready_duration_s=0.5,
        stream_period_s=0.05,
        step_period_s=0.05,
    )
    prompts: list[str] = []

    def confirm(summary: str) -> bool:
        prompts.append(summary)
        return True

    result = run_acquisition_campaign(client, cfg, confirm_fn=confirm)
    # Exactly one confirmation per major stage, not per sub-run (4 steps + 4 fourier + 2 wrist + ready + chirp).
    assert len(prompts) == 5
    assert "ready" in prompts[0]
    assert "step_j1_pos" in prompts[1] and "step_j4_neg" in prompts[1]
    assert "03_fourier_train_slow" in prompts[2] and "06_fourier_test_final" in prompts[2]
    assert "inertia_wrist_train" in prompts[3] and "inertia_wrist_val" in prompts[3]
    assert "chirp_j4" in prompts[4]
    assert result.executed_stages == ["ready", "step", "fourier", "wrist", "chirp"]
    expected_runs = {
        "step_j1_pos",
        "step_j1_neg",
        "step_j4_pos",
        "step_j4_neg",
        "step_j4",
        "03_fourier_train_slow",
        "04_fourier_train_fast",
        "05_fourier_val_select",
        "06_fourier_test_final",
        "inertia_wrist_train",
        "inertia_wrist_val",
        "chirp_j4",
    }
    assert expected_runs <= set(result.saved_runs)
    for name in expected_runs:
        assert is_run_dir(result.saved_runs[name])

    # Resuming a fully completed session asks zero confirmations and performs zero motion.
    moves_before = len(client.robot.move_calls)
    no_prompt = Mock(side_effect=AssertionError("should not prompt when all sub-runs are done"))
    resumed = run_acquisition_campaign(client, replace(cfg, resume=True), confirm_fn=no_prompt)
    no_prompt.assert_not_called()
    assert len(client.robot.move_calls) == moves_before
    assert expected_runs <= set(resumed.saved_runs)


def test_stage_preflight_runs_before_confirmation(client, tmp_path, monkeypatch):
    cfg = CampaignConfig(
        load_profile(BARE_PROFILE),
        tmp_path,
        stages=("fourier",),
        fourier_amplitude_rad=0.10,
        fourier_base_duration_s=2.0,
        stream_period_s=0.05,
    )
    preflight_calls = 0

    def fail_on_second_subrun(*args, **kwargs):
        nonlocal preflight_calls
        preflight_calls += 1
        if preflight_calls == 2:
            raise RuntimeError("injected sub-run preflight failure")

    monkeypatch.setattr("franka_twin.robot.campaign._preflight_trajectory", fail_on_second_subrun)
    confirm = Mock(return_value=True)
    with pytest.raises(RuntimeError, match="injected sub-run preflight failure"):
        run_acquisition_campaign(client, cfg, confirm_fn=confirm)
    confirm.assert_not_called()
    assert client.robot.move_calls == []
    manifest = json.loads((tmp_path / "campaign_manifest.json").read_text())
    assert manifest["stage_status"]["04_fourier_train_fast"] == "failed"


def test_mid_stage_failure_then_subrun_resume(client, tmp_path):
    cfg = CampaignConfig(
        load_profile(BARE_PROFILE),
        tmp_path,
        stages=("step", "chirp"),
        step_joints=(0,),
        step_polarities=(1, -1),
        chirp_duration_s=1.0,
        step_period_s=0.05,
    )
    path = tmp_path / "campaign_manifest.json"
    # Fail on move index 2 (step_j1_pos uses 1 tracking move + 1 stop move -> fails starting step_j1_neg).
    client.robot._fail_on_move_index = 2

    prompts: list[str] = []

    def confirm_once(summary: str) -> bool:
        prompts.append(summary)
        return True

    with pytest.raises(RuntimeError, match="Injected joint_reflex"):
        run_acquisition_campaign(client, cfg, confirm_fn=confirm_once)
    # Prompted only once for stage `step` before continuous execution.
    assert len(prompts) == 1
    assert "step_j1_pos" in prompts[0] and "step_j1_neg" in prompts[0]
    failed = json.loads(path.read_text())
    assert failed["stage_status"] == {"step_j1_pos": "done", "step_j1_neg": "failed"}
    assert is_run_dir(failed["saved_runs"]["step_j1_pos"])
    assert "step_j1_neg" not in failed["saved_runs"]
    assert client.robot.recover_calls == 0

    # Simulate manual operator recovery before resuming: skips step_j1_pos, confirms step once for step_j1_neg only, then confirms chirp once.
    client.robot._fail_on_move_index = None
    client.robot.has_errors = False
    client.robot.state.current_errors = SimpleNamespace()
    resume_prompts: list[str] = []

    def confirm_resume(summary: str) -> bool:
        resume_prompts.append(summary)
        return True

    result = run_acquisition_campaign(client, replace(cfg, resume=True), confirm_fn=confirm_resume)
    assert len(resume_prompts) == 2
    assert "step_j1_neg" in resume_prompts[0] and "step_j1_pos" not in resume_prompts[0]
    assert "chirp" in resume_prompts[1]
    assert result.executed_stages == ["step", "chirp"]
    assert set(result.saved_runs) == {"step_j1_pos", "step_j1_neg", "chirp_j4"}
    done = json.loads(path.read_text())
    assert done["created_at_utc"] == failed["created_at_utc"]
    assert done["stage_status"] == {
        "step_j1_pos": "done",
        "step_j1_neg": "done",
        "chirp": "done",
    }

    # Missing run dir on disk forces re-run of that sub-run on resume.
    (tmp_path / "chirp_j4").rename(tmp_path / "moved")
    rerun_prompts: list[str] = []
    rerun = run_acquisition_campaign(
        client, replace(cfg, resume=True), confirm_fn=lambda s: rerun_prompts.append(s) or True
    )
    assert len(rerun_prompts) == 1 and "chirp" in rerun_prompts[0]
    assert rerun.executed_stages == ["chirp"]
    assert is_run_dir(rerun.saved_runs["chirp_j4"])


def test_atomic_replace_failure(tmp_path, monkeypatch):
    path = tmp_path / "campaign_manifest.json"
    path.write_text("{}")

    def fail(temp, destination):
        assert temp.parent == path.parent and destination == path
        assert json.loads(temp.read_text()) == {"new": True}
        raise OSError("replace failed")

    monkeypatch.setattr("franka_twin.robot.campaign.os.replace", fail)
    with pytest.raises(OSError, match="replace failed"):
        _write_manifest_atomic(path, {"new": True})
    assert path.read_text() == "{}"
    assert list(tmp_path.iterdir()) == [path]


def sim_args(session):
    return [
        "collect",
        "--profile",
        str(BARE_PROFILE),
        "--execute",
        "--session",
        str(session),
        "--sim",
        "--host",
        "127.0.0.1",
        "--stages",
        "ready",
        "step",
        "--step-joints",
        "0",
    ]


@pytest.mark.parametrize("field", ["mode", "profile", "robot_model", None])
def test_resume_guard(tmp_path, monkeypatch, field):
    cfg = CampaignConfig(load_profile(BARE_PROFILE), tmp_path, resume=True)
    if field:
        data = {"mode": "sim", "profile": "bare", "robot_model": "panda"}
        data[field] = "real" if field == "mode" else "other"
        (tmp_path / "campaign_manifest.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match=field or "Missing"):
        run_acquisition_campaign(Mock(sim=True), cfg)
    connect = Mock()
    monkeypatch.setattr("franka_twin.robot.FrankaClient", connect)
    assert cli.main([*sim_args(tmp_path), "--resume", "--yes"]) == 2
    connect.assert_not_called()
    assert not (tmp_path / "campaign.log").exists()


def test_cli_resume_flags(tmp_path):
    assert cli.main(["collect", "--resume", "--session", str(tmp_path)]) == 2
    assert cli.main(["collect", "--resume", "--execute"]) == 2


@pytest.mark.integration
def test_cli_resume_and_logging(tmp_path, client, monkeypatch, capsys):
    monkeypatch.setattr("franka_twin.robot.FrankaClient", Mock(return_value=client))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    # Two stage-level confirmations: approve `ready`, decline `step`.
    prompt = Mock(side_effect=["y", "n"])
    monkeypatch.setattr("builtins.input", prompt)
    args = sim_args(tmp_path / "with space")
    assert cli.main(args) == 0
    assert prompt.call_count == 2
    output = capsys.readouterr().out
    assert "--resume" in output
    assert "Skipped stages" in output and "step" in output
    before = len(client.robot.move_calls)
    assert cli.main([*args, "--resume", "--yes"]) == 0
    # Two step sub-runs (pos + neg), each 1 tracking move + 1 stop move = 4 moves, ready skipped.
    assert len(client.robot.move_calls) == before + 4
    session = tmp_path / "with space"
    log = (session / "campaign.log").read_text()
    assert "Resume skipping completed ready" in log
    assert "Skipped stage step" in log and "Saved " in log
    manifest = json.loads((session / "campaign_manifest.json").read_text())
    assert set(manifest["saved_runs"]) == {"step_j1_pos", "step_j1_neg"}
    assert manifest["skipped_stages"] == []
    resumed_out = capsys.readouterr().out
    assert "Span (deg)" in resumed_out and "Continuity" in resumed_out
    assert "franka-twin calibrate --session" in resumed_out
    assert "--resume" not in resumed_out


def test_declining_return_to_ready_prevents_motion(tmp_path, client):
    client.robot.state.q[0] += 0.1
    cfg = CampaignConfig(load_profile(BARE_PROFILE), tmp_path, stages=("chirp",))
    decline = Mock(return_value=False)
    result = run_acquisition_campaign(client, cfg, confirm_fn=decline)
    decline.assert_called_once()
    assert "Return to ready before stage: yes" in decline.call_args.args[0]
    assert result.skipped_stages == ["chirp"]
    assert client.robot.move_calls == []


@pytest.mark.integration
def test_cli_sim_yes_creates_log(tmp_path, client, monkeypatch):
    monkeypatch.setattr("franka_twin.robot.FrankaClient", Mock(return_value=client))
    assert cli.main([*sim_args(tmp_path), "--yes"]) == 0
    assert "Saved " in (tmp_path / "campaign.log").read_text()
