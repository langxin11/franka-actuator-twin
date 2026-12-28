"""Offline campaign prompts, checkpoints and CLI tests."""

import json
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from franka_twin import cli
from franka_twin.core.profile import load_profile
from franka_twin.core.run import is_run_dir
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


def test_failure_then_resume(client, tmp_path):
    cfg = CampaignConfig(
        load_profile(BARE_PROFILE),
        tmp_path,
        stages=("step", "chirp"),
        step_joints=(0,),
        step_polarities=(1,),
        chirp_duration_s=1.0,
    )
    path = tmp_path / "campaign_manifest.json"

    def confirm(summary):
        if "chirp" in summary:
            checkpoint = json.loads(path.read_text())
            assert checkpoint["stage_status"] == {"step_j1_pos": "done"}
            assert is_run_dir(checkpoint["saved_runs"]["step_j1_pos"])
            raise RuntimeError("injected failure")
        return True

    with pytest.raises(RuntimeError, match="injected failure"):
        run_acquisition_campaign(client, cfg, confirm_fn=confirm)
    failed = json.loads(path.read_text())
    assert failed["stage_status"] == {"step_j1_pos": "done", "chirp": "failed"}
    assert client.robot.recover_calls == 0
    approve = Mock(return_value=True)
    result = run_acquisition_campaign(client, replace(cfg, resume=True), confirm_fn=approve)
    approve.assert_called_once()
    assert "chirp" in approve.call_args.args[0]
    assert result.executed_stages == ["chirp"]
    assert result.saved_runs == {**failed["saved_runs"], "chirp_j4": str(tmp_path / "chirp_j4")}
    done = json.loads(path.read_text())
    assert done["created_at_utc"] == failed["created_at_utc"]
    assert done["stage_status"]["chirp"] == "done"
    (tmp_path / "chirp_j4").rename(tmp_path / "moved")
    rerun = run_acquisition_campaign(client, replace(cfg, resume=True), confirm_fn=lambda _: True)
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


def test_cli_resume_and_logging(tmp_path, client, monkeypatch, capsys):
    monkeypatch.setattr("franka_twin.robot.FrankaClient", Mock(return_value=client))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", Mock(side_effect=["y", "yes", "n"]))
    args = sim_args(tmp_path / "with space")
    assert cli.main(args) == 0
    output = capsys.readouterr().out
    assert "--resume" in output and "franka-twin calibrate --session" in output
    assert "Span (deg)" in output and "Continuity" in output
    before = len(client.robot.move_calls)
    assert cli.main([*args, "--resume", "--yes"]) == 0
    assert len(client.robot.move_calls) == before + 2
    session = tmp_path / "with space"
    log = (session / "campaign.log").read_text()
    assert "skipping completed ready" in log and "skipping completed step_j1_pos" in log
    assert "Skipped step_j1_neg" in log and "Saved " in log
    manifest = json.loads((session / "campaign_manifest.json").read_text())
    assert set(manifest["saved_runs"]) == {"step_j1_pos", "step_j1_neg"}
    assert manifest["skipped_stages"] == []
    assert "--resume" not in capsys.readouterr().out


def test_declining_return_to_ready_prevents_motion(tmp_path, client):
    client.robot.state.q[0] += 0.1
    cfg = CampaignConfig(load_profile(BARE_PROFILE), tmp_path, stages=("chirp",))
    decline = Mock(return_value=False)
    result = run_acquisition_campaign(client, cfg, confirm_fn=decline)
    decline.assert_called_once()
    assert result.skipped_stages == ["chirp"]
    assert client.robot.move_calls == []


def test_cli_sim_yes_creates_log(tmp_path, client, monkeypatch):
    monkeypatch.setattr("franka_twin.robot.FrankaClient", Mock(return_value=client))
    assert cli.main([*sim_args(tmp_path), "--yes"]) == 0
    assert "Saved " in (tmp_path / "campaign.log").read_text()
