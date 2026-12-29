"""Offline checks for Rich output and package-scoped logging."""

import logging
from io import StringIO
from unittest.mock import Mock

import numpy as np
import pytest
from rich.console import Console

from franka_twin import cli
from franka_twin.core import (
    configure_logging,
    fmt_duration,
    print_joint_table,
    print_kv_panel,
    print_next_steps,
    print_status_table,
)


@pytest.fixture(autouse=True)
def isolate_logging(monkeypatch):
    logger = logging.getLogger("franka_twin")
    old_level = logger.level
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(logger, "propagate", True)
    yield
    for handler in logger.handlers:
        handler.close()
    logger.setLevel(old_level)


def test_duration():
    assert [fmt_duration(t) for t in (None, 0, 1.5, 42, 60, 125)] == [
        "—",
        "0s",
        "1.5s",
        "42s",
        "1m00s",
        "2m05s",
    ]


def test_render_helpers():
    console = Console(file=StringIO(), record=True, width=100)
    print_kv_panel("Profile", [("Name", "bare [test]")], console=console)
    print_joint_table([("Angles", np.arange(7), ".2f")], title="Pose", console=console)
    print_status_table(
        "Checks", ["Stage", "Count"], [["Ready", "12"]], right_align=(1,), console=console
    )
    print_next_steps([("Inspect", "franka-twin doctor")], console=console)
    output = console.export_text()
    for token in (
        "Profile",
        "bare [test]",
        "Pose",
        "Angles",
        "6.00",
        "Checks",
        "Ready",
        "12",
        "Next steps",
        "Inspect",
        "franka-twin doctor",
    ):
        assert token in output
    for joint in range(1, 8):
        assert f"J{joint}" in output


def test_configure_logging(tmp_path):
    console = Console(file=StringIO(), record=True, width=120)
    logger = configure_logging(stderr_console=console)
    assert logger.name == "franka_twin" and not logger.propagate
    assert logger.level == logging.WARNING
    external = logging.NullHandler()
    logger.addHandler(external)
    child = logger.getChild("test")
    path = tmp_path / "logs" / "cli.log"
    for _ in range(2):
        configure_logging(log_file=path, stderr_console=console)
    assert logger.level == logging.DEBUG
    assert len(logger.handlers) == 3 and external in logger.handlers
    child.debug("hidden")
    child.info("file-only")
    child.warning("warning-Δ")
    shown = console.export_text()
    assert shown.count("warning-Δ") == 1
    assert "hidden" not in shown and "file-only" not in shown
    content = path.read_text(encoding="utf-8")
    assert "hidden" not in content
    assert " INFO franka_twin.test: file-only" in content
    assert content.count("warning-Δ") == 1

    old_file = next(h for h in logger.handlers if isinstance(h, logging.FileHandler))
    configure_logging(verbose=True, log_file=path, stderr_console=console)
    assert old_file.stream is None
    child.debug("diagnostic")
    assert console.export_text().count("diagnostic") == 1
    assert path.read_text(encoding="utf-8").count("DEBUG franka_twin.test: diagnostic") == 1


def test_doctor(capsys):
    assert cli.build_parser().parse_args(["-v", "doctor"]).verbose
    assert cli.main(["doctor"]) == 0
    output = capsys.readouterr().out
    assert "franky-control" in output and "numpy" in output and "RT kernel" in output
    assert cli.main(["--verbose", "doctor", "--host", "192.0.2.1"]) == 2
    diagnostics = capsys.readouterr().err
    assert "Running doctor" in diagnostics and "REFUSED" in diagnostics


@pytest.mark.integration
def test_collect_dry_run(capsys):
    assert cli.main(["collect", "--profile", "configs/bare.yaml"]) == 0
    output = capsys.readouterr().out
    for token in (
        "bare",
        "Preflight",
        "Wheel compatibility",
        "Ready self-collision",
        "Torque-step template",
        "Fourier dense",
        "stride=1",
        "No robot connection was attempted",
        "Next steps",
    ):
        assert token in output


def test_doctor_snapshot_and_connection_failure(monkeypatch, capsys):
    client = Mock()
    read = client.return_value.read_snapshot
    read.return_value = Mock(
        robot_mode="Idle", has_errors=False, current_errors=[], m_ee=0, m_load=0, m_total=0
    )
    monkeypatch.setattr("franka_twin.robot.FrankaClient", client)
    args = ["doctor", "--sim", "--host", "127.0.0.1"]
    assert cli.main(args) == 0
    output = capsys.readouterr().out
    assert "Robot snapshot" in output and "m_total" in output and "Idle" in output
    read.side_effect = OSError("offline")
    assert cli.main(args) == 1
    assert "connection failed" in capsys.readouterr().err
