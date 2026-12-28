"""Terminal output and package logging for command-line tools."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


def configure_logging(
    verbose: bool = False, *, log_file: Path | None = None, stderr_console: Console | None = None
) -> logging.Logger:
    """Replace only the package's CLI handlers, leaving application handlers alone."""
    logger = logging.getLogger("franka_twin")
    logger.propagate = False
    logger.setLevel(logging.DEBUG if verbose or log_file is not None else logging.WARNING)
    for handler in logger.handlers.copy():
        if handler.name in ("franka_twin.stderr", "franka_twin.file"):
            logger.removeHandler(handler)
            handler.close()

    terminal = RichHandler(
        console=stderr_console or Console(stderr=True), show_path=verbose, rich_tracebacks=False
    )
    terminal.name = "franka_twin.stderr"
    terminal.setLevel(logging.DEBUG if verbose else logging.WARNING)
    logger.addHandler(terminal)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file = logging.FileHandler(log_file, encoding="utf-8")
        file.name = "franka_twin.file"
        file.setLevel(logging.DEBUG if verbose else logging.INFO)
        file.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(file)
    return logger


def fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    if seconds < 60:
        return f"{seconds:g}s"
    minutes, remainder = divmod(round(seconds), 60)
    return f"{minutes}m{remainder:02d}s"


def print_kv_panel(
    title: str,
    rows: Sequence[tuple[str, str]],
    *,
    border_style: str = "cyan",
    console: Console | None = None,
) -> None:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column(overflow="fold")
    for key, value in rows:
        grid.add_row(Text(key), Text(value))
    (console or Console()).print(Panel(grid, title=Text(title), border_style=border_style))


def print_joint_table(
    rows: Sequence[tuple[str, Sequence[float] | np.ndarray, str]],
    *,
    title: str | None = None,
    console: Console | None = None,
) -> None:
    """Render each (label, joint values, format specifier) row."""
    formatted = []
    for label, values, spec in rows:
        if len(values) != 7:
            raise ValueError("Expected seven joint values")
        formatted.append([label, *(format(value, spec) for value in values)])
    print_status_table(
        title or "",
        ["", *(f"J{i}" for i in range(1, 8))],
        formatted,
        right_align=range(1, 8),
        console=console,
    )


def print_status_table(
    title: str,
    columns: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    right_align: Sequence[int] = (),
    console: Console | None = None,
) -> None:
    table = Table(title=Text(title) if title else None, header_style="bold cyan")
    for index, name in enumerate(columns):
        table.add_column(
            Text(name), overflow="fold", justify="right" if index in right_align else "left"
        )
    for row in rows:
        table.add_row(*(Text(value) for value in row))
    (console or Console()).print(table)


def print_next_steps(
    commands: Sequence[tuple[str, str]], *, console: Console | None = None
) -> None:
    if commands:
        print_kv_panel("Next steps", commands, border_style="green", console=console)
