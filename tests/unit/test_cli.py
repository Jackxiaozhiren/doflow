"""CLI entry-point contract: version, scenarios, serve/analyze/bench commands."""

from __future__ import annotations

import re

from typer.testing import CliRunner

from doflow import __version__
from doflow.cli import app

runner = CliRunner()
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text: str) -> str:
    """Strip ANSI styling so substring assertions work in coloured CI too."""
    return ANSI_ESCAPE.sub("", text)


def test_version_flag_reports_brand_and_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "DoFlow" in _plain(result.stdout)
    assert __version__ in _plain(result.stdout)


def test_scenarios_command_lists_all_real_scenarios() -> None:
    result = runner.invoke(app, ["scenarios"])
    assert result.exit_code == 0
    for key in ("pricing", "marketing", "coupon", "retention", "policy"):
        assert key in _plain(result.stdout)


def test_serve_help_exposes_doflow_port_default() -> None:
    result = runner.invoke(app, ["serve", "--help"])
    assert result.exit_code == 0
    assert "8001" in _plain(result.stdout)


def test_analyze_rejects_missing_csv_without_starting_server() -> None:
    result = runner.invoke(app, ["analyze", "missing.csv", "--treatment", "t", "--outcome", "y"])
    assert result.exit_code == 2
    assert "文件不存在" in _plain(result.output)


def test_bench_exposes_offline_and_llm_modes() -> None:
    result = runner.invoke(
        app,
        ["bench", "--help"],
        env={"NO_COLOR": "1", "TERM": "dumb"},
    )
    plain = _plain(result.output)
    assert result.exit_code == 0
    for option in ("--mode", "offline", "llm", "--resume"):
        assert option in plain
