"""CLI entry-point contract: version, scenario listing, and phase-gated commands."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from doflow import __version__
from doflow.cli import app

runner = CliRunner()


def test_version_flag_reports_brand_and_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "DoFlow" in result.stdout
    assert __version__ in result.stdout


def test_scenarios_command_lists_all_real_scenarios() -> None:
    result = runner.invoke(app, ["scenarios"])
    assert result.exit_code == 0
    for key in ("pricing", "marketing", "coupon", "retention", "policy"):
        assert key in result.stdout


@pytest.mark.parametrize(
    "argv",
    [
        ["serve"],
        ["analyze", "data.csv", "--treatment", "t", "--outcome", "y"],
        ["bench"],
    ],
)
def test_unimplemented_commands_exit_non_zero(argv: list[str]) -> None:
    result = runner.invoke(app, argv)
    assert result.exit_code == 2
    assert "Phase" in result.stdout
