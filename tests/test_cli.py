"""Tests for the `cli` module."""

from click.testing import CliRunner

from scml_vis import cli


def test_show_help():
    """The help lists all commands."""
    result = CliRunner().invoke(cli.main, ["--help"])
    assert result.exit_code == 0
    for command in ("show", "compile", "explore"):
        assert command in result.output


def test_unknown_command_fails():
    """An unknown command is an error."""
    assert CliRunner().invoke(cli.main, ["nothing"]).exit_code != 0
