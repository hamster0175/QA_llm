"""CLI tests for QA-LLMScan."""

from __future__ import annotations

from qallmscan.cli import main


def test_cli_help_like_invocation_returns_zero() -> None:
    """Running the CLI without subcommands should succeed."""
    assert main([]) == 0


def test_cli_spec_command_returns_zero() -> None:
    """The spec subcommand should succeed."""
    assert main(["spec"]) == 0
