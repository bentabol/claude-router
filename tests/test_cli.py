"""Tests for the CLI entry points. Fully offline: local-model and Claude CLI
calls are monkeypatched, no network access or real `claude` binary needed.
"""

from __future__ import annotations

from click.testing import CliRunner

from claude_router.cli import main


def _invoke(*args: str, input: str | None = None):
    runner = CliRunner()
    return runner.invoke(main, list(args), input=input, catch_exceptions=False)


def test_help_no_crash() -> None:
    result = _invoke("--help")
    assert result.exit_code == 0
    assert "classify" in result.output
    assert "ask" in result.output


def test_version() -> None:
    result = _invoke("--version")
    assert result.exit_code == 0


def test_classify_local_decision() -> None:
    result = _invoke("classify", "what did we decide about retries?")
    assert result.exit_code == 0
    assert '"local"' in result.output


def test_classify_claude_decision() -> None:
    result = _invoke("classify", "refactor payments/charge.py to add idempotency")
    assert result.exit_code == 0
    assert '"claude"' in result.output


def test_classify_force_overrides_rules() -> None:
    result = _invoke("classify", "anything at all", "--force", "claude")
    assert result.exit_code == 0
    assert '"claude"' in result.output


def test_ask_dry_run_does_not_call_backends(monkeypatch) -> None:
    def _boom_ollama(*a, **k):
        raise AssertionError("call_ollama must not run during --dry-run")

    def _boom_claude(*a, **k):
        raise AssertionError("call_claude must not run during --dry-run")

    monkeypatch.setattr("claude_router.cli.call_ollama", _boom_ollama)
    monkeypatch.setattr("claude_router.cli.call_claude", _boom_claude)

    result = _invoke("ask", "summarize the last release notes", "--dry-run")
    assert result.exit_code == 0
    assert "DRY RUN" in result.output


def test_ask_routes_to_local_and_calls_ollama(monkeypatch) -> None:
    monkeypatch.setattr("claude_router.cli.call_ollama", lambda prompt: "local model answer")

    result = _invoke("ask", "what did we decide about retries?")
    assert result.exit_code == 0
    assert "local model answer" in result.output


def test_ask_routes_to_claude_with_confirmation(monkeypatch) -> None:
    monkeypatch.setattr("claude_router.cli.call_claude", lambda prompt: "claude cli output")

    result = _invoke(
        "ask", "refactor payments/charge.py to add idempotency", input="y\n"
    )
    assert result.exit_code == 0
    assert "claude cli output" in result.output


def test_ask_claude_cancelled_without_confirmation(monkeypatch) -> None:
    def _boom(*a, **k):
        raise AssertionError("call_claude must not run if the user declines")

    monkeypatch.setattr("claude_router.cli.call_claude", _boom)

    result = _invoke(
        "ask", "refactor payments/charge.py to add idempotency", input="n\n"
    )
    assert result.exit_code == 0
    assert "Cancelled" in result.output


def test_ask_skips_confirmation_with_yes_flag(monkeypatch) -> None:
    monkeypatch.setattr("claude_router.cli.call_claude", lambda prompt: "claude cli output")

    result = _invoke(
        "ask", "refactor payments/charge.py to add idempotency", "--yes"
    )
    assert result.exit_code == 0
    assert "claude cli output" in result.output
