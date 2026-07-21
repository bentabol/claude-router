"""Tests for executor.py -- both backends are mocked, no real Ollama server
and no real `claude` binary are required.
"""

from __future__ import annotations

import subprocess

import pytest

from claude_router.executor import ClaudeCliError, call_claude, call_ollama


class _FakeResponse:
    def __init__(self, payload: dict, status: int = 200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict:
        return self._payload


def test_call_ollama_returns_response_text(monkeypatch) -> None:
    captured = {}

    def fake_post(url, json, timeout):  # noqa: A002
        captured["url"] = url
        captured["json"] = json
        return _FakeResponse({"response": "hello from local model"})

    monkeypatch.setattr("claude_router.executor.requests.post", fake_post)
    result = call_ollama("say hi", model="tinyllama")
    assert result == "hello from local model"
    assert captured["json"]["model"] == "tinyllama"
    assert captured["json"]["prompt"] == "say hi"
    assert "/api/generate" in captured["url"]


def test_call_ollama_raises_on_http_error(monkeypatch) -> None:
    def fake_post(url, json, timeout):  # noqa: A002
        return _FakeResponse({}, status=500)

    monkeypatch.setattr("claude_router.executor.requests.post", fake_post)
    with pytest.raises(RuntimeError):
        call_ollama("say hi")


class _FakeCompletedProcess:
    def __init__(self, returncode: int, stdout: str = "", stderr: str = ""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_call_claude_returns_stdout_on_success(monkeypatch) -> None:
    captured = {}

    def fake_run(cmd, input, capture_output, text, encoding, timeout):  # noqa: A002
        captured["cmd"] = cmd
        captured["input"] = input
        return _FakeCompletedProcess(returncode=0, stdout="here is the diff", stderr="")

    monkeypatch.setattr("claude_router.executor.subprocess.run", fake_run)
    result = call_claude("refactor this function")
    assert result == "here is the diff"
    assert captured["cmd"][0] == "claude"
    assert "--print" in captured["cmd"]
    assert captured["input"] == "refactor this function"


def test_call_claude_raises_on_nonzero_exit(monkeypatch) -> None:
    def fake_run(cmd, input, capture_output, text, encoding, timeout):  # noqa: A002
        return _FakeCompletedProcess(returncode=1, stdout="", stderr="not authenticated")

    monkeypatch.setattr("claude_router.executor.subprocess.run", fake_run)
    with pytest.raises(ClaudeCliError, match="not authenticated"):
        call_claude("refactor this function")


def test_call_claude_uses_configured_command(monkeypatch) -> None:
    captured = {}

    def fake_run(cmd, input, capture_output, text, encoding, timeout):  # noqa: A002
        captured["cmd"] = cmd
        return _FakeCompletedProcess(returncode=0, stdout="ok")

    monkeypatch.setattr("claude_router.executor.subprocess.run", fake_run)
    call_claude("task", claude_cmd="claude-custom-wrapper")
    assert captured["cmd"][0] == "claude-custom-wrapper"


def test_call_claude_propagates_timeout(monkeypatch) -> None:
    def fake_run(cmd, input, capture_output, text, encoding, timeout):  # noqa: A002
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)

    monkeypatch.setattr("claude_router.executor.subprocess.run", fake_run)
    with pytest.raises(subprocess.TimeoutExpired):
        call_claude("task", timeout=1)
