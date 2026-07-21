"""Tests for the tier-2 fallback classifier (mocked Ollama HTTP calls).

No real Ollama server or network access is used -- `requests.post` is
monkeypatched with a fake response object.
"""

from __future__ import annotations

import json as json_module

from claude_router.router import classify_by_llm


class _FakeResponse:
    def __init__(self, payload: dict, status: int = 200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict:
        return self._payload


def test_classify_by_llm_parses_valid_json(monkeypatch) -> None:
    fake_body = {"decision": "claude", "complexity": 0.8, "reason": "real code edit"}

    def fake_post(url, json, timeout):  # noqa: A002 - matches requests.post's kwarg name
        return _FakeResponse({"response": json_module.dumps(fake_body)})

    monkeypatch.setattr("claude_router.router.requests.post", fake_post)
    decision = classify_by_llm("do something ambiguous")
    assert decision.decision == "claude"
    assert decision.complexity == 0.8
    assert "real code edit" in decision.reason


def test_classify_by_llm_strips_markdown_fences(monkeypatch) -> None:
    fake_body = {"decision": "local", "complexity": 0.3, "reason": "lookup"}
    fenced = "```json\n" + json_module.dumps(fake_body) + "\n```"

    def fake_post(url, json, timeout):  # noqa: A002
        return _FakeResponse({"response": fenced})

    monkeypatch.setattr("claude_router.router.requests.post", fake_post)
    decision = classify_by_llm("what is the plan")
    assert decision.decision == "local"


def test_classify_by_llm_falls_back_to_local_on_network_error(monkeypatch) -> None:
    def fake_post(url, json, timeout):  # noqa: A002
        raise ConnectionError("no route to host")

    monkeypatch.setattr("claude_router.router.requests.post", fake_post)
    decision = classify_by_llm("ambiguous task")
    assert decision.decision == "local"
    assert "classifier_fallback" in decision.reason


def test_classify_by_llm_falls_back_on_bad_json(monkeypatch) -> None:
    def fake_post(url, json, timeout):  # noqa: A002
        return _FakeResponse({"response": "not json at all"})

    monkeypatch.setattr("claude_router.router.requests.post", fake_post)
    decision = classify_by_llm("ambiguous task")
    assert decision.decision == "local"


def test_classify_by_llm_rejects_unknown_decision_value(monkeypatch) -> None:
    fake_body = {"decision": "heavy", "complexity": 0.5, "reason": "??"}

    def fake_post(url, json, timeout):  # noqa: A002
        return _FakeResponse({"response": json_module.dumps(fake_body)})

    monkeypatch.setattr("claude_router.router.requests.post", fake_post)
    decision = classify_by_llm("ambiguous task")
    # Anything other than "local"/"claude" must be coerced to "local".
    assert decision.decision == "local"
