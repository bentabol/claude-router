"""Tests for the regex-rule tier of the router (no network involved)."""

from __future__ import annotations

from claude_router.router import RouterDecision, classify_by_rules, route

CASES: list[tuple[str, str]] = [
    ("what did we decide about the caching layer?", "local"),
    ("where did we store the retry config?", "local"),
    ("list the tables in the reporting schema", "local"),
    ("show me the tasks that are pending", "local"),
    ("summarize the last three decisions in 3 sentences", "local"),
    ("translate this paragraph into French", "local"),
    ("what does my project roadmap say about Q3?", "local"),
    ("analyze the pros and cons of Postgres vs MySQL", "local"),
    ("plan the sprint for next week", "local"),
    ("refactor a function to support batching", "claude"),
    ("implement the calculate_total function", "claude"),
    ("fix the bug in the monthly cap calculation", "claude"),
    ("modify payments/charge.py to add idempotency keys", "claude"),
    ("add tests for the retry logic in worker.py", "claude"),
]


def test_rules_cover_expected_cases() -> None:
    failed = []
    for task, expected in CASES:
        result = classify_by_rules(task)
        if result is None:
            failed.append((task, expected, "no rule matched"))
            continue
        if result.decision != expected:
            failed.append((task, expected, result.decision))
    assert not failed, f"Rule mismatches: {failed}"


def test_classify_by_rules_returns_none_for_ambiguous_input() -> None:
    # Deliberately vague text that shouldn't match any regex rule.
    result = classify_by_rules("hmm interesting")
    assert result is None


def test_route_force_local() -> None:
    decision = route("anything at all", force="local")
    assert decision.decision == "local"
    assert decision.reason == "forced by caller"


def test_route_force_claude() -> None:
    decision = route("anything at all", force="claude")
    assert decision.decision == "claude"
    assert decision.complexity == 1.0


def test_route_force_invalid_raises() -> None:
    import pytest

    with pytest.raises(ValueError):
        route("anything", force="heavy")  # type: ignore[arg-type]


def test_route_uses_rules_before_llm(monkeypatch) -> None:
    # If a rule matches, classify_by_llm must never be called.
    called = {"count": 0}

    def _boom(*args, **kwargs):
        called["count"] += 1
        raise AssertionError("classify_by_llm should not be called when a rule matches")

    monkeypatch.setattr("claude_router.router.classify_by_llm", _boom)
    decision = route("refactor a function to add caching")
    assert decision.decision == "claude"
    assert called["count"] == 0


def test_router_decision_to_dict() -> None:
    d = RouterDecision(decision="local", reason="x", complexity=0.3)
    assert d.to_dict() == {"decision": "local", "reason": "x", "complexity": 0.3}
