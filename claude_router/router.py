"""
router.py -- classifies a natural-language task and decides where it should run.

Strategy (hybrid, cheapest-first):
  1. Fast regex rules (zero cost, zero network).
  2. If no rule matches, ask a small local model (via Ollama) to classify the
     task with a 1-shot JSON prompt.
  3. An explicit `force` argument always short-circuits both of the above.

The output is a `RouterDecision`:
  - decision:   "local"  -> answer with a local model (cheap, fast, private)
                "claude" -> escalate to the Claude Code CLI (real code work)
  - complexity: 0.0-1.0, a rough difficulty score. Callers can use this to pick
                *which* local model to use (e.g. a small vs. a larger local
                model) without the router needing to know your model names.
  - reason:     short human-readable justification, useful for logs/debugging.

This module intentionally has no concept of "profiles", vaults, RAG, or
per-client configuration -- it only answers one question: cheap local model,
or Claude Code CLI?
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from typing import Optional

import requests

Decision = str  # "local" | "claude"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
CLASSIFIER_MODEL = os.getenv("ROUTER_CLASSIFIER_MODEL", "phi3:mini")


@dataclass
class RouterDecision:
    decision: Decision       # "local" | "claude"
    reason: str
    complexity: float        # 0.0 - 1.0

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Tier 1: regex rules. Cheapest possible signal -- no network call at all.
# Each entry: (pattern, decision, complexity, reason)
# ---------------------------------------------------------------------------

RULES: list[tuple[re.Pattern, Decision, float, str]] = [
    # --- Escalate to Claude Code: real code generation / editing --------------
    (re.compile(
        r"\b(refactor|implement|write|create|build)\s+(a|an|the)\s+"
        r"(\w+\s+){0,4}(function|class|module|test|script|endpoint|component|api)\b",
        re.IGNORECASE),
     "claude", 0.9, "explicit request to generate code"),

    (re.compile(
        r"\b(fix|debug|resolve|patch)\s+(the\s+)?(bug|error|exception|failing test|crash)\b",
        re.IGNORECASE),
     "claude", 0.85, "debugging request against real code"),

    (re.compile(
        r"\b(modify|refactor|edit|update|change)\s+.*\.(py|ts|js|tsx|jsx|sh|sql|yaml|yml|java|go|rs|rb|c|cpp|cs)\b",
        re.IGNORECASE),
     "claude", 0.85, "explicit edit of a named source file"),

    (re.compile(
        r"\b(add|write)\s+(unit\s+)?tests?\s+for\b",
        re.IGNORECASE),
     "claude", 0.75, "test authoring against real code"),

    # --- Stay local: cheap factual lookups -------------------------------------
    (re.compile(
        r"^(what|which|when|where|who)\s+(is|are|was|were|did)\b",
        re.IGNORECASE),
     "local", 0.2, "simple factual lookup"),

    (re.compile(
        r"^(list|show|give me)\b.*\b(table|format|status|done|blocked|pending|in progress)\b",
        re.IGNORECASE),
     "local", 0.5, "structured listing request"),

    (re.compile(r"^(list|show|give me|enumerate)\b", re.IGNORECASE),
     "local", 0.25, "simple listing request"),

    (re.compile(r"\b(summarize|summarise|tl;?dr)\b", re.IGNORECASE),
     "local", 0.3, "summarization"),

    (re.compile(r"\b(translate|translation)\b", re.IGNORECASE),
     "local", 0.15, "translation"),

    (re.compile(
        r"\b(my|our)\s+(notes|tasks|project|projects|calendar|files)\b",
        re.IGNORECASE),
     "local", 0.25, "personal/contextual lookup"),

    # --- Stay local, but heavier reasoning tier ---------------------------------
    (re.compile(
        r"\b(analyze|analyse|compare|evaluate|pros and cons|trade-?offs?|alternatives)\b",
        re.IGNORECASE),
     "local", 0.55, "analysis or comparison"),

    (re.compile(
        r"\b(plan|strategy|proposal|design|draft)\b",
        re.IGNORECASE),
     "local", 0.6, "planning or design writeup"),

    (re.compile(
        r"\b(loop|iterate|repeat until)\b.*\b(test|deploy|fix|optimi[sz]e|review|watch)\b",
        re.IGNORECASE),
     "local", 0.6, "iterative workflow design"),
]


def classify_by_rules(task: str) -> Optional[RouterDecision]:
    """Try every regex rule in order; return the first match, or None."""
    for pattern, decision, complexity, reason in RULES:
        if pattern.search(task):
            return RouterDecision(decision=decision, reason=f"rule: {reason}", complexity=complexity)
    return None


# ---------------------------------------------------------------------------
# Tier 2: fallback classifier via a small local model (only reached if no
# regex rule matched). One-shot JSON classification, temperature 0.
# ---------------------------------------------------------------------------

CLASSIFIER_PROMPT = """You are a task router. Given a user request, decide:

1. "decision": one of [local, claude]
   - "local": lookup, summary, translation, classification, small/trivial task,
     analysis or planning that doesn't require touching real code.
   - "claude": GENERATING or EDITING real code (Python, JS, SQL, shell, etc.),
     or any task that needs an actual coding agent with file/tool access.

2. "complexity": a number 0.0-1.0 (how hard the task is).
3. "reason": one short sentence justifying the decision.

Reply with ONLY valid JSON, no markdown, no extra commentary.

Example:
User: "what did we decide about the caching layer?"
Reply: {"decision":"local","complexity":0.2,"reason":"factual lookup"}

Example:
User: "refactor payments/charge.py to add idempotency keys"
Reply: {"decision":"claude","complexity":0.85,"reason":"real code edit"}

Now classify this:
User: "{task}"
Reply:"""


def classify_by_llm(
    task: str,
    *,
    ollama_url: str | None = None,
    model: str | None = None,
    timeout: int = 30,
) -> RouterDecision:
    """Ask a small local model to classify the task. Falls back to a
    conservative "local" decision if Ollama is unreachable or returns
    something unparseable -- we never silently escalate to Claude on error.
    """
    url = ollama_url or OLLAMA_URL
    model_name = model or CLASSIFIER_MODEL
    prompt = CLASSIFIER_PROMPT.replace("{task}", task)
    try:
        resp = requests.post(
            f"{url}/api/generate",
            json={
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 200},
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        raw = resp.json()["response"].strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
        data = json.loads(raw)
        decision = data.get("decision", "local")
        if decision not in ("local", "claude"):
            decision = "local"
        return RouterDecision(
            decision=decision,
            reason=f"classifier: {data.get('reason', 'no justification given')}",
            complexity=float(data.get("complexity", 0.5)),
        )
    except Exception as e:  # noqa: BLE001 -- deliberately broad: never crash the router
        return RouterDecision(
            decision="local",
            reason=f"classifier_fallback (error: {type(e).__name__})",
            complexity=0.5,
        )


def route(
    task: str,
    force: Decision | None = None,
    *,
    ollama_url: str | None = None,
    classifier_model: str | None = None,
) -> RouterDecision:
    """Classify `task` and decide "local" vs "claude".

    `force` bypasses both the rules and the LLM fallback -- useful for
    testing, or when the caller (a human, or an upstream tool) already knows
    where the task should go.
    """
    if force is not None:
        if force not in ("local", "claude"):
            raise ValueError(f"force must be 'local' or 'claude', got {force!r}")
        return RouterDecision(
            decision=force,
            reason="forced by caller",
            complexity=1.0 if force == "claude" else 0.5,
        )

    by_rules = classify_by_rules(task)
    if by_rules:
        return by_rules

    return classify_by_llm(task, ollama_url=ollama_url, model=classifier_model)
