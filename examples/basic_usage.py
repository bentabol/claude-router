"""
basic_usage.py -- minimal end-to-end example of the router as a library.

This is entirely synthetic: no real vault, project, or client data is
involved. Run it with:

    python examples/basic_usage.py

It requires neither Ollama nor the `claude` CLI to demonstrate the
*decision* step (the classify_by_rules path is pure regex); actually
executing the "local" or "claude" branch does need the corresponding
backend available.
"""

from __future__ import annotations

from claude_router import route

SAMPLE_TASKS = [
    "what did we decide about retry backoff last week?",
    "summarize the last three release notes",
    "analyze the pros and cons of using SQLite vs Postgres here",
    "refactor a function to add retry-with-backoff",
    "fix the bug causing duplicate charges in checkout.py",
]


def main() -> None:
    for task in SAMPLE_TASKS:
        decision = route(task)
        print(f"[{decision.decision:6s}] complexity={decision.complexity:.2f}  {task}")
        print(f"           reason: {decision.reason}")


if __name__ == "__main__":
    main()
