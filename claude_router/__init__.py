"""claude-router: a heuristic task router that escalates to the Claude Code CLI.

Public API:
    route(task, force=None) -> RouterDecision
    call_ollama(model, prompt) -> str
    call_claude(prompt) -> str
"""

from .router import RouterDecision, route, classify_by_rules, classify_by_llm
from .executor import call_ollama, call_claude

__version__ = "0.1.0"

__all__ = [
    "RouterDecision",
    "route",
    "classify_by_rules",
    "classify_by_llm",
    "call_ollama",
    "call_claude",
    "__version__",
]
