# claude-router

A small task router that keeps cheap requests on a local Ollama model and
escalates the rest — specifically — to the **Claude Code CLI**, not to a
hosted API.

```bash
claude-router classify "refactor payments/charge.py to add idempotency keys"
# {"decision": "claude", "reason": "rule: explicit edit of a named source file", "complexity": 0.85}

claude-router classify "what did we decide about retry backoff?"
# {"decision": "local", "reason": "rule: simple factual lookup", "complexity": 0.2}

claude-router ask "refactor payments/charge.py to add idempotency keys"
# decision: {...}
# This task will be escalated to the Claude Code CLI (uses your Claude usage/tokens).
# Continue? [y/N]:
```

## Why

There is no shortage of LLM routers. [LiteLLM](https://github.com/BerriAI/litellm)
and the [vLLM semantic router](https://github.com/vllm-project/semantic-router)
already do cheap-model-first / escalate-on-complexity routing across hosted
and self-hosted model APIs, and do it well. A generic clone of that isn't
worth publishing — it's a solved problem with mature tools.

What none of them do is treat **the Claude Code CLI itself** as the
escalation target. Every router in that space escalates from one *model
endpoint* to another *model endpoint* — a bigger model, a pricier API. This
router escalates from a model endpoint to an *agent*: it shells out to the
`claude` binary you already have installed and authenticated, and hands it
the whole task with real file and tool access, rather than a bare chat
completion.

That distinction matters for two reasons:

- **The escalation tier isn't "a smarter model," it's "a coding agent."**
  Tasks like "refactor this file" or "fix this failing test" need to read
  files, run commands, and iterate — a raw completion from a bigger model
  can't do that. Claude Code can, because it's already the agent, not just
  the model behind one.
- **No second API key, no separate billing integration.** The escalation
  tier reuses whatever `claude` is already authenticated as on the machine
  (subscription or API key, however you set it up) — the router itself never
  touches Claude credentials directly, it just runs a subprocess.

The trade-off: this only works where `claude` is installed and interactively
authenticated. It is not a hosted-router replacement, and it doesn't try to
be — it's the missing "route into Claude Code" adapter for that other
ecosystem of tools.

## How it decides

Three tiers, cheapest first:

1. **Regex rules** (`claude_router/router.py::RULES`) — zero cost, zero
   network. Patterns like "refactor/implement/write a function|class|module",
   "fix/debug a bug|error", or "modify `some/file.py`" score as `claude`;
   patterns like "what is...", "summarize", "translate", "list the..." score
   as `local`. See the file for the full, readable list — it's about 15
   rules, not a black box.
2. **Local-model fallback classifier** — only reached if no rule matches.
   A one-shot JSON-classification prompt is sent to a small local model
   (`ROUTER_CLASSIFIER_MODEL`, default `phi3:mini`) via Ollama. On any error
   (Ollama unreachable, bad JSON, unknown field) it falls back to `local` —
   the router never silently escalates to Claude on failure.
3. **Explicit override** — `--force local` / `--force claude` bypasses both
   of the above entirely.

Every decision returns a `complexity` score (0.0-1.0) alongside the binary
`local`/`claude` call, so a caller can use it to pick *which* local model to
run (a small model for `complexity < 0.3`, a bigger local model above that)
without the router itself needing to know your model names.

## Install

```bash
pip install -e .
# or, for running the test suite too:
pip install -e ".[dev]"
```

Requires `claude` (Claude Code CLI) on `PATH` and logged in, for the
escalation tier; and an [Ollama](https://ollama.com) server for the local
tier. Neither is required just to run `claude-router classify` — the regex
rules alone need no external service, and are the path taken for anything
unambiguous.

## Usage

```bash
cp .env.example .env   # optional — every setting has a default

# See the decision only, run nothing:
claude-router classify "summarize the last three release notes"

# Route AND execute:
claude-router ask "summarize the last three release notes"

# Force a tier, skip the router entirely:
claude-router ask "explain this error" --force local

# Skip the interactive confirmation before spending Claude usage
# (e.g. in a script or CI):
claude-router ask "fix the failing test in worker.py" --yes

# See what would run without actually running it:
claude-router ask "refactor auth.py" --dry-run
```

As a library:

```python
from claude_router import route, call_ollama, call_claude

decision = route("refactor payments/charge.py to add idempotency keys")
if decision.decision == "claude":
    result = call_claude(f"Task: {task}\nContext: ...")
else:
    result = call_ollama(f"Task: {task}\nContext: ...")
```

### Configuration

All configuration is environment variables (see `.env.example`):

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server |
| `ROUTER_LOCAL_MODEL` | `llama3.1:8b` | Model used to actually answer `local`-tier tasks |
| `ROUTER_CLASSIFIER_MODEL` | `phi3:mini` | Small model used only for the tier-2 fallback classifier |
| `CLAUDE_CMD` | `claude` | Command to invoke for the escalation tier |
| `CLAUDE_TIMEOUT` | `180` | Seconds before the Claude CLI subprocess is killed |
| `ROUTER_CONFIRM_CLAUDE` | `true` | Ask for confirmation before escalating (it costs Claude usage) |

## Limitations

- The regex rules are tuned for English task phrasing and a handful of
  common intents (code edits, lookups, summaries, analysis, planning). They
  are a starting point, not a universally correct classifier — read
  `RULES` in `claude_router/router.py` and adjust them for your own task
  patterns.
- The tier-2 fallback classifier is only as good as whatever small local
  model you point it at; it exists to handle the long tail the regex rules
  miss, not to be the primary decision path.
- This is a routing/escalation layer, not a full agent framework. It
  doesn't manage conversation state, retrieval, or multi-step planning —
  bring your own context and prompt construction; the router only answers
  "local or Claude?" and then runs whichever one you asked for.

## Development

```bash
pip install -e ".[dev]"
pytest -v
```

All tests are offline: local-model calls and the `claude` CLI subprocess are
both mocked (`unittest.mock` / `monkeypatch`), so the suite needs neither a
running Ollama server nor an installed `claude` binary.

## License

MIT — see [LICENSE](LICENSE).
