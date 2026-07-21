"""
executor.py -- actually runs a task once the router has made a decision.

Two backends:
  - call_ollama(...): HTTP call to a local Ollama server (cheap tier).
  - call_claude(...): spawns the real `claude` (Claude Code CLI) binary as a
    subprocess, feeds it the prompt on stdin, and captures stdout. This is the
    escalation tier -- it is what makes this router different from a generic
    "route between two model APIs" tool: the heavy tier is not another LLM
    endpoint, it's an actual coding agent with file and tool access already
    installed on the machine.
"""

from __future__ import annotations

import os
import subprocess

import requests

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LOCAL_MODEL = os.getenv("ROUTER_LOCAL_MODEL", "llama3.1:8b")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "600"))

CLAUDE_CMD = os.getenv("CLAUDE_CMD", "claude")
CLAUDE_TIMEOUT = int(os.getenv("CLAUDE_TIMEOUT", "180"))


def call_ollama(
    prompt: str,
    *,
    model: str | None = None,
    ollama_url: str | None = None,
    extra_options: dict | None = None,
    timeout: int | None = None,
) -> str:
    """Send `prompt` to a local Ollama model and return the text response.

    Raises `requests.HTTPError` on a non-2xx response, and any
    `requests.RequestException` if Ollama is unreachable.
    """
    url = ollama_url or OLLAMA_URL
    payload: dict = {
        "model": model or LOCAL_MODEL,
        "prompt": prompt,
        "stream": False,
    }
    if extra_options:
        payload["options"] = extra_options

    resp = requests.post(
        f"{url}/api/generate",
        json=payload,
        timeout=timeout or OLLAMA_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()["response"]


class ClaudeCliError(RuntimeError):
    """Raised when the `claude` CLI subprocess exits non-zero."""


def call_claude(
    prompt: str,
    *,
    claude_cmd: str | None = None,
    timeout: int | None = None,
    extra_args: list[str] | None = None,
) -> str:
    """Escalate `prompt` to the Claude Code CLI as a subprocess.

    Runs `claude --print` (headless mode: read stdin, print the final answer,
    exit), piping `prompt` in on stdin. This assumes the `claude` binary is
    already installed and authenticated on the machine -- no API key is
    needed here, which is the whole point: the local user's existing Claude
    Code session/subscription becomes the escalation backend.
    """
    cmd = [claude_cmd or CLAUDE_CMD, "--print", *(extra_args or [])]
    proc = subprocess.run(
        cmd,
        input=prompt,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout or CLAUDE_TIMEOUT,
    )
    if proc.returncode != 0:
        raise ClaudeCliError(
            f"`{' '.join(cmd)}` exited with code {proc.returncode}: {proc.stderr[:500]}"
        )
    return proc.stdout
