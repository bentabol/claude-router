"""claude-router CLI: classify a task, and optionally run it end to end."""

from __future__ import annotations

import json
import os
import sys

import click

from .executor import ClaudeCliError, call_claude, call_ollama
from .router import route


@click.group()
@click.version_option(package_name="claude-router", prog_name="claude-router")
def main() -> None:
    """claude-router -- route tasks between a local model and the Claude Code CLI."""


@main.command()
@click.argument("task")
@click.option(
    "--force",
    type=click.Choice(["local", "claude"]),
    default=None,
    help="Force a decision, bypassing rules and the local-model classifier.",
)
def classify(task: str, force: str | None) -> None:
    """Classify TASK and print the router's decision as JSON. Does not run anything."""
    decision = route(task, force=force)
    click.echo(json.dumps(decision.to_dict(), indent=2, ensure_ascii=False))


@main.command()
@click.argument("task")
@click.option(
    "--force",
    type=click.Choice(["local", "claude"]),
    default=None,
    help="Force a decision, bypassing rules and the local-model classifier.",
)
@click.option("--system", default=None, help="Optional system prompt / context to prepend.")
@click.option("--dry-run", is_flag=True, default=False, help="Only show the decision and prompt; run nothing.")
@click.option(
    "--yes", "skip_confirm", is_flag=True, default=False,
    help="Skip the confirmation prompt before escalating to Claude.",
)
def ask(task: str, force: str | None, system: str | None, dry_run: bool, skip_confirm: bool) -> None:
    """Route TASK, then actually execute it (local model or Claude Code CLI)."""
    decision = route(task, force=force)
    click.echo(f"decision: {json.dumps(decision.to_dict(), ensure_ascii=False)}")

    prompt = f"{system}\n\n{task}" if system else task

    if dry_run:
        click.echo("\n--- DRY RUN: prompt that would be sent ---")
        click.echo(prompt)
        return

    if decision.decision == "claude":
        confirm_needed = os.getenv("ROUTER_CONFIRM_CLAUDE", "true").lower() == "true"
        if confirm_needed and not skip_confirm:
            click.echo("\nThis task will be escalated to the Claude Code CLI (uses your Claude usage/tokens).")
            if not click.confirm("Continue?", default=False):
                click.echo("Cancelled.")
                return
        click.echo("-> delegating to Claude Code CLI...")
        try:
            response = call_claude(prompt)
        except ClaudeCliError as e:
            click.echo(f"error: {e}", err=True)
            sys.exit(1)
    else:
        click.echo("-> answering with local model...")
        try:
            response = call_ollama(prompt)
        except Exception as e:  # noqa: BLE001
            click.echo(f"error calling local model: {type(e).__name__}: {e}", err=True)
            sys.exit(1)

    click.echo("\n" + response)


if __name__ == "__main__":
    main()
