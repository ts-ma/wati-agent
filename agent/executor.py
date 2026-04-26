"""
Executor — runs an ExecutionPlan against a WatiClient.

Responsibilities (directly from §2C and §2D of the assignment):
- Print an "explain plan" table before doing anything (Product Sense)
- --dry-run mode: show the plan and stop, no API calls made
- Gate HIGH-risk steps with a user confirmation prompt (§2C: "confirming destructive actions")
- Run steps sequentially; on failure record the error and skip remaining steps
- Return a full ExecutionResult with per-step outcomes and a summary

Architecture note:
  The executor knows nothing about the LLM. It only receives an ExecutionPlan
  (produced by the planner) and a WatiClient (real or mock). The separation
  is explicit and testable.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import httpx
from rich.console import Console
from rich.table import Table
from rich import box
from rich.panel import Panel
from rich.text import Text

from agent.models import (
    ExecutionPlan,
    ExecutionResult,
    PlanStep,
    RiskLevel,
    StepResult,
    StepStatus,
)
from agent.tools import get_required_params
from wati.client import WatiClient

console = Console()
logger = logging.getLogger(__name__)
RATE_LIMIT_RETRIES = 3


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def _print_explain_plan(plan: ExecutionPlan, dry_run: bool = False) -> None:
    """Print the plan table the user sees before execution (or in dry-run)."""
    title = f"[bold]Execution plan[/bold] — {plan.summary}"
    if dry_run:
        title += "  [yellow](dry-run — no API calls will be made)[/yellow]"

    table = Table(
        box=box.ROUNDED,
        show_header=True,
        header_style="bold cyan",
        title=title,
        title_justify="left",
        expand=True,
    )
    table.add_column("#", style="dim", width=3, justify="right")
    table.add_column("Tool", style="bold white", min_width=28)
    table.add_column("Description")
    table.add_column("Risk", justify="center", width=8)

    for i, step in enumerate(plan.steps, start=1):
        risk_label = (
            "[red]HIGH[/red]" if step.risk == RiskLevel.HIGH else "[green]low[/green]"
        )
        table.add_row(str(i), step.tool, step.description, risk_label)

    console.print()
    console.print(table)
    console.print()


def _print_step_running(i: int, step: PlanStep) -> None:
    console.print(f"  [cyan]▶[/cyan] Step {i}: [bold]{step.tool}[/bold] — {step.description}")


def _print_step_result(result: StepResult) -> None:
    if result.status == StepStatus.SUCCESS:
        console.print(f"    [green]✓[/green] Done")
    elif result.status == StepStatus.FAILED:
        console.print(f"    [red]✗[/red] Failed: {result.error}")
    else:
        console.print(f"    [yellow]–[/yellow] Skipped")


def _print_summary(result: ExecutionResult) -> None:
    if result.all_ok:
        console.print(Panel(
            f"[green bold]All {result.succeeded} step(s) completed successfully.[/green bold]",
            title="Done",
            border_style="green",
        ))
    else:
        msg = Text()
        msg.append(f"✓ {result.succeeded} succeeded", style="green")
        msg.append("   ")
        msg.append(f"✗ {result.failed} failed", style="red")
        if result.skipped:
            msg.append("   ")
            msg.append(f"– {result.skipped} skipped", style="yellow")
        console.print(Panel(msg, title="Result", border_style="red"))


def _is_missing(value: Any) -> bool:
    return value is None or value == ""


def _missing_params(step: PlanStep) -> list[str]:
    try:
        required_params = get_required_params(step.tool)
    except KeyError:
        return []
    return [name for name in required_params if _is_missing(step.params.get(name))]


def _parse_prompt_value(raw: str) -> Any:
    stripped = raw.strip()
    if not stripped:
        return stripped
    if stripped[0] in "[{":
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return stripped
    return stripped


def _collect_missing_params(step: PlanStep) -> list[str]:
    missing = _missing_params(step)
    for name in missing:
        console.print(
            f"  [yellow]?[/yellow] Missing required parameter for [bold]{step.tool}[/bold]: {name}"
        )
        try:
            answer = input(f"  Enter value for {name}: ")
        except (EOFError, KeyboardInterrupt, OSError):
            return _missing_params(step)
        step.params[name] = _parse_prompt_value(answer)
    return _missing_params(step)


# ---------------------------------------------------------------------------
# Confirmation prompt (for HIGH-risk steps)
# ---------------------------------------------------------------------------

def _confirm(step: PlanStep) -> bool:
    """
    Ask the user to confirm a HIGH-risk step before executing it.
    Returns True if confirmed, False if rejected.
    """
    console.print(
        f"\n  [bold red]⚠  High-risk action:[/bold red] [bold]{step.tool}[/bold]\n"
        f"  {step.description}\n"
        f"  Params: {step.params}\n"
    )
    try:
        answer = input("  Proceed? (y/n): ").strip().lower()
    except (EOFError, KeyboardInterrupt, OSError):
        # Non-interactive environment (e.g. tests) — default to reject
        console.print("  [yellow]Non-interactive mode — skipping high-risk step.[/yellow]")
        return False
    return answer == "y"


# ---------------------------------------------------------------------------
# Core executor
# ---------------------------------------------------------------------------

async def _run_step(client: WatiClient, step: PlanStep) -> Any:
    """
    Dispatch a single plan step to the WatiClient.
    Calls client.<tool_name>(**params) dynamically.
    """
    method = getattr(client, step.tool, None)
    if method is None:
        raise AttributeError(f"WatiClient has no method '{step.tool}'")
    return await method(**step.params)


def _is_rate_limit_error(exc: Exception) -> bool:
    if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
        return exc.response.status_code == 429
    status_code = getattr(exc, "status_code", None)
    return status_code == 429 or "429" in str(exc)


async def _run_step_with_retry(client: WatiClient, step: PlanStep) -> Any:
    for attempt in range(RATE_LIMIT_RETRIES):
        try:
            return await _run_step(client, step)
        except Exception as exc:
            if not _is_rate_limit_error(exc) or attempt == RATE_LIMIT_RETRIES - 1:
                raise
            wait_seconds = 2 ** attempt
            logger.warning(
                "Step '%s' hit rate limit on attempt %s/%s. Retrying in %ss.",
                step.tool,
                attempt + 1,
                RATE_LIMIT_RETRIES,
                wait_seconds,
            )
            await asyncio.sleep(wait_seconds)


async def execute(
    plan: ExecutionPlan,
    client: WatiClient,
    *,
    dry_run: bool = False,
    auto_confirm: bool = False,
    prompt_for_missing: bool = True,
) -> ExecutionResult:
    """
    Run an ExecutionPlan against a WatiClient.

    Args:
        plan:         The plan produced by the planner.
        client:       A WatiClient instance (real or mock).
        dry_run:      If True, print the plan and return without making any API calls.
        auto_confirm: If True, skip confirmation prompts (used in tests).

    Returns:
        ExecutionResult with per-step outcomes.
    """
    _print_explain_plan(plan, dry_run=dry_run)

    result = ExecutionResult(plan=plan)

    if dry_run:
        # In dry-run we populate results as SKIPPED so callers can inspect the plan
        for step in plan.steps:
            result.results.append(StepResult(step=step, status=StepStatus.SKIPPED))
        return result

    failed = False
    for i, step in enumerate(plan.steps, start=1):
        if failed:
            result.results.append(StepResult(step=step, status=StepStatus.SKIPPED))
            continue

        # Gate high-risk steps unless auto_confirm is set (e.g. in tests)
        missing = _missing_params(step)
        if missing:
            if prompt_for_missing:
                missing = _collect_missing_params(step)
            if missing:
                failed = True
                step_result = StepResult(
                    step=step,
                    status=StepStatus.FAILED,
                    error=f"Missing required parameters: {', '.join(missing)}",
                )
                result.results.append(step_result)
                logger.error(
                    "Step %s (%s) failed before execution because parameters were missing: %s",
                    i,
                    step.tool,
                    ", ".join(missing),
                )
                _print_step_result(step_result)
                continue

        if step.risk == RiskLevel.HIGH and not auto_confirm:
            confirmed = _confirm(step)
            if not confirmed:
                console.print(f"  [yellow]—[/yellow] Step {i} cancelled by user.")
                result.results.append(
                    StepResult(step=step, status=StepStatus.SKIPPED)
                )
                # Don't fail the whole plan — just skip this step
                continue

        _print_step_running(i, step)

        try:
            data = await _run_step_with_retry(client, step)
            step_result = StepResult(step=step, status=StepStatus.SUCCESS, data=data)
        except Exception as exc:
            step_result = StepResult(
                step=step,
                status=StepStatus.FAILED,
                error=str(exc),
            )
            failed = True
            logger.exception("Step %s (%s) failed.", i, step.tool)

        result.results.append(step_result)
        _print_step_result(step_result)

    console.print()
    _print_summary(result)
    return result


def execute_sync(
    plan: ExecutionPlan,
    client: WatiClient,
    *,
    dry_run: bool = False,
    auto_confirm: bool = False,
    prompt_for_missing: bool = True,
) -> ExecutionResult:
    """Synchronous wrapper around execute() for use in CLI entry points."""
    return asyncio.run(
        execute(
            plan,
            client,
            dry_run=dry_run,
            auto_confirm=auto_confirm,
            prompt_for_missing=prompt_for_missing,
        )
    )
