"""
Execution engine for stateful WATI plans.

The executor understands step ordering, dry-run preview, parameter prompting,
high-risk confirmations, basic rate-limit retries, and dataflow between steps.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

import httpx
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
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
EXPR_PATTERN = re.compile(r"\{\{\s*(.+?)\s*\}\}")
RESULT_PREVIEW_MAX_LINES = 10


def _print_explain_plan(plan: ExecutionPlan, dry_run: bool = False) -> None:
    title = f"[bold]Execution plan[/bold] - {plan.summary}"
    if dry_run:
        title += "  [yellow](dry-run - no API calls will be made)[/yellow]"

    table = Table(
        box=box.ROUNDED,
        show_header=True,
        header_style="bold cyan",
        title=title,
        title_justify="left",
        expand=True,
    )
    table.add_column("#", style="dim", width=3, justify="right")
    table.add_column("Step ID", style="bold white", min_width=18)
    table.add_column("Tool", style="bold white", min_width=24)
    table.add_column("Description")
    table.add_column("Scope", width=24)
    table.add_column("Risk", justify="center", width=8)

    for i, step in enumerate(plan.steps, start=1):
        if step.risk == RiskLevel.HIGH:
            risk_label = "[red]HIGH[/red]"
        elif step.risk == RiskLevel.MEDIUM:
            risk_label = "[yellow]medium[/yellow]"
        else:
            risk_label = "[green]low[/green]"
        scope = f"foreach {step.foreach}" if step.foreach else "once"
        table.add_row(str(i), step.id or f"step_{i}", step.tool, step.description, scope, risk_label)

    console.print()
    console.print(table)
    console.print()


def _print_step_running(i: int, step: PlanStep, iteration_index: int | None, total: int) -> None:
    iteration_label = ""
    if iteration_index is not None:
        iteration_label = f" [{iteration_index + 1}/{total}]"
    console.print(
        f"  [cyan]>[/cyan] Step {i}{iteration_label}: [bold]{step.tool}[/bold] - {step.description}"
    )


def _print_step_result(result: StepResult) -> None:
    if result.status == StepStatus.SUCCESS:
        console.print("    [green]done[/green]")
        if result.data is not None:
            for line in _preview_lines(result.data):
                console.print(f"      {line}")
    elif result.status == StepStatus.FAILED:
        console.print(f"    [red]failed[/red]: {result.error}")
    else:
        console.print("    [yellow]skipped[/yellow]")


def _preview_lines(data: Any) -> list[str]:
    if isinstance(data, str):
        lines = data.splitlines() or [data]
    else:
        lines = json.dumps(data, ensure_ascii=False, indent=2, default=str).splitlines()

    if len(lines) <= RESULT_PREVIEW_MAX_LINES:
        return lines

    remaining = len(lines) - RESULT_PREVIEW_MAX_LINES
    return [*lines[:RESULT_PREVIEW_MAX_LINES], f"... ({remaining} more lines)"]


def _print_summary(result: ExecutionResult) -> None:
    if result.all_ok:
        console.print(
            Panel(
                f"[green bold]All {result.succeeded} execution(s) completed successfully.[/green bold]",
                title="Done",
                border_style="green",
            )
        )
    else:
        msg = Text()
        msg.append(f"{result.succeeded} succeeded", style="green")
        msg.append("   ")
        msg.append(f"{result.failed} failed", style="red")
        if result.skipped:
            msg.append("   ")
            msg.append(f"{result.skipped} skipped", style="yellow")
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


def _confirm(step: PlanStep, iteration_count: int) -> bool:
    risk_label = "High-risk" if step.risk == RiskLevel.HIGH else "Medium-risk"
    header = f"\n  [bold red]{risk_label} action:[/bold red] [bold]{step.tool}[/bold]\n"
    scope = f"  This step will run {iteration_count} time(s).\n" if iteration_count > 1 else ""
    console.print(header + f"  {step.description}\n{scope}  Params: {step.params}\n")
    try:
        answer = input("  Proceed? (y/n): ").strip().lower()
    except (EOFError, KeyboardInterrupt, OSError):
        console.print("  [yellow]Non-interactive mode - skipping high-risk step.[/yellow]")
        return False
    return answer == "y"


def _lookup_path(value: Any, path: str) -> Any:
    current = value
    for match in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)|\[(\d+)\]", path):
        key, index = match.groups()
        if key is not None:
            if isinstance(current, dict):
                current = current[key]
            else:
                current = getattr(current, key)
        else:
            current = current[int(index)]
    return current


def _resolve_expression(expr: str, state: dict[str, Any], local_scope: dict[str, Any]) -> Any:
    expr = expr.strip()
    if expr == "item":
        return local_scope["item"]
    if expr == "index":
        return local_scope["index"]
    if expr.startswith("item."):
        return _lookup_path(local_scope["item"], expr[len("item.") :])
    if expr.startswith("steps."):
        remainder = expr[len("steps.") :]
        step_id, _, path = remainder.partition(".")
        if step_id not in state:
            raise KeyError(f"Unknown step reference: {step_id}")
        base = state[step_id]
        return _lookup_path(base, path) if path else base
    raise KeyError(f"Unsupported expression: {expr}")


def _resolve_value(value: Any, state: dict[str, Any], local_scope: dict[str, Any]) -> Any:
    if isinstance(value, str):
        full_match = EXPR_PATTERN.fullmatch(value)
        if full_match:
            return _resolve_expression(full_match.group(1), state, local_scope)

        def replace(match: re.Match[str]) -> str:
            resolved = _resolve_expression(match.group(1), state, local_scope)
            return "" if resolved is None else str(resolved)

        return EXPR_PATTERN.sub(replace, value)

    if isinstance(value, list):
        return [_resolve_value(item, state, local_scope) for item in value]

    if isinstance(value, dict):
        return {key: _resolve_value(item, state, local_scope) for key, item in value.items()}

    return value


def _iteration_scopes(step: PlanStep, state: dict[str, Any]) -> list[dict[str, Any]]:
    if not step.foreach:
        return [{"index": 0}]

    resolved = _resolve_value(step.foreach, state, {})
    if resolved is None:
        return []
    if not isinstance(resolved, list):
        raise TypeError(f"Step {step.id or step.tool} foreach must resolve to a list.")
    return [{"item": item, "index": index} for index, item in enumerate(resolved)]


def _store_step_state(
    state: dict[str, Any],
    step_id: str,
    step: PlanStep,
    successes: list[Any],
    failures: list[dict[str, Any]],
    skipped: bool = False,
) -> None:
    if skipped:
        status = StepStatus.SKIPPED.value
    elif failures:
        status = StepStatus.FAILED.value
    else:
        status = StepStatus.SUCCESS.value

    result_value: Any
    if step.foreach:
        result_value = successes
    else:
        result_value = successes[0] if successes else None

    state[step_id] = {
        "id": step_id,
        "tool": step.tool,
        "status": status,
        "result": result_value,
        "results": successes,
        "failures": failures,
        "description": step.description,
    }


async def _run_step(client: WatiClient, step: PlanStep) -> Any:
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
            wait_seconds = 2**attempt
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
    _print_explain_plan(plan, dry_run=dry_run)

    result = ExecutionResult(plan=plan)

    if dry_run:
        for step in plan.steps:
            result.results.append(StepResult(step=step, status=StepStatus.SKIPPED))
        return result

    failed = False
    state: dict[str, Any] = {}

    for i, step in enumerate(plan.steps, start=1):
        step_id = step.id or f"step_{i}"

        if failed:
            skipped_result = StepResult(step=step, status=StepStatus.SKIPPED)
            result.results.append(skipped_result)
            _store_step_state(state, step_id, step, [], [], skipped=True)
            continue

        try:
            scopes = _iteration_scopes(step, state)
        except Exception as exc:
            step_result = StepResult(step=step, status=StepStatus.FAILED, error=str(exc))
            result.results.append(step_result)
            _store_step_state(state, step_id, step, [], [{"error": str(exc)}])
            failed = True
            _print_step_result(step_result)
            continue

        if step.risk in {RiskLevel.MEDIUM, RiskLevel.HIGH} and not auto_confirm:
            preview_scope = scopes[0] if scopes else {"index": 0}
            preview_step = step.model_copy(deep=True)
            preview_step.id = step_id
            try:
                preview_step.params = _resolve_value(step.params, state, preview_scope)
            except Exception as exc:
                step_result = StepResult(step=preview_step, status=StepStatus.FAILED, error=str(exc))
                result.results.append(step_result)
                _store_step_state(state, step_id, step, [], [{"error": str(exc)}])
                failed = True
                _print_step_result(step_result)
                continue
            if not _confirm(preview_step, len(scopes)):
                skipped_result = StepResult(step=preview_step, status=StepStatus.SKIPPED)
                result.results.append(skipped_result)
                _store_step_state(state, step_id, step, [], [], skipped=True)
                console.print(f"  [yellow]Step {i} cancelled by user.[/yellow]")
                continue

        if step.foreach and not scopes:
            empty_result = StepResult(step=step, status=StepStatus.SUCCESS, data=[])
            result.results.append(empty_result)
            _store_step_state(state, step_id, step, [], [])
            _print_step_result(empty_result)
            continue

        successes: list[Any] = []
        failures: list[dict[str, Any]] = []

        for scope_index, scope in enumerate(scopes):
            resolved_step = step.model_copy(deep=True)
            resolved_step.id = step_id
            try:
                resolved_step.params = _resolve_value(step.params, state, scope)
            except Exception as exc:
                step_result = StepResult(
                    step=resolved_step,
                    status=StepStatus.FAILED,
                    error=str(exc),
                    iteration_index=scope.get("index") if step.foreach else None,
                    iteration_item=scope.get("item"),
                )
                failures.append(
                    {
                        "iteration_index": scope.get("index") if step.foreach else None,
                        "item": scope.get("item"),
                        "error": str(exc),
                    }
                )
                result.results.append(step_result)
                _print_step_result(step_result)
                if not step.continue_on_error:
                    failed = True
                    break
                continue

            missing = _missing_params(resolved_step)
            if missing and prompt_for_missing:
                missing = _collect_missing_params(resolved_step)

            if missing:
                step_result = StepResult(
                    step=resolved_step,
                    status=StepStatus.FAILED,
                    error=f"Missing required parameters: {', '.join(missing)}",
                    iteration_index=scope.get("index") if step.foreach else None,
                    iteration_item=scope.get("item"),
                )
                result.results.append(step_result)
                failures.append(
                    {
                        "iteration_index": scope.get("index") if step.foreach else None,
                        "item": scope.get("item"),
                        "error": step_result.error,
                    }
                )
                _print_step_result(step_result)
                if not step.continue_on_error:
                    failed = True
                    break
                continue

            _print_step_running(i, resolved_step, scope.get("index") if step.foreach else None, len(scopes))

            try:
                data = await _run_step_with_retry(client, resolved_step)
                step_result = StepResult(
                    step=resolved_step,
                    status=StepStatus.SUCCESS,
                    data=data,
                    iteration_index=scope.get("index") if step.foreach else None,
                    iteration_item=scope.get("item"),
                )
                successes.append(data)
            except Exception as exc:
                step_result = StepResult(
                    step=resolved_step,
                    status=StepStatus.FAILED,
                    error=str(exc),
                    iteration_index=scope.get("index") if step.foreach else None,
                    iteration_item=scope.get("item"),
                )
                failures.append(
                    {
                        "iteration_index": scope.get("index") if step.foreach else None,
                        "item": scope.get("item"),
                        "error": str(exc),
                    }
                )
                logger.exception("Step %s (%s) failed.", i, step.tool)
                if not step.continue_on_error:
                    failed = True

            result.results.append(step_result)
            _print_step_result(step_result)

            if failed:
                break

        _store_step_state(state, step_id, step, successes, failures)
        if failures and not step.continue_on_error:
            failed = True

    result.state = state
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
    return asyncio.run(
        execute(
            plan,
            client,
            dry_run=dry_run,
            auto_confirm=auto_confirm,
            prompt_for_missing=prompt_for_missing,
        )
    )
