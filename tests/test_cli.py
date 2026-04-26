from __future__ import annotations

import runpy
import sys

import pytest

from agent.models import ExecutionPlan


def test_module_entrypoint_invokes_main(monkeypatch, capsys):
    monkeypatch.setattr(
        "agent.planner.plan",
        lambda instruction: ExecutionPlan(summary="demo", steps=[]),
    )
    monkeypatch.setattr("agent.client.get_client", lambda: object())

    class DummyResult:
        failed = 0

    monkeypatch.setattr("agent.executor.execute_sync", lambda *args, **kwargs: DummyResult())
    monkeypatch.setattr(
        sys,
        "argv",
        ["agent.cli", "Find all contacts tagged VIP", "--dry-run"],
    )

    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module("agent.cli", run_name="__main__")

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "Planning instruction..." in output
    assert "Planner ready. Preparing client..." in output
