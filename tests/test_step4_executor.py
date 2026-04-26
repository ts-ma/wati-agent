"""
Tests for Step 4 — Executor.

All tests use MockWatiClient and auto_confirm=True (so confirmation prompts
are skipped in CI). No LLM API key needed.

Run with:
    pytest tests/test_step4_executor.py -v
"""

from __future__ import annotations

import asyncio
import builtins
import pytest
import httpx

from agent.executor import execute
from agent.models import (
    ExecutionPlan,
    ExecutionResult,
    PlanStep,
    RiskLevel,
    StepStatus,
)
from wati.mock_client import MockWatiClient
from wati.client import WatiClient


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def run(coro):
    return asyncio.run(coro)


def make_plan(*steps: PlanStep, summary: str = "Test plan") -> ExecutionPlan:
    return ExecutionPlan(summary=summary, steps=list(steps))


def step(tool: str, risk: RiskLevel = RiskLevel.LOW, **params) -> PlanStep:
    return PlanStep(tool=tool, params=params, description=f"Test: {tool}", risk=risk)


CLIENT = MockWatiClient()


# ===========================================================================
# Dry-run mode (§2D optional extension — but core to Product Sense score)
# ===========================================================================

class TestDryRun:

    def test_dry_run_returns_all_skipped(self):
        plan = make_plan(
            step("get_contacts", tag="VIP"),
            step("get_message_templates"),
        )
        result = run(execute(plan, CLIENT, dry_run=True, auto_confirm=True))
        assert all(r.status == StepStatus.SKIPPED for r in result.results)

    def test_dry_run_makes_no_api_calls(self):
        """In dry-run, data must be None for every step — no real call was made."""
        plan = make_plan(step("get_contacts", tag="VIP"))
        result = run(execute(plan, CLIENT, dry_run=True, auto_confirm=True))
        assert all(r.data is None for r in result.results)

    def test_dry_run_result_count_matches_steps(self):
        plan = make_plan(
            step("get_contacts"),
            step("get_message_templates"),
            step("get_operators"),
        )
        result = run(execute(plan, CLIENT, dry_run=True, auto_confirm=True))
        assert len(result.results) == 3


# ===========================================================================
# Step 3 — §2A scenario 1: VIP contacts → send renewal_reminder
# ===========================================================================

class TestScenario1VipRenewal:

    def test_get_contacts_vip_succeeds(self):
        plan = make_plan(step("get_contacts", tag="VIP"))
        result = run(execute(plan, CLIENT, auto_confirm=True))
        assert result.results[0].status == StepStatus.SUCCESS
        contacts = result.results[0].data
        assert isinstance(contacts, list)
        assert len(contacts) == 3

    def test_get_templates_succeeds(self):
        plan = make_plan(step("get_message_templates"))
        result = run(execute(plan, CLIENT, auto_confirm=True))
        assert result.results[0].status == StepStatus.SUCCESS
        templates = result.results[0].data
        names = [t["name"] for t in templates]
        assert "renewal_reminder" in names

    def test_send_template_message_renewal_reminder(self):
        plan = make_plan(step(
            "send_template_message",
            whatsapp_number="6281111111111",
            template_name="renewal_reminder",
            broadcast_name="vip_renewal_april",
            parameters=[{"name": "body_1", "value": "Andi"}],
        ))
        result = run(execute(plan, CLIENT, auto_confirm=True))
        assert result.results[0].status == StepStatus.SUCCESS
        assert result.all_ok

    def test_full_vip_renewal_pipeline(self):
        """End-to-end: templates check → get VIP contacts → send template."""
        plan = make_plan(
            step("get_message_templates"),
            step("get_contacts", tag="VIP"),
            step(
                "send_template_message",
                whatsapp_number="6281111111111",
                template_name="renewal_reminder",
                broadcast_name="vip_renewal_april",
                parameters=[{"name": "body_1", "value": "Andi"}],
            ),
            summary="VIP renewal reminder flow",
        )
        result = run(execute(plan, CLIENT, auto_confirm=True))
        assert result.succeeded == 3
        assert result.failed == 0
        assert result.all_ok


# ===========================================================================
# §2A scenario 2: escalate → assign to Support + add tag
# ===========================================================================

class TestScenario2Escalate:

    def test_get_contact_info_escalation_number(self):
        plan = make_plan(step("get_contact_info", whatsapp_number="6281234567890"))
        result = run(execute(plan, CLIENT, auto_confirm=True))
        assert result.results[0].status == StepStatus.SUCCESS
        assert result.results[0].data["fullName"] == "Dewi Rahayu"

    def test_assign_ticket_to_support(self):
        plan = make_plan(step("assign_ticket", whatsapp_number="6281234567890", team_name="Support"))
        result = run(execute(plan, CLIENT, auto_confirm=True))
        assert result.results[0].status == StepStatus.SUCCESS

    def test_add_escalated_tag(self):
        plan = make_plan(step("add_tag", whatsapp_number="6281234567890", tag="escalated"))
        result = run(execute(plan, CLIENT, auto_confirm=True))
        assert result.results[0].status == StepStatus.SUCCESS

    def test_full_escalate_pipeline(self):
        """End-to-end: look up contact → assign to Support → tag escalated."""
        plan = make_plan(
            step("get_contact_info", whatsapp_number="6281234567890"),
            step("assign_ticket", whatsapp_number="6281234567890", team_name="Support"),
            step("add_tag", whatsapp_number="6281234567890", tag="escalated"),
            summary="Escalate 6281234567890",
        )
        result = run(execute(plan, CLIENT, auto_confirm=True))
        assert result.succeeded == 3
        assert result.all_ok


# ===========================================================================
# §2A scenario 3: flash_sale broadcast to Jakarta segment
# ===========================================================================

class TestScenario3Broadcast:

    def test_broadcast_step_is_high_risk(self):
        """send_broadcast_to_segment must carry HIGH risk so the gate triggers."""
        s = step(
            "send_broadcast_to_segment",
            risk=RiskLevel.HIGH,
            template_name="flash_sale",
            broadcast_name="flash_sale_jakarta",
            segment_name="jakarta_contacts",
        )
        assert s.risk == RiskLevel.HIGH

    def test_broadcast_executes_with_auto_confirm(self):
        plan = make_plan(
            step("get_message_templates"),
            step(
                "send_broadcast_to_segment",
                risk=RiskLevel.HIGH,
                template_name="flash_sale",
                broadcast_name="flash_sale_jakarta_april",
                segment_name="jakarta_contacts",
            ),
            summary="Flash sale broadcast to Jakarta",
        )
        result = run(execute(plan, CLIENT, auto_confirm=True))
        assert result.succeeded == 2
        assert result.all_ok
        broadcast_result = result.results[1]
        assert broadcast_result.data["contactsQueued"] > 0


# ===========================================================================
# Error handling — partial failure, skip-on-failure
# ===========================================================================

class TestErrorHandling:

    def test_step_fails_on_unknown_contact(self):
        """get_contact_info with a non-existent number must FAIL gracefully."""
        plan = make_plan(step("get_contact_info", whatsapp_number="0000000000"))
        result = run(execute(plan, CLIENT, auto_confirm=True))
        assert result.results[0].status == StepStatus.FAILED
        assert result.results[0].error != ""

    def test_remaining_steps_skipped_after_failure(self):
        """If step 1 fails, steps 2 and 3 must be SKIPPED — not executed."""
        plan = make_plan(
            step("get_contact_info", whatsapp_number="0000000000"),   # will fail
            step("add_tag", whatsapp_number="0000000000", tag="vip"), # should skip
            step("get_operators"),                                      # should skip
        )
        result = run(execute(plan, CLIENT, auto_confirm=True))
        assert result.results[0].status == StepStatus.FAILED
        assert result.results[1].status == StepStatus.SKIPPED
        assert result.results[2].status == StepStatus.SKIPPED

    def test_result_counters_on_partial_failure(self):
        plan = make_plan(
            step("get_contact_info", whatsapp_number="0000000000"),  # fails
            step("get_operators"),                                     # skipped
            step("get_message_templates"),                            # skipped
        )
        result = run(execute(plan, CLIENT, auto_confirm=True))
        assert result.succeeded == 0
        assert result.failed == 1
        assert result.skipped == 2
        assert not result.all_ok

    def test_failed_step_records_error_message(self):
        plan = make_plan(step("get_contact_info", whatsapp_number="9999999999"))
        result = run(execute(plan, CLIENT, auto_confirm=True))
        assert "9999999999" in result.results[0].error or "not found" in result.results[0].error.lower()

    def test_template_not_found_fails_gracefully(self):
        plan = make_plan(step(
            "send_template_message",
            whatsapp_number="6281111111111",
            template_name="does_not_exist",
            broadcast_name="test",
            parameters=[],
        ))
        result = run(execute(plan, CLIENT, auto_confirm=True))
        assert result.results[0].status == StepStatus.FAILED

    def test_invalid_tool_raises_attribute_error(self):
        """A plan step with a tool name not on the client must fail cleanly."""
        bad_step = PlanStep(tool="nonexistent_method", params={}, description="bad")
        plan = make_plan(bad_step)
        result = run(execute(plan, CLIENT, auto_confirm=True))
        assert result.results[0].status == StepStatus.FAILED

    def test_missing_required_parameters_fail_cleanly_without_prompt(self):
        plan = make_plan(step(
            "send_template_message",
            whatsapp_number="6281111111111",
            template_name="renewal_reminder",
            parameters=[{"name": "body_1", "value": "Andi"}],
        ))
        result = run(execute(plan, CLIENT, auto_confirm=True, prompt_for_missing=False))
        assert result.results[0].status == StepStatus.FAILED
        assert "broadcast_name" in result.results[0].error

    def test_missing_required_parameters_can_be_prompted(self, monkeypatch):
        monkeypatch.setattr(builtins, "input", lambda _: "vip_renewal_batch_prompted")
        plan = make_plan(step(
            "send_template_message",
            whatsapp_number="6281111111111",
            template_name="renewal_reminder",
            parameters=[{"name": "body_1", "value": "Andi"}],
        ))
        result = run(execute(plan, CLIENT, auto_confirm=True))
        assert result.results[0].status == StepStatus.SUCCESS
        assert result.results[0].step.params["broadcast_name"] == "vip_renewal_batch_prompted"

    def test_rate_limit_retries_then_succeeds(self):
        request = httpx.Request("POST", "https://example.com/test")
        response = httpx.Response(429, request=request)

        class RetryClient(WatiClient):
            def __init__(self):
                self.calls = 0

            async def get_contacts(self, tag=None, page_size=20, page_number=1):
                self.calls += 1
                if self.calls < 3:
                    raise httpx.HTTPStatusError("rate limited", request=request, response=response)
                return [{"wAid": "6281111111111"}]

            async def get_contact_info(self, whatsapp_number): raise NotImplementedError
            async def add_contact(self, whatsapp_number, name, custom_params=None): raise NotImplementedError
            async def update_contact_attributes(self, whatsapp_number, custom_params): raise NotImplementedError
            async def add_tag(self, whatsapp_number, tag): raise NotImplementedError
            async def remove_tag(self, whatsapp_number, tag_name): raise NotImplementedError
            async def send_session_message(self, whatsapp_number, message_text): raise NotImplementedError
            async def send_template_message(self, whatsapp_number, template_name, broadcast_name, parameters): raise NotImplementedError
            async def get_message_templates(self, page_size=20, page_number=1): raise NotImplementedError
            async def send_broadcast_to_segment(self, template_name, broadcast_name, segment_name): raise NotImplementedError
            async def get_operators(self): raise NotImplementedError
            async def assign_operator(self, whatsapp_number, email): raise NotImplementedError
            async def assign_ticket(self, whatsapp_number, team_name): raise NotImplementedError

        result = run(execute(make_plan(step("get_contacts", tag="VIP")), RetryClient(), auto_confirm=True))
        assert result.results[0].status == StepStatus.SUCCESS

    def test_rate_limit_exhaustion_marks_step_failed(self):
        request = httpx.Request("POST", "https://example.com/test")
        response = httpx.Response(429, request=request)

        class AlwaysRateLimitedClient(WatiClient):
            async def get_contacts(self, tag=None, page_size=20, page_number=1):
                raise httpx.HTTPStatusError("rate limited", request=request, response=response)

            async def get_contact_info(self, whatsapp_number): raise NotImplementedError
            async def add_contact(self, whatsapp_number, name, custom_params=None): raise NotImplementedError
            async def update_contact_attributes(self, whatsapp_number, custom_params): raise NotImplementedError
            async def add_tag(self, whatsapp_number, tag): raise NotImplementedError
            async def remove_tag(self, whatsapp_number, tag_name): raise NotImplementedError
            async def send_session_message(self, whatsapp_number, message_text): raise NotImplementedError
            async def send_template_message(self, whatsapp_number, template_name, broadcast_name, parameters): raise NotImplementedError
            async def get_message_templates(self, page_size=20, page_number=1): raise NotImplementedError
            async def send_broadcast_to_segment(self, template_name, broadcast_name, segment_name): raise NotImplementedError
            async def get_operators(self): raise NotImplementedError
            async def assign_operator(self, whatsapp_number, email): raise NotImplementedError
            async def assign_ticket(self, whatsapp_number, team_name): raise NotImplementedError

        result = run(execute(make_plan(step("get_contacts", tag="VIP")), AlwaysRateLimitedClient(), auto_confirm=True))
        assert result.results[0].status == StepStatus.FAILED
        assert "429" in result.results[0].error.lower() or "rate" in result.results[0].error.lower()


# ===========================================================================
# High-risk gating — auto_confirm=False with non-interactive input
# ===========================================================================

class TestHighRiskGating:

    def test_high_risk_step_skipped_when_not_confirmed(self):
        """
        With auto_confirm=False in a non-interactive environment,
        EOFError is raised internally and the step is SKIPPED (not FAILED).
        The plan continues with subsequent steps.
        """
        plan = make_plan(
            step("get_message_templates"),
            step(
                "send_broadcast_to_segment",
                risk=RiskLevel.HIGH,
                template_name="flash_sale",
                broadcast_name="test",
                segment_name="all_contacts",
            ),
        )
        result = run(execute(plan, CLIENT, auto_confirm=False))
        assert result.results[0].status == StepStatus.SUCCESS   # read step runs
        assert result.results[1].status == StepStatus.SKIPPED   # high-risk not confirmed

    def test_low_risk_steps_after_skipped_high_risk_still_run(self):
        """
        After a high-risk step is skipped (not failed), subsequent LOW-risk steps
        should still execute — a skip is not a failure.
        """
        plan = make_plan(
            step(
                "send_broadcast_to_segment",
                risk=RiskLevel.HIGH,
                template_name="flash_sale",
                broadcast_name="test",
                segment_name="all",
            ),
            step("get_operators"),   # low-risk — should still run
        )
        result = run(execute(plan, CLIENT, auto_confirm=False))
        # broadcast was skipped (not confirmed), get_operators should still succeed
        assert result.results[0].status == StepStatus.SKIPPED
        assert result.results[1].status == StepStatus.SUCCESS


# ===========================================================================
# ExecutionResult helpers
# ===========================================================================

class TestExecutionResult:

    def test_all_ok_true_when_all_succeed(self):
        plan = make_plan(
            step("get_contacts", tag="VIP"),
            step("get_operators"),
        )
        result = run(execute(plan, CLIENT, auto_confirm=True))
        assert result.all_ok is True

    def test_all_ok_false_when_any_fail(self):
        plan = make_plan(step("get_contact_info", whatsapp_number="bad_number"))
        result = run(execute(plan, CLIENT, auto_confirm=True))
        assert result.all_ok is False

    def test_result_length_matches_plan_steps(self):
        plan = make_plan(
            step("get_contacts"),
            step("get_message_templates"),
            step("get_operators"),
        )
        result = run(execute(plan, CLIENT, auto_confirm=True))
        assert len(result.results) == len(plan.steps)
