from __future__ import annotations

import asyncio
import builtins

import httpx
import pytest

from agent.executor import execute
from agent.models import ExecutionPlan, PlanStep, RiskLevel, StepStatus
from wati.client import WatiClient
from wati.mock_client import MockWatiClient


def run(coro):
    return asyncio.run(coro)


def make_plan(*steps: PlanStep, summary: str = "Test plan") -> ExecutionPlan:
    return ExecutionPlan(summary=summary, steps=list(steps))


def step(
    tool: str,
    *,
    id: str = "",
    foreach: str | None = None,
    continue_on_error: bool = False,
    risk: RiskLevel = RiskLevel.LOW,
    description: str | None = None,
    **params,
) -> PlanStep:
    return PlanStep(
        id=id,
        tool=tool,
        params=params,
        foreach=foreach,
        continue_on_error=continue_on_error,
        description=description or f"Test: {tool}",
        risk=risk,
    )


CLIENT = MockWatiClient()


class TestDryRun:
    def test_dry_run_returns_one_skipped_result_per_step(self):
        plan = make_plan(
            step("get_contacts", id="contacts", tag="VIP"),
            step("get_message_templates", id="templates"),
        )
        result = run(execute(plan, CLIENT, dry_run=True, auto_confirm=True))
        assert len(result.results) == 2
        assert all(item.status == StepStatus.SKIPPED for item in result.results)


class TestStatefulExecution:
    def test_step_can_reference_previous_result(self):
        plan = make_plan(
            step(
                "get_contact_info",
                id="lookup_contact",
                whatsapp_number="6281234567890",
                description="Look up the contact",
            ),
            step(
                "assign_ticket",
                id="assign_support",
                whatsapp_number="{{ steps.lookup_contact.result.wAid }}",
                team_name="Support",
                description="Assign the same contact to Support",
            ),
            step(
                "add_tag",
                id="tag_contact",
                whatsapp_number="{{ steps.lookup_contact.result.wAid }}",
                tag="escalated",
                description="Tag the same contact as escalated",
            ),
            summary="Escalate one contact",
        )

        result = run(execute(plan, CLIENT, auto_confirm=True))

        assert result.succeeded == 3
        assert result.state["lookup_contact"]["result"]["fullName"] == "Dewi Rahayu"
        assert result.state["assign_support"]["status"] == "success"
        assert result.state["tag_contact"]["status"] == "success"

    def test_foreach_expands_across_contacts(self):
        plan = make_plan(
            step("get_message_templates", id="templates", description="Load templates"),
            step("get_contacts", id="vip_contacts", tag="VIP", description="Load VIP contacts"),
            step(
                "send_template_message",
                id="send_renewal",
                foreach="{{ steps.vip_contacts.result }}",
                continue_on_error=True,
                whatsapp_number="{{ item.wAid }}",
                template_name="renewal_reminder",
                broadcast_name="vip_renewal_batch",
                parameters=[{"name": "body_1", "value": "{{ item.fullName }}"}],
                description="Send renewal to every VIP contact",
            ),
            summary="VIP renewal flow",
        )

        result = run(execute(plan, CLIENT, auto_confirm=True))

        assert result.succeeded == 5
        assert len(result.state["vip_contacts"]["result"]) == 3
        assert len(result.state["send_renewal"]["results"]) == 3
        assert all(item["template_name"] == "renewal_reminder" for item in result.state["send_renewal"]["results"])

    def test_empty_foreach_list_succeeds_without_api_calls(self):
        plan = make_plan(
            step("get_contacts", id="missing_tag_contacts", tag="DOES_NOT_EXIST"),
            step(
                "send_session_message",
                id="message_contacts",
                foreach="{{ steps.missing_tag_contacts.result }}",
                continue_on_error=True,
                whatsapp_number="{{ item.wAid }}",
                message_text="Hello",
            ),
        )

        result = run(execute(plan, CLIENT, auto_confirm=True))

        assert result.state["missing_tag_contacts"]["result"] == []
        assert result.state["message_contacts"]["result"] == []
        assert result.results[-1].status == StepStatus.SUCCESS


class TestErrorHandling:
    def test_missing_required_parameters_fail_cleanly_without_prompt(self):
        plan = make_plan(
            step(
                "send_template_message",
                id="send_template",
                whatsapp_number="6281111111111",
                template_name="renewal_reminder",
                parameters=[{"name": "body_1", "value": "Andi"}],
            )
        )
        result = run(execute(plan, CLIENT, auto_confirm=True, prompt_for_missing=False))
        assert result.results[0].status == StepStatus.FAILED
        assert "broadcast_name" in result.results[0].error

    def test_missing_required_parameters_can_be_prompted(self, monkeypatch):
        monkeypatch.setattr(builtins, "input", lambda _: "vip_renewal_prompted")
        plan = make_plan(
            step(
                "send_template_message",
                id="send_template",
                whatsapp_number="6281111111111",
                template_name="renewal_reminder",
                parameters=[{"name": "body_1", "value": "Andi"}],
            )
        )
        result = run(execute(plan, CLIENT, auto_confirm=True))
        assert result.results[0].status == StepStatus.SUCCESS
        assert result.results[0].step.params["broadcast_name"] == "vip_renewal_prompted"

    def test_continue_on_error_allows_following_steps_to_run(self):
        class PartiallyFailingClient(MockWatiClient):
            async def send_template_message(self, whatsapp_number, template_name, broadcast_name, parameters):
                if whatsapp_number == "6282222222222":
                    raise ValueError("simulated send failure")
                return await super().send_template_message(
                    whatsapp_number, template_name, broadcast_name, parameters
                )

        plan = make_plan(
            step("get_contacts", id="vip_contacts", tag="VIP"),
            step(
                "send_template_message",
                id="send_renewal",
                foreach="{{ steps.vip_contacts.result }}",
                continue_on_error=True,
                whatsapp_number="{{ item.wAid }}",
                template_name="renewal_reminder",
                broadcast_name="vip_renewal_batch",
                parameters=[{"name": "body_1", "value": "{{ item.fullName }}"}],
            ),
            step("get_operators", id="operators"),
        )

        result = run(execute(plan, PartiallyFailingClient(), auto_confirm=True))

        assert result.failed == 1
        assert result.succeeded == 4
        assert result.state["send_renewal"]["status"] == "failed"
        assert len(result.state["send_renewal"]["failures"]) == 1
        assert result.state["operators"]["status"] == "success"

    def test_reference_to_unknown_step_fails_cleanly(self):
        plan = make_plan(
            step(
                "assign_ticket",
                id="assign_support",
                whatsapp_number="{{ steps.unknown_contact.result.wAid }}",
                team_name="Support",
            )
        )

        result = run(execute(plan, CLIENT, auto_confirm=True))
        assert result.results[0].status == StepStatus.FAILED
        assert "Unknown step reference" in result.results[0].error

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

        result = run(execute(make_plan(step("get_contacts", id="contacts", tag="VIP")), RetryClient(), auto_confirm=True))
        assert result.results[0].status == StepStatus.SUCCESS


class TestHighRiskGating:
    def test_medium_risk_step_skipped_when_not_confirmed(self):
        plan = make_plan(
            step(
                "send_session_message",
                id="message_contact",
                risk=RiskLevel.MEDIUM,
                whatsapp_number="6281111111111",
                message_text="Hello",
            ),
            step("get_operators", id="operators"),
        )

        result = run(execute(plan, CLIENT, auto_confirm=False))

        assert result.results[0].status == StepStatus.SKIPPED
        assert result.results[1].status == StepStatus.SUCCESS

    def test_high_risk_step_skipped_when_not_confirmed(self):
        plan = make_plan(
            step("get_message_templates", id="templates"),
            step(
                "send_broadcast_to_segment",
                id="broadcast",
                risk=RiskLevel.HIGH,
                template_name="flash_sale",
                broadcast_name="test",
                segment_name="all_contacts",
            ),
            step("get_operators", id="operators"),
        )

        result = run(execute(plan, CLIENT, auto_confirm=False))

        assert result.results[0].status == StepStatus.SUCCESS
        assert result.results[1].status == StepStatus.SKIPPED
        assert result.results[2].status == StepStatus.SUCCESS
