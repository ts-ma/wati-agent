"""
Tests for Step 1 (models) and Step 2 (mock client + tool definitions).

Run with:
    pytest tests/test_step1_step2.py -v

No LLM API key needed.
No network access needed.
Everything runs against MockWatiClient.
"""

from __future__ import annotations

import asyncio
import pytest

from agent.models import (
    Contact, Template, Operator,
    PlanStep, ExecutionPlan, RiskLevel,
    StepResult, StepStatus, ExecutionResult,
)
from agent.tools import TOOLS, get_tool_names
from wati.mock_client import MockWatiClient


# Convenience: run async tests synchronously
def run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


# ===========================================================================
# Step 1 — Models
# ===========================================================================

class TestModels:

    def test_contact_defaults(self):
        c = Contact(whatsapp_number="6281111111111")
        assert c.name == ""
        assert c.tags == []
        assert c.custom_params == {}

    def test_plan_step_defaults_to_low_risk(self):
        step = PlanStep(tool="get_contacts", description="Fetch VIP contacts")
        assert step.risk == RiskLevel.LOW

    def test_high_risk_step(self):
        step = PlanStep(
            tool="send_broadcast_to_segment",
            description="Send flash_sale broadcast",
            risk=RiskLevel.HIGH,
        )
        assert step.risk == RiskLevel.HIGH

    def test_execution_plan_ordered(self):
        plan = ExecutionPlan(
            summary="Fetch VIP contacts and send renewal_reminder",
            steps=[
                PlanStep(tool="get_contacts", params={"tag": "VIP"}, description="Get VIPs"),
                PlanStep(tool="get_message_templates", description="Verify template exists"),
                PlanStep(tool="send_template_message", params={"template_name": "renewal_reminder"}, description="Send"),
            ],
        )
        assert len(plan.steps) == 3
        assert plan.steps[0].tool == "get_contacts"

    def test_execution_result_counters(self):
        step = PlanStep(tool="get_contacts", description="test")
        result = ExecutionResult(
            plan=ExecutionPlan(summary="test", steps=[step, step, step]),
            results=[
                StepResult(step=step, status=StepStatus.SUCCESS),
                StepResult(step=step, status=StepStatus.FAILED, error="API error"),
                StepResult(step=step, status=StepStatus.SKIPPED),
            ],
        )
        assert result.succeeded == 1
        assert result.failed == 1
        assert result.skipped == 1
        assert result.all_ok is False

    def test_execution_result_all_ok(self):
        step = PlanStep(tool="add_tag", description="test")
        result = ExecutionResult(
            plan=ExecutionPlan(summary="test", steps=[step]),
            results=[StepResult(step=step, status=StepStatus.SUCCESS, data={"result": True})],
        )
        assert result.all_ok is True


# ===========================================================================
# Step 2A — MockWatiClient: Contacts
# ===========================================================================

class TestMockContacts:

    def setup_method(self):
        self.client = MockWatiClient()

    def test_get_all_contacts(self):
        contacts = run(self.client.get_contacts())
        assert len(contacts) == 5

    def test_get_contacts_by_tag_vip(self):
        """Scenario §2A example 1 — find VIP contacts."""
        contacts = run(self.client.get_contacts(tag="VIP"))
        assert len(contacts) == 3
        for c in contacts:
            assert "VIP" in c["tags"]

    def test_get_contact_info_escalate_contact(self):
        """Scenario §2A example 2 — look up the escalation contact."""
        contact = run(self.client.get_contact_info("6281234567890"))
        assert contact["fullName"] == "Dewi Rahayu"

    def test_get_contact_info_not_found(self):
        with pytest.raises(ValueError, match="Contact not found"):
            run(self.client.get_contact_info("0000000000"))

    def test_pagination(self):
        page1 = run(self.client.get_contacts(page_size=2, page_number=1))
        page2 = run(self.client.get_contacts(page_size=2, page_number=2))
        assert len(page1) == 2
        assert len(page2) == 2
        assert page1[0]["wAid"] != page2[0]["wAid"]


# ===========================================================================
# Step 2B — MockWatiClient: Tags (destructive actions)
# ===========================================================================

class TestMockTags:

    def setup_method(self):
        self.client = MockWatiClient()

    def test_add_tag(self):
        result = run(self.client.add_tag("6281234567890", "escalated"))
        assert result["result"] is True
        assert result["tag"] == "escalated"

    def test_remove_tag(self):
        result = run(self.client.remove_tag("6281111111111", "VIP"))
        assert result["result"] is True
        assert result["removedTag"] == "VIP"


# ===========================================================================
# Step 2C — MockWatiClient: Messages & Templates
# ===========================================================================

class TestMockMessages:

    def setup_method(self):
        self.client = MockWatiClient()

    def test_get_message_templates(self):
        templates = run(self.client.get_message_templates())
        names = [t["name"] for t in templates]
        assert "renewal_reminder" in names
        assert "flash_sale" in names

    def test_send_template_message_renewal_reminder(self):
        """Scenario §2A example 1 — send renewal_reminder to a VIP contact."""
        result = run(self.client.send_template_message(
            whatsapp_number="6281111111111",
            template_name="renewal_reminder",
            broadcast_name="vip_renewal_batch_1",
            parameters=[{"name": "body_1", "value": "Andi"}],
        ))
        assert result["result"] is True
        assert result["template_name"] == "renewal_reminder"

    def test_send_template_message_unknown_template(self):
        with pytest.raises(ValueError, match="Template not found"):
            run(self.client.send_template_message(
                whatsapp_number="6281111111111",
                template_name="nonexistent_template",
                broadcast_name="test",
                parameters=[],
            ))

    def test_send_session_message(self):
        result = run(self.client.send_session_message("6281234567890", "Hello from agent!"))
        assert result["result"] is True


# ===========================================================================
# Step 2D — MockWatiClient: Broadcasts
# ===========================================================================

class TestMockBroadcasts:

    def setup_method(self):
        self.client = MockWatiClient()

    def test_send_broadcast_flash_sale(self):
        """Scenario §2A example 3 — flash_sale broadcast to Jakarta segment."""
        result = run(self.client.send_broadcast_to_segment(
            template_name="flash_sale",
            broadcast_name="flash_sale_jakarta_april",
            segment_name="jakarta_contacts",
        ))
        assert result["result"] is True
        assert result["contactsQueued"] > 0

    def test_broadcast_unknown_template(self):
        with pytest.raises(ValueError, match="Template not found"):
            run(self.client.send_broadcast_to_segment(
                template_name="does_not_exist",
                broadcast_name="test",
                segment_name="all",
            ))


# ===========================================================================
# Step 2E — MockWatiClient: Operators & Tickets
# ===========================================================================

class TestMockOperators:

    def setup_method(self):
        self.client = MockWatiClient()

    def test_get_operators(self):
        operators = run(self.client.get_operators())
        emails = [o["email"] for o in operators]
        assert "support1@company.com" in emails

    def test_assign_ticket_to_support(self):
        """Scenario §2A example 2 — assign to Support team."""
        result = run(self.client.assign_ticket("6281234567890", "Support"))
        assert result["result"] is True
        assert result["teamName"] == "Support"

    def test_assign_operator_by_email(self):
        result = run(self.client.assign_operator("6281234567890", "support1@company.com"))
        assert result["result"] is True

    def test_assign_operator_not_found(self):
        with pytest.raises(ValueError, match="Operator not found"):
            run(self.client.assign_operator("6281234567890", "ghost@company.com"))


# ===========================================================================
# Step 2F — Tool definitions
# ===========================================================================

class TestToolDefinitions:

    def test_all_client_methods_have_a_tool(self):
        """Every WatiClient method must have a corresponding tool definition."""
        tool_names = get_tool_names()
        expected = [
            "get_contacts", "get_contact_info",
            "add_contact", "update_contact_attributes",
            "add_tag", "remove_tag",
            "send_session_message", "send_template_message",
            "get_message_templates",
            "send_broadcast_to_segment",
            "get_operators", "assign_operator", "assign_ticket",
        ]
        for name in expected:
            assert name in tool_names, f"Missing tool definition: {name}"

    def test_every_tool_has_required_fields(self):
        for tool in TOOLS:
            assert "name" in tool, f"Tool missing 'name': {tool}"
            assert "description" in tool, f"Tool {tool['name']} missing 'description'"
            assert "input_schema" in tool, f"Tool {tool['name']} missing 'input_schema'"
            schema = tool["input_schema"]
            assert "properties" in schema, f"Tool {tool['name']} schema missing 'properties'"
            assert "required" in schema, f"Tool {tool['name']} schema missing 'required'"

    def test_destructive_tools_are_documented(self):
        """send_broadcast_to_segment and remove_tag must mention DESTRUCTIVE in their description."""
        destructive = {"send_broadcast_to_segment", "remove_tag"}
        for tool in TOOLS:
            if tool["name"] in destructive:
                assert "DESTRUCTIVE" in tool["description"], (
                    f"{tool['name']} should be marked DESTRUCTIVE in its description"
                )

    def test_send_template_message_uses_body_n_naming(self):
        """Tool description must guide the LLM to use body_1, body_2 naming (v2 API)."""
        tool = next(t for t in TOOLS if t["name"] == "send_template_message")
        # The parameter description should mention body_1
        param_prop = tool["input_schema"]["properties"]["parameters"]
        items = param_prop["items"]
        name_desc = items["properties"]["name"]["description"]
        assert "body_1" in name_desc

    def test_no_tool_has_empty_description(self):
        for tool in TOOLS:
            assert len(tool["description"].strip()) > 20, (
                f"Tool {tool['name']} has a suspiciously short description"
            )