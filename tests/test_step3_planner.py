"""
Tests for Step 3 — Planner (parsing and validation layer).

These tests exercise _parse_plan / plan_from_dict directly.
No LLM API key is needed — we feed the parser the JSON a real LLM would return.

Run with:
    pytest tests/test_step3_planner.py -v
"""

from __future__ import annotations

import json
import pytest

from agent.models import RiskLevel, ExecutionPlan
from agent.planner import MissingInfoError, plan, plan_from_dict, _parse_plan, HIGH_RISK_TOOLS


# ---------------------------------------------------------------------------
# Helpers — pre-built plan dicts mirroring what the LLM would return
# for each of the three §2A example instructions
# ---------------------------------------------------------------------------

PLAN_VIP_RENEWAL = {
    "summary": "Fetch VIP contacts and send renewal_reminder template to each",
    "steps": [
        {
            "tool": "get_message_templates",
            "params": {},
            "description": "Verify renewal_reminder template exists and get its parameters",
            "risk": "low",
        },
        {
            "tool": "get_contacts",
            "params": {"tag": "VIP"},
            "description": "Fetch all contacts tagged VIP",
            "risk": "low",
        },
        {
            "tool": "send_template_message",
            "params": {
                "whatsapp_number": "6281111111111",
                "template_name": "renewal_reminder",
                "broadcast_name": "vip_renewal_april",
                "parameters": [{"name": "body_1", "value": "Andi"}],
            },
            "description": "Send renewal_reminder to Andi Santoso with name filled in",
            "risk": "low",
        },
    ],
}

PLAN_ESCALATE = {
    "summary": "Assign 6281234567890 conversation to Support team and tag as escalated",
    "steps": [
        {
            "tool": "get_contact_info",
            "params": {"whatsapp_number": "6281234567890"},
            "description": "Look up contact details to confirm the number exists",
            "risk": "low",
        },
        {
            "tool": "assign_ticket",
            "params": {"whatsapp_number": "6281234567890", "team_name": "Support"},
            "description": "Assign conversation to Support team",
            "risk": "low",
        },
        {
            "tool": "add_tag",
            "params": {"whatsapp_number": "6281234567890", "tag": "escalated"},
            "description": "Add escalated tag to the contact",
            "risk": "low",
        },
    ],
}

PLAN_BROADCAST = {
    "summary": "Send flash_sale broadcast to Jakarta contacts segment",
    "steps": [
        {
            "tool": "get_message_templates",
            "params": {},
            "description": "Confirm flash_sale template is approved",
            "risk": "low",
        },
        {
            "tool": "send_broadcast_to_segment",
            "params": {
                "template_name": "flash_sale",
                "broadcast_name": "flash_sale_jakarta_april",
                "segment_name": "jakarta_contacts",
            },
            "description": "Broadcast flash_sale to jakarta_contacts segment",
            "risk": "high",
        },
    ],
}


# ===========================================================================
# Happy-path: all three §2A example instructions parse correctly
# ===========================================================================

class TestPlanParsing:

    def test_vip_renewal_plan_parses(self):
        ep = plan_from_dict(PLAN_VIP_RENEWAL)
        assert isinstance(ep, ExecutionPlan)
        assert len(ep.steps) == 3
        assert ep.steps[0].tool == "get_message_templates"
        assert ep.steps[1].tool == "get_contacts"
        assert ep.steps[1].params["tag"] == "VIP"
        assert ep.steps[2].tool == "send_template_message"

    def test_escalate_plan_parses(self):
        ep = plan_from_dict(PLAN_ESCALATE)
        assert len(ep.steps) == 3
        assert ep.steps[0].tool == "get_contact_info"
        assert ep.steps[0].params["whatsapp_number"] == "6281234567890"
        assert ep.steps[1].tool == "assign_ticket"
        assert ep.steps[2].tool == "add_tag"
        assert ep.steps[2].params["tag"] == "escalated"

    def test_broadcast_plan_parses(self):
        ep = plan_from_dict(PLAN_BROADCAST)
        assert len(ep.steps) == 2
        assert ep.steps[1].tool == "send_broadcast_to_segment"
        assert ep.steps[1].params["segment_name"] == "jakarta_contacts"

    def test_plan_summary_is_preserved(self):
        ep = plan_from_dict(PLAN_VIP_RENEWAL)
        assert "VIP" in ep.summary or "renewal" in ep.summary.lower()


# ===========================================================================
# Risk level enforcement
# ===========================================================================

class TestRiskLevels:

    def test_broadcast_step_is_high_risk(self):
        """send_broadcast_to_segment must be HIGH risk regardless of LLM output."""
        ep = plan_from_dict(PLAN_BROADCAST)
        broadcast_step = next(s for s in ep.steps if s.tool == "send_broadcast_to_segment")
        assert broadcast_step.risk == RiskLevel.HIGH

    def test_remove_tag_is_high_risk(self):
        """remove_tag must be forced HIGH even if LLM says 'low'."""
        plan_data = {
            "summary": "Remove VIP tag from contact",
            "steps": [
                {
                    "tool": "remove_tag",
                    "params": {"whatsapp_number": "628111", "tag_name": "VIP"},
                    "description": "Remove VIP tag",
                    "risk": "low",   # LLM got it wrong — we must override
                }
            ],
        }
        ep = plan_from_dict(plan_data)
        assert ep.steps[0].risk == RiskLevel.HIGH

    def test_read_only_steps_are_low_risk(self):
        ep = plan_from_dict(PLAN_VIP_RENEWAL)
        for step in ep.steps:
            if step.tool not in HIGH_RISK_TOOLS:
                assert step.risk == RiskLevel.LOW

    def test_high_risk_tools_set_is_correct(self):
        assert "send_broadcast_to_segment" in HIGH_RISK_TOOLS
        assert "remove_tag" in HIGH_RISK_TOOLS
        # Non-destructive tools must NOT be in the set
        assert "get_contacts" not in HIGH_RISK_TOOLS
        assert "send_template_message" not in HIGH_RISK_TOOLS


# ===========================================================================
# Parameter validation — template uses body_N naming
# ===========================================================================

class TestTemplateParameterNaming:

    def test_body_1_naming_accepted(self):
        """Parameters named body_1 must pass through cleanly."""
        ep = plan_from_dict(PLAN_VIP_RENEWAL)
        send_step = next(s for s in ep.steps if s.tool == "send_template_message")
        params = send_step.params["parameters"]
        names = [p["name"] for p in params]
        assert "body_1" in names

    def test_plan_with_multiple_body_params(self):
        plan_data = {
            "summary": "Send welcome message",
            "steps": [
                {
                    "tool": "send_template_message",
                    "params": {
                        "whatsapp_number": "6281111111111",
                        "template_name": "welcome_message",
                        "broadcast_name": "welcome_batch",
                        "parameters": [
                            {"name": "body_1", "value": "Andi"},
                            {"name": "body_2", "value": "Gold Plan"},
                        ],
                    },
                    "description": "Send welcome with name and plan tier",
                    "risk": "low",
                }
            ],
        }
        ep = plan_from_dict(plan_data)
        params = ep.steps[0].params["parameters"]
        assert len(params) == 2
        assert params[0]["name"] == "body_1"
        assert params[1]["name"] == "body_2"


# ===========================================================================
# MissingInfoError — LLM signals incomplete instruction
# ===========================================================================

class TestMissingInfoError:

    def test_missing_info_raised_on_signal(self):
        """If the LLM returns MISSING_INFO: <question>, MissingInfoError must be raised."""
        raw = "MISSING_INFO: Which template would you like to use?"
        with pytest.raises(MissingInfoError) as exc_info:
            _parse_plan(raw)
        assert "template" in exc_info.value.question.lower()

    def test_missing_info_preserves_question(self):
        question = "What tag should I filter contacts by?"
        raw = f"MISSING_INFO: {question}"
        with pytest.raises(MissingInfoError) as exc_info:
            _parse_plan(raw)
        assert exc_info.value.question == question


# ===========================================================================
# Validation — malformed or invalid LLM output
# ===========================================================================

class TestPlanValidation:

    def test_unknown_tool_raises(self):
        plan_data = {
            "summary": "Bad plan",
            "steps": [{"tool": "delete_all_contacts", "params": {}, "description": "oops", "risk": "low"}],
        }
        with pytest.raises(ValueError, match="unknown tool"):
            plan_from_dict(plan_data)

    def test_empty_steps_raises(self):
        with pytest.raises(ValueError, match="empty plan"):
            plan_from_dict({"summary": "nothing", "steps": []})

    def test_invalid_json_raises(self):
        with pytest.raises(ValueError, match="invalid JSON"):
            _parse_plan("this is not json at all")

    def test_markdown_fenced_json_is_parsed(self):
        """LLMs sometimes wrap JSON in ```json ... ``` — we must strip it."""
        data = json.dumps(PLAN_ESCALATE)
        fenced = f"```json\n{data}\n```"
        ep = _parse_plan(fenced)
        assert len(ep.steps) == 3

    def test_plain_fenced_json_is_parsed(self):
        data = json.dumps(PLAN_ESCALATE)
        fenced = f"```\n{data}\n```"
        ep = _parse_plan(fenced)
        assert len(ep.steps) == 3

    def test_step_description_is_preserved(self):
        ep = plan_from_dict(PLAN_ESCALATE)
        assert "Support" in ep.steps[1].description or "assign" in ep.steps[1].description.lower()

    def test_all_steps_have_tool_and_description(self):
        for plan_data in [PLAN_VIP_RENEWAL, PLAN_ESCALATE, PLAN_BROADCAST]:
            ep = plan_from_dict(plan_data)
            for step in ep.steps:
                assert step.tool, "step.tool must not be empty"
                assert step.description, "step.description must not be empty"


class TestMockPlannerFallback:

    def test_mock_planner_handles_vip_renewal_without_api_key(self, monkeypatch):
        monkeypatch.setenv("USE_MOCK", "true")
        monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)

        ep = plan(
            "Find all contacts tagged VIP and send them the renewal_reminder template with their name filled in."
        )

        assert ep.summary.startswith("Fetch VIP contacts")
        assert [step.tool for step in ep.steps] == [
            "get_message_templates",
            "get_contacts",
            "send_template_message",
        ]

    def test_mock_planner_handles_escalation_without_api_key(self, monkeypatch):
        monkeypatch.setenv("USE_MOCK", "true")
        monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)

        ep = plan("Escalate 6281234567890 to Support and tag the contact as escalated.")

        assert [step.tool for step in ep.steps] == [
            "get_contact_info",
            "assign_ticket",
            "add_tag",
        ]

    def test_mock_planner_still_requires_api_key_for_unknown_instruction(self, monkeypatch):
        monkeypatch.setenv("USE_MOCK", "true")
        monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)

        with pytest.raises(EnvironmentError, match="SILICONFLOW_API_KEY is not set"):
            plan("Create a brand new contact for Alice in Singapore.")
