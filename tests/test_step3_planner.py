from __future__ import annotations

import json

import pytest

from agent.models import ExecutionPlan, RiskLevel
from agent.planner import (
    HIGH_RISK_TOOLS,
    MissingInfoError,
    _parse_plan,
    _planner_provider,
    plan,
    plan_from_dict,
)


PLAN_VIP_RENEWAL = {
    "summary": "Fetch VIP contacts and send renewal_reminder to each contact",
    "steps": [
        {
            "id": "load_templates",
            "tool": "get_message_templates",
            "params": {},
            "description": "Verify the renewal template exists",
            "risk": "low",
        },
        {
            "id": "load_vip_contacts",
            "tool": "get_contacts",
            "params": {"tag": "VIP"},
            "description": "Fetch VIP contacts",
            "risk": "low",
        },
        {
            "id": "send_renewal",
            "tool": "send_template_message",
            "foreach": "{{ steps.load_vip_contacts.result }}",
            "continue_on_error": True,
            "params": {
                "whatsapp_number": "{{ item.wAid }}",
                "template_name": "renewal_reminder",
                "broadcast_name": "vip_renewal_batch",
                "parameters": [{"name": "body_1", "value": "{{ item.fullName }}"}],
            },
            "description": "Send the renewal template to each VIP contact",
            "risk": "low",
        },
    ],
}


class TestPlanParsing:
    def test_stateful_plan_parses(self):
        ep = plan_from_dict(PLAN_VIP_RENEWAL)
        assert isinstance(ep, ExecutionPlan)
        assert len(ep.steps) == 3
        assert ep.steps[2].id == "send_renewal"
        assert ep.steps[2].foreach == "{{ steps.load_vip_contacts.result }}"
        assert ep.steps[2].continue_on_error is True
        assert ep.steps[2].params["whatsapp_number"] == "{{ item.wAid }}"

    def test_legacy_plan_without_ids_gets_auto_ids(self):
        ep = plan_from_dict(
            {
                "summary": "Legacy plan",
                "steps": [
                    {"tool": "get_contacts", "params": {"tag": "VIP"}, "description": "Fetch VIP", "risk": "low"},
                    {"tool": "get_contacts", "params": {"tag": "newsletter"}, "description": "Fetch newsletter", "risk": "low"},
                ],
            }
        )
        assert ep.steps[0].id
        assert ep.steps[1].id
        assert ep.steps[0].id != ep.steps[1].id

    def test_markdown_fenced_json_is_parsed(self):
        data = json.dumps(PLAN_VIP_RENEWAL)
        ep = _parse_plan(f"```json\n{data}\n```")
        assert ep.steps[0].tool == "get_message_templates"


class TestRiskLevels:
    def test_high_risk_tools_are_overridden(self):
        ep = plan_from_dict(
            {
                "summary": "Broadcast",
                "steps": [
                    {
                        "id": "broadcast",
                        "tool": "send_broadcast_to_segment",
                        "params": {
                            "template_name": "flash_sale",
                            "broadcast_name": "batch",
                            "segment_name": "jakarta_contacts",
                        },
                        "description": "Broadcast a template",
                        "risk": "low",
                    }
                ],
            }
        )
        assert ep.steps[0].risk == RiskLevel.HIGH

    def test_high_risk_set_contains_expected_tools(self):
        assert "send_broadcast_to_segment" in HIGH_RISK_TOOLS
        assert "remove_tag" in HIGH_RISK_TOOLS


class TestMissingInfo:
    def test_missing_info_raised(self):
        with pytest.raises(MissingInfoError):
            _parse_plan("MISSING_INFO: Which template should I use?")


class TestValidation:
    def test_unknown_tool_raises(self):
        with pytest.raises(ValueError, match="unknown tool"):
            plan_from_dict(
                {
                    "summary": "Bad plan",
                    "steps": [
                        {
                            "tool": "delete_everything",
                            "params": {},
                            "description": "Oops",
                            "risk": "low",
                        }
                    ],
                }
            )

    def test_invalid_json_raises(self):
        with pytest.raises(ValueError, match="invalid JSON"):
            _parse_plan("not json")

    def test_empty_plan_raises(self):
        with pytest.raises(ValueError, match="empty plan"):
            plan_from_dict({"summary": "Nothing", "steps": []})


class TestMockPlannerFallback:
    def test_mock_fallback_returns_stateful_plan(self, monkeypatch):
        monkeypatch.setenv("USE_MOCK", "true")
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)

        ep = plan(
            "Find all contacts tagged VIP and send them the renewal_reminder template with their name filled in."
        )

        assert [step.tool for step in ep.steps] == [
            "get_message_templates",
            "get_contacts",
            "send_template_message",
        ]
        assert ep.steps[2].foreach == "{{ steps.load_vip_contacts.result }}"
        assert ep.steps[2].risk == RiskLevel.MEDIUM

    def test_arbitrary_instruction_without_api_key_still_errors(self, monkeypatch):
        monkeypatch.setenv("USE_MOCK", "true")
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)

        with pytest.raises(EnvironmentError, match="planner LLM provider|GEMINI_API_KEY is not set"):
            plan("Create a new contact named Alice in Singapore and then tag them as lead.")


class TestPlannerProviderSelection:
    def test_defaults_to_gemini_when_key_exists(self, monkeypatch):
        monkeypatch.delenv("PLANNER_PROVIDER", raising=False)
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
        monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)

        assert _planner_provider() == "gemini"

    def test_respects_explicit_provider(self, monkeypatch):
        monkeypatch.setenv("PLANNER_PROVIDER", "siliconflow")
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")

        assert _planner_provider() == "siliconflow"
