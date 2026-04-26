"""
Intent planner for the WATI automation agent.

The planner is the only LLM-facing layer. It translates free-text instructions
into a validated ExecutionPlan but never performs API calls itself.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from dotenv import load_dotenv
import httpx

from agent.models import ExecutionPlan, PlanStep, RiskLevel
from agent.tools import TOOLS, get_tool_names

load_dotenv()

HIGH_RISK_TOOLS = {
    "send_broadcast_to_segment",
    "remove_tag",
}

MEDIUM_RISK_TOOLS = {
    "add_contact",
    "update_contact_attributes",
    "add_tag",
    "send_session_message",
    "send_template_message",
    "assign_operator",
    "assign_ticket",
}

LOCAL_PLAN_HINT = (
    "USE_MOCK=true only affects WATI execution. Planning arbitrary instructions "
    "still requires a planner LLM provider such as Gemini or SiliconFlow."
)


def _tool_catalog_text() -> str:
    tool_catalog = [
        {
            "name": tool["name"],
            "description": tool["description"],
            "required_params": tool["input_schema"].get("required", []),
            "properties": list(tool["input_schema"].get("properties", {}).keys()),
        }
        for tool in TOOLS
    ]
    return json.dumps(tool_catalog, indent=2)


SYSTEM_PROMPT = f"""You are a WATI WhatsApp automation planner.

Your job is to bridge the gap between human intent and API execution.
Given a natural-language instruction, return a JSON plan describing which WATI
tools to call, in what order, and how later steps use earlier results.

Available tools:
{_tool_catalog_text()}

Return ONLY a JSON object in this exact shape:
{{
  "summary": "one-line summary",
  "steps": [
    {{
      "id": "stable_step_id",
      "tool": "one_of_the_available_tool_names",
      "params": {{
        "field": "literal value or {{ expression }}"
      }},
      "foreach": "{{ optional expression that resolves to a list }}",
      "continue_on_error": false,
      "description": "plain English explanation",
      "risk": "low | medium | high"
    }}
  ]
}}

Rules:
1. Use only the available tools.
2. Always fetch templates before sending a template message or broadcast.
3. Always fetch contacts or contact info before writing to a contact.
4. Use references when a later step depends on an earlier result:
   - "{{{{ steps.step_id.result }}}}" for a full prior result
   - "{{{{ steps.step_id.result.field }}}}" for a field from a prior result
   - "{{{{ item.field }}}}" inside foreach loops
5. Use "foreach" when one instruction should apply to each contact from a prior step.
6. For fan-out operations over many contacts, set continue_on_error=true.
7. Mark send_broadcast_to_segment and remove_tag as high risk.
8. Mark non-destructive write actions like add_tag, send_template_message,
   send_session_message, add_contact, update_contact_attributes, assign_operator,
   and assign_ticket as medium risk unless there is a clear reason they are low.
9. Use template parameter names body_1, body_2, etc.
10. If information is missing or the request cannot be fulfilled with the
   available tools, do NOT guess. Return plain text starting with
   "MISSING_INFO:" followed by a single clear question.
11. Do not include markdown fences or commentary.
"""

FEW_SHOT_MESSAGES = [
    {
        "role": "user",
        "content": "Find all contacts tagged VIP and send them the renewal_reminder template with their name filled in.",
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "summary": "Fetch VIP contacts and send renewal_reminder to each contact",
                "steps": [
                    {
                        "id": "load_templates",
                        "tool": "get_message_templates",
                        "params": {},
                        "description": "Verify that renewal_reminder exists and inspect its parameters",
                        "risk": "low",
                    },
                    {
                        "id": "load_vip_contacts",
                        "tool": "get_contacts",
                        "params": {"tag": "VIP"},
                        "description": "Fetch contacts tagged VIP",
                        "risk": "low",
                    },
                    {
                        "id": "send_renewal_template",
                        "tool": "send_template_message",
                        "foreach": "{{ steps.load_vip_contacts.result }}",
                        "continue_on_error": True,
                        "params": {
                            "whatsapp_number": "{{ item.wAid }}",
                            "template_name": "renewal_reminder",
                            "broadcast_name": "vip_renewal_batch",
                            "parameters": [{"name": "body_1", "value": "{{ item.fullName }}"}],
                        },
                        "description": "Send renewal_reminder to each VIP contact using the contact name",
                        "risk": "medium",
                    },
                ],
            }
        ),
    },
    {
        "role": "user",
        "content": "Escalate 6281234567890 to Support and tag the contact as escalated.",
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "summary": "Escalate contact 6281234567890 to Support and tag as escalated",
                "steps": [
                    {
                        "id": "lookup_contact",
                        "tool": "get_contact_info",
                        "params": {"whatsapp_number": "6281234567890"},
                        "description": "Fetch the contact to verify the number exists",
                        "risk": "low",
                    },
                    {
                        "id": "assign_support_ticket",
                        "tool": "assign_ticket",
                        "params": {
                            "whatsapp_number": "{{ steps.lookup_contact.result.wAid }}",
                            "team_name": "Support",
                        },
                        "description": "Assign the conversation to the Support team",
                        "risk": "medium",
                    },
                    {
                        "id": "tag_escalated",
                        "tool": "add_tag",
                        "params": {
                            "whatsapp_number": "{{ steps.lookup_contact.result.wAid }}",
                            "tag": "escalated",
                        },
                        "description": "Tag the same contact as escalated",
                        "risk": "medium",
                    },
                ],
            }
        ),
    },
    {
        "role": "user",
        "content": "Send the flash_sale template to the Jakarta contacts segment.",
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "summary": "Send flash_sale broadcast to the Jakarta contacts segment",
                "steps": [
                    {
                        "id": "load_templates",
                        "tool": "get_message_templates",
                        "params": {},
                        "description": "Verify that the flash_sale template exists",
                        "risk": "low",
                    },
                    {
                        "id": "broadcast_flash_sale",
                        "tool": "send_broadcast_to_segment",
                        "params": {
                            "template_name": "flash_sale",
                            "broadcast_name": "flash_sale_jakarta_april",
                            "segment_name": "jakarta_contacts",
                        },
                        "description": "Broadcast flash_sale to the Jakarta segment",
                        "risk": "high",
                    },
                ],
            }
        ),
    },
]


class MissingInfoError(Exception):
    """Raised when the planner needs a follow-up answer from the user."""

    def __init__(self, question: str) -> None:
        super().__init__(question)
        self.question = question


def _call_siliconflow(instruction: str) -> str:
    base_url = os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.com/v1").rstrip("/")
    timeout = float(os.getenv("SILICONFLOW_TIMEOUT_SECONDS", "30"))
    payload = {
        "model": os.getenv("SILICONFLOW_MODEL", "Qwen/Qwen2.5-72B-Instruct"),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            *FEW_SHOT_MESSAGES,
            {"role": "user", "content": instruction},
        ],
        "temperature": 0,
        "max_tokens": 2048,
    }
    headers = {
        "Authorization": f"Bearer {os.environ['SILICONFLOW_API_KEY']}",
        "Content-Type": "application/json",
    }

    with httpx.Client(timeout=timeout) as client:
        response = client.post(
            f"{base_url}/chat/completions",
            headers=headers,
            json=payload,
        )
        response.raise_for_status()

    data = response.json()
    return data["choices"][0]["message"].get("content") or '{"summary":"","steps":[]}'


def _gemini_model_path(model: str) -> str:
    return model if model.startswith("models/") else f"models/{model}"


def _call_gemini(instruction: str) -> str:
    base_url = os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
    timeout = float(os.getenv("GEMINI_TIMEOUT_SECONDS", "30"))
    model = _gemini_model_path(os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite"))
    payload = {
        "systemInstruction": {
            "parts": [{"text": SYSTEM_PROMPT}],
        },
        "contents": [
            *[
                {
                    "role": "model" if message["role"] == "assistant" else "user",
                    "parts": [{"text": message["content"]}],
                }
                for message in FEW_SHOT_MESSAGES
            ],
            {
                "role": "user",
                "parts": [{"text": instruction}],
            },
        ],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 2048,
        },
    }
    headers = {
        "x-goog-api-key": os.environ["GEMINI_API_KEY"],
        "Content-Type": "application/json",
    }

    with httpx.Client(timeout=timeout) as client:
        response = client.post(
            f"{base_url}/{model}:generateContent",
            headers=headers,
            json=payload,
        )
        response.raise_for_status()

    data = response.json()
    candidates = data.get("candidates", [])
    if not candidates:
        return '{"summary":"","steps":[]}'

    parts = candidates[0].get("content", {}).get("parts", [])
    text_parts = [part.get("text", "") for part in parts if part.get("text")]
    return "\n".join(text_parts).strip() or '{"summary":"","steps":[]}'


def _planner_provider() -> str:
    provider = os.getenv("PLANNER_PROVIDER")
    if provider:
        return provider.strip().lower()

    if os.getenv("GEMINI_API_KEY"):
        return "gemini"

    return "siliconflow"


def _require_planner_credentials(provider: str) -> None:
    if provider == "gemini":
        if not os.getenv("GEMINI_API_KEY"):
            raise EnvironmentError(f"GEMINI_API_KEY is not set. {LOCAL_PLAN_HINT}")
        return

    if provider == "siliconflow":
        if not os.getenv("SILICONFLOW_API_KEY"):
            raise EnvironmentError(f"SILICONFLOW_API_KEY is not set. {LOCAL_PLAN_HINT}")
        return

    raise EnvironmentError(
        "Unsupported PLANNER_PROVIDER. Use 'gemini' or 'siliconflow'."
    )


def _call_planner_provider(provider: str, instruction: str) -> str:
    if provider == "gemini":
        return _call_gemini(instruction)
    if provider == "siliconflow":
        return _call_siliconflow(instruction)
    raise EnvironmentError("Unsupported PLANNER_PROVIDER. Use 'gemini' or 'siliconflow'.")


def _slugify_step_id(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", value).strip("_").lower()
    return slug or "step"


def _unique_step_id(base: str, seen: set[str]) -> str:
    candidate = _slugify_step_id(base)
    if candidate not in seen:
        seen.add(candidate)
        return candidate

    suffix = 2
    while f"{candidate}_{suffix}" in seen:
        suffix += 1
    candidate = f"{candidate}_{suffix}"
    seen.add(candidate)
    return candidate


def _build_mock_plan(instruction: str) -> dict[str, Any] | None:
    normalized = " ".join(instruction.lower().split())

    if (
        "tagged vip" in normalized
        and "renewal_reminder" in normalized
        and ("their name filled in" in normalized or "name filled in" in normalized)
    ):
        return {
            "summary": "Fetch VIP contacts and send renewal_reminder to each contact",
            "steps": [
                {
                    "id": "load_templates",
                    "tool": "get_message_templates",
                    "params": {},
                    "description": "Verify that renewal_reminder exists and inspect its parameters",
                    "risk": "low",
                },
                {
                    "id": "load_vip_contacts",
                    "tool": "get_contacts",
                    "params": {"tag": "VIP"},
                    "description": "Fetch contacts tagged VIP",
                    "risk": "low",
                },
                {
                    "id": "send_renewal_template",
                    "tool": "send_template_message",
                    "foreach": "{{ steps.load_vip_contacts.result }}",
                    "continue_on_error": True,
                    "params": {
                        "whatsapp_number": "{{ item.wAid }}",
                        "template_name": "renewal_reminder",
                        "broadcast_name": "vip_renewal_batch",
                        "parameters": [
                            {"name": "body_1", "value": "{{ item.fullName }}"},
                        ],
                    },
                    "description": "Send renewal_reminder to each VIP contact using the contact name",
                    "risk": "medium",
                },
            ],
        }

    number_match = re.search(r"\b(\d{8,16})\b", normalized)
    if (
        number_match
        and "support" in normalized
        and "escalat" in normalized
        and ("tag" in normalized or "escalated" in normalized)
    ):
        number = number_match.group(1)
        return {
            "summary": f"Escalate contact {number} to Support and tag as escalated",
            "steps": [
                {
                    "id": "lookup_contact",
                    "tool": "get_contact_info",
                    "params": {"whatsapp_number": number},
                    "description": "Fetch the contact to verify the number exists",
                    "risk": "low",
                },
                {
                    "id": "assign_support_ticket",
                    "tool": "assign_ticket",
                    "params": {
                        "whatsapp_number": "{{ steps.lookup_contact.result.wAid }}",
                        "team_name": "Support",
                    },
                    "description": "Assign the conversation to the Support team",
                    "risk": "medium",
                },
                {
                    "id": "tag_escalated",
                    "tool": "add_tag",
                    "params": {
                        "whatsapp_number": "{{ steps.lookup_contact.result.wAid }}",
                        "tag": "escalated",
                    },
                    "description": "Tag the same contact as escalated",
                    "risk": "medium",
                },
            ],
        }

    if "flash_sale" in normalized and "jakarta" in normalized:
        return {
            "summary": "Send flash_sale broadcast to the Jakarta contacts segment",
            "steps": [
                {
                    "id": "load_templates",
                    "tool": "get_message_templates",
                    "params": {},
                    "description": "Verify that the flash_sale template exists",
                    "risk": "low",
                },
                {
                    "id": "broadcast_flash_sale",
                    "tool": "send_broadcast_to_segment",
                    "params": {
                        "template_name": "flash_sale",
                        "broadcast_name": "flash_sale_jakarta_april",
                        "segment_name": "jakarta_contacts",
                    },
                    "description": "Broadcast flash_sale to the Jakarta segment",
                    "risk": "high",
                },
            ],
        }

    return None


def _parse_plan(raw: str) -> ExecutionPlan:
    raw = raw.strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        raw = "\n".join(line for line in lines if not line.startswith("```")).strip()

    if raw.startswith("MISSING_INFO:"):
        raise MissingInfoError(raw[len("MISSING_INFO:") :].strip())

    try:
        data: dict[str, Any] = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Planner returned invalid JSON: {exc}\n\nRaw output:\n{raw}") from exc

    valid_tools = set(get_tool_names())
    seen_ids: set[str] = set()
    steps: list[PlanStep] = []

    for index, raw_step in enumerate(data.get("steps", []), start=1):
        tool = raw_step.get("tool", "")
        if tool not in valid_tools:
            raise ValueError(f"Step {index}: unknown tool '{tool}'")

        step_id = raw_step.get("id") or raw_step.get("name") or f"{tool}_{index}"
        step_id = _unique_step_id(step_id, seen_ids)

        raw_risk = raw_step.get("risk", "low")
        if tool in HIGH_RISK_TOOLS:
            risk = RiskLevel.HIGH
        elif tool in MEDIUM_RISK_TOOLS:
            risk = RiskLevel.MEDIUM if raw_risk == "low" else RiskLevel(raw_risk)
        else:
            risk = RiskLevel(raw_risk)

        steps.append(
            PlanStep(
                id=step_id,
                tool=tool,
                params=raw_step.get("params", {}),
                foreach=raw_step.get("foreach"),
                continue_on_error=bool(raw_step.get("continue_on_error", False)),
                description=raw_step.get("description", f"Call {tool}"),
                risk=risk,
            )
        )

    if not steps:
        raise ValueError("Planner returned an empty plan. Try rephrasing your instruction.")

    return ExecutionPlan(summary=data.get("summary", ""), steps=steps)


def plan(instruction: str) -> ExecutionPlan:
    use_mock = os.getenv("USE_MOCK", "true").lower() == "true"
    if use_mock:
        mock_plan = _build_mock_plan(instruction)
        if mock_plan is not None:
            return plan_from_dict(mock_plan)

    provider = _planner_provider()
    _require_planner_credentials(provider)

    raw = _call_planner_provider(provider, instruction)
    return _parse_plan(raw)


def plan_from_dict(data: dict[str, Any]) -> ExecutionPlan:
    return _parse_plan(json.dumps(data))
