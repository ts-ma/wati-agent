"""
Intent Planner — the LLM reasoning layer.

Responsibilities:
- Receive a natural-language instruction from the user
- Use LLM function calling to produce an ordered list of WATI API steps
- Detect missing parameters and ask the user before proceeding (§2D: parameter validation)
- Mark high-risk steps (destructive or bulk) so the executor can gate them
- Return a validated ExecutionPlan — never raw LLM text

Architecture note:
  This module contains ONLY LLM reasoning logic.
  No HTTP calls to WATI happen here — that is the executor's job.
  The boundary is clean: planner → ExecutionPlan → executor.

Uses SiliconFlow's OpenAI-compatible chat completions API for planning.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from agent.models import ExecutionPlan, PlanStep, RiskLevel
from agent.tools import TOOLS, get_tool_names

load_dotenv()

# ---------------------------------------------------------------------------
# Destructive / high-risk tools — executor will gate these with confirmation
# ---------------------------------------------------------------------------
HIGH_RISK_TOOLS = {
    "send_broadcast_to_segment",  # bulk send to many contacts
    "remove_tag",                 # destructive tag removal
}

# ---------------------------------------------------------------------------
# System prompt — tells the LLM its role and hard rules
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a WATI WhatsApp automation agent assistant.

Your job is to translate a user's natural-language instruction into an ordered
sequence of WATI API calls using the tools available to you.

Rules you must follow:
1. Always call get_message_templates before send_template_message or
   send_broadcast_to_segment — you need to confirm the template exists and
   know its parameter names.
2. Always call get_contacts (with a tag or filter) or get_contact_info before
   any write action on contacts — you need the whatsapp_number.
3. If the user's instruction is missing information you need (e.g. they said
   "send a message" but didn't say which template), do NOT guess.
   Instead, respond with a plain text message starting with "MISSING_INFO:"
   followed by a clear question for the user.
4. Mark send_broadcast_to_segment and remove_tag as high-risk — the executor
   will ask for user confirmation before running them.
5. Use body_1, body_2, … for template parameter names (never "1" or "2").
6. Your final answer must be ONLY a JSON object in this exact shape:
   {
     "summary": "one-line plain English summary of what the plan does",
     "steps": [
       {
         "tool": "<tool_name>",
         "params": { ... },
         "description": "plain English — what this step does and why",
         "risk": "low" | "high"
       }
     ]
   }
   Do not include any text before or after the JSON.
"""

LOCAL_PLAN_HINT = (
    "USE_MOCK=true only affects WATI execution. Planner still uses SiliconFlow unless "
    "the instruction matches a built-in mock scenario."
)


# ---------------------------------------------------------------------------
# SiliconFlow adapter
# ---------------------------------------------------------------------------

def _call_siliconflow(instruction: str) -> str:
    """
    Call SiliconFlow via its OpenAI-compatible chat completions API.

    Official docs:
    - Chat Completions: https://docs.siliconflow.com/en/api-reference/chat-completions/chat-completions
    - Function Calling: https://docs.siliconflow.com/en/userguide/guides/function-calling
    """
    client = OpenAI(
        api_key=os.environ["SILICONFLOW_API_KEY"],
        base_url=os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.com/v1"),
        timeout=float(os.getenv("SILICONFLOW_TIMEOUT_SECONDS", "30")),
    )

    tools = [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in TOOLS
    ]

    response = client.chat.completions.create(
        model=os.getenv("SILICONFLOW_MODEL", "Qwen/Qwen2.5-72B-Instruct"),
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
        ],
        tools=tools,
        tool_choice="auto",
        max_tokens=2048,
    )

    msg = response.choices[0].message

    # If the model used tool_calls, extract them as a plan
    if msg.tool_calls:
        steps = []
        for tc in msg.tool_calls:
            fn = tc.function
            steps.append({
                "tool": fn.name,
                "params": json.loads(fn.arguments),
                "description": f"Call {fn.name}",
                "risk": "high" if fn.name in HIGH_RISK_TOOLS else "low",
            })
        return json.dumps({"summary": instruction, "steps": steps})

    return msg.content or '{"summary":"","steps":[]}'


def _build_mock_plan(instruction: str) -> dict[str, Any] | None:
    """
    Return a built-in plan for the seeded mock scenarios used in README/tests.

    This keeps mock/demo flows usable even when the SiliconFlow planner is
    unavailable. The fallback is intentionally narrow rather than pretending
    to understand arbitrary instructions offline.
    """
    normalized = " ".join(instruction.lower().split())

    if (
        "tagged vip" in normalized
        and "renewal_reminder" in normalized
        and ("their name filled in" in normalized or "name filled in" in normalized)
    ):
        return {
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

    number_match = re.search(r"\b(\d{8,16})\b", normalized)
    if (
        number_match
        and "support" in normalized
        and "escalat" in normalized
        and ("tag" in normalized or "escalated" in normalized)
    ):
        number = number_match.group(1)
        return {
            "summary": f"Assign {number} conversation to Support team and tag as escalated",
            "steps": [
                {
                    "tool": "get_contact_info",
                    "params": {"whatsapp_number": number},
                    "description": "Look up contact details to confirm the number exists",
                    "risk": "low",
                },
                {
                    "tool": "assign_ticket",
                    "params": {"whatsapp_number": number, "team_name": "Support"},
                    "description": "Assign conversation to Support team",
                    "risk": "low",
                },
                {
                    "tool": "add_tag",
                    "params": {"whatsapp_number": number, "tag": "escalated"},
                    "description": "Add escalated tag to the contact",
                    "risk": "low",
                },
            ],
        }

    if "flash_sale" in normalized and "jakarta" in normalized:
        return {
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

    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class MissingInfoError(Exception):
    """
    Raised when the LLM determines the instruction is underspecified.
    `.question` contains the follow-up question to show the user.
    """
    def __init__(self, question: str) -> None:
        super().__init__(question)
        self.question = question


def _parse_plan(raw: str) -> ExecutionPlan:
    """
    Parse the LLM's raw text response into a validated ExecutionPlan.

    Raises MissingInfoError if the LLM flagged missing information.
    Raises ValueError if the JSON is malformed or contains unknown tools.
    """
    raw = raw.strip()

    # Strip markdown code fences if the LLM wrapped the JSON
    if raw.startswith("```"):
        lines = raw.splitlines()
        raw = "\n".join(
            line for line in lines
            if not line.startswith("```")
        ).strip()

    # Check for missing-info signal
    if raw.startswith("MISSING_INFO:"):
        raise MissingInfoError(raw[len("MISSING_INFO:"):].strip())

    try:
        data: dict[str, Any] = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Planner returned invalid JSON: {e}\n\nRaw output:\n{raw}") from e

    valid_tools = set(get_tool_names())
    steps: list[PlanStep] = []

    for i, s in enumerate(data.get("steps", [])):
        tool = s.get("tool", "")
        if tool not in valid_tools:
            raise ValueError(f"Step {i}: unknown tool '{tool}'")

        # Enforce risk level — override LLM if it forgot to mark a risky tool
        risk = RiskLevel.HIGH if tool in HIGH_RISK_TOOLS else RiskLevel(s.get("risk", "low"))

        steps.append(PlanStep(
            tool=tool,
            params=s.get("params", {}),
            description=s.get("description", f"Call {tool}"),
            risk=risk,
        ))

    if not steps:
        raise ValueError("Planner returned an empty plan. Try rephrasing your instruction.")

    return ExecutionPlan(
        summary=data.get("summary", ""),
        steps=steps,
    )


def plan(instruction: str) -> ExecutionPlan:
    """
    Translate a natural-language instruction into an ExecutionPlan.

    Args:
        instruction: Free-text user instruction.

    Returns:
        ExecutionPlan with ordered, validated steps.

    Raises:
        MissingInfoError: If the LLM needs more information from the user.
        ValueError: If the LLM output cannot be parsed into a valid plan.
        EnvironmentError: If the SiliconFlow API key is not set.
    """
    use_mock = os.getenv("USE_MOCK", "true").lower() == "true"
    if use_mock:
        mock_plan = _build_mock_plan(instruction)
        if mock_plan is not None:
            return plan_from_dict(mock_plan)

    if not os.getenv("SILICONFLOW_API_KEY"):
        raise EnvironmentError(
            "SILICONFLOW_API_KEY is not set. "
            f"{LOCAL_PLAN_HINT}"
        )

    raw = _call_siliconflow(instruction)
    return _parse_plan(raw)


# ---------------------------------------------------------------------------
# Plan parsing without LLM — for testing
# ---------------------------------------------------------------------------

def plan_from_dict(data: dict[str, Any]) -> ExecutionPlan:
    """
    Build an ExecutionPlan directly from a dict (no LLM call).
    Used in tests to validate _parse_plan logic without API keys.
    """
    return _parse_plan(json.dumps(data))
