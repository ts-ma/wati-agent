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

Supports both Anthropic (Claude) and OpenAI via LLM_PROVIDER env var.
"""

from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv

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


# ---------------------------------------------------------------------------
# Provider adapters
# ---------------------------------------------------------------------------

def _call_anthropic(instruction: str) -> str:
    """Call Claude via the Anthropic SDK. Returns raw LLM text response."""
    import anthropic  # type: ignore

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    response = client.messages.create(
        model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001"),
        max_tokens=2048,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": instruction}],
        tools=[
            {
                "name": t["name"],
                "description": t["description"],
                "input_schema": t["input_schema"],
            }
            for t in TOOLS
        ],
    )

    # If Claude wants to use tools, collect them as a structured plan instead.
    # We ask Claude to return JSON directly (via system prompt), but if it
    # chooses tool_use blocks we extract them and format as our plan JSON.
    tool_uses = [b for b in response.content if b.type == "tool_use"]
    if tool_uses:
        steps = []
        for tu in tool_uses:
            steps.append({
                "tool": tu.name,
                "params": tu.input,
                "description": f"Call {tu.name}",
                "risk": "high" if tu.name in HIGH_RISK_TOOLS else "low",
            })
        return json.dumps({"summary": instruction, "steps": steps})

    # Otherwise expect a text block with JSON
    for block in response.content:
        if hasattr(block, "text"):
            return block.text

    return '{"summary":"","steps":[]}'


def _call_openai(instruction: str) -> str:
    """Call GPT via the OpenAI SDK. Returns raw LLM text response."""
    from openai import OpenAI  # type: ignore

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    # Convert our tool schema to OpenAI function format
    functions = [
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
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
        ],
        tools=functions,
        tool_choice="auto",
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
        EnvironmentError: If required API keys are not set.
    """
    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()

    if provider == "anthropic":
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise EnvironmentError("ANTHROPIC_API_KEY is not set.")
        raw = _call_anthropic(instruction)
    elif provider == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise EnvironmentError("OPENAI_API_KEY is not set.")
        raw = _call_openai(instruction)
    else:
        raise EnvironmentError(f"Unknown LLM_PROVIDER: {provider!r}. Use 'anthropic' or 'openai'.")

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