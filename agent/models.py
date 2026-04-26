"""
Core data models for the WATI agent.

Everything the planner produces and the executor consumes is typed here.
Keeping models in one place makes the LLM→execution boundary explicit.
"""

from __future__ import annotations

from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# WATI domain models (what the API returns)
# ---------------------------------------------------------------------------

class Contact(BaseModel):
    """A WATI contact."""
    whatsapp_number: str
    name: str = ""
    tags: list[str] = Field(default_factory=list)
    custom_params: dict[str, str] = Field(default_factory=dict)


class Template(BaseModel):
    """A WATI message template."""
    name: str
    # Body parameters expected by this template, e.g. ["body_1", "body_2"]
    # We normalise both v1 ("1") and v2 ("body_1") naming to "body_N" internally.
    parameters: list[str] = Field(default_factory=list)
    status: str = "APPROVED"


class Operator(BaseModel):
    """A WATI operator / agent."""
    name: str
    email: str


# ---------------------------------------------------------------------------
# Execution plan models (what the planner produces)
# ---------------------------------------------------------------------------

class RiskLevel(str, Enum):
    LOW = "low"        # read-only or single-contact write
    MEDIUM = "medium"  # non-destructive write to one/few targets
    HIGH = "high"      # destructive or bulk (>100 contacts)


class PlanStep(BaseModel):
    """
    One concrete action the executor will carry out.

    `tool`       — matches a method name on WatiClient
    `params`     — keyword arguments passed to that method
    `description`— human-readable explanation shown in dry-run / explain-plan
    `risk`       — HIGH steps require user confirmation before execution
    """
    id: str = ""
    tool: str
    params: dict[str, Any] = Field(default_factory=dict)
    foreach: str | None = None
    continue_on_error: bool = False
    description: str
    risk: RiskLevel = RiskLevel.LOW


class ExecutionPlan(BaseModel):
    """Ordered list of steps produced by the planner."""
    steps: list[PlanStep]
    summary: str  # One-line summary shown to the user before execution


# ---------------------------------------------------------------------------
# Execution result models (what the executor produces)
# ---------------------------------------------------------------------------

class StepStatus(str, Enum):
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"   # skipped because a prior step failed


class StepResult(BaseModel):
    step: PlanStep
    status: StepStatus
    data: Any = None       # API response payload (may be None on failure)
    error: str = ""        # Error message if status is FAILED
    iteration_index: int | None = None
    iteration_item: Any = None


class ExecutionResult(BaseModel):
    """Full outcome of running an ExecutionPlan."""
    plan: ExecutionPlan
    results: list[StepResult] = Field(default_factory=list)
    state: dict[str, Any] = Field(default_factory=dict)

    @property
    def succeeded(self) -> int:
        return sum(1 for r in self.results if r.status == StepStatus.SUCCESS)

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if r.status == StepStatus.FAILED)

    @property
    def skipped(self) -> int:
        return sum(1 for r in self.results if r.status == StepStatus.SKIPPED)

    @property
    def all_ok(self) -> bool:
        return self.failed == 0 and self.skipped == 0
