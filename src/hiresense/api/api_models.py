"""What the HTTP API accepts and returns. Kept separate from the internal models, so the
API can stay stable while the internals change."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from hiresense.models import RunStatus
from hiresense.shortlist_agent import DraftShortlist, RecruiterFeedback, ScenarioComparison

MAX_BRIEF_LENGTH = 5000


class StartRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    brief_text: str = Field(min_length=1, max_length=MAX_BRIEF_LENGTH)
    brief_id: str | None = Field(default=None, max_length=50, description="e.g. 'B4'")


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=500)
    answer: str = Field(min_length=1, max_length=1000)


class ClarifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answers: list[Answer] = Field(min_length=1, max_length=20)


class RequirementDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approve: bool


class RefineRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feedback: str = Field(min_length=1, max_length=2000, description="The recruiter's words")


class RejectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str = Field(min_length=1, max_length=1000)


class UsageView(BaseModel):
    steps: int
    tokens_in: int
    tokens_out: int
    cost_usd: float


class RequirementView(BaseModel):
    id: str
    kind: str
    category: str
    text: str
    version: int


class PendingChangeView(BaseModel):
    requirement_id: str
    requirement: str
    change: str  # e.g. "make 'published research' a preference"
    proposed_by: str  # "agent" or "feedback"
    reason: str
    candidates_it_would_qualify: int


class RunView(BaseModel):
    """Where a run is, and what the recruiter can do next."""

    run_id: str
    brief_id: str | None
    status: RunStatus
    requirements: list[RequirementView]
    clarifying_questions: list[str]
    pending_change: PendingChangeView | None
    stop_reason: str | None
    partial: bool
    saved_shortlist_id: str | None
    usage: UsageView
    next_actions: list[str]  # the endpoints that accept a recruiter action now


class ResultsView(BaseModel):
    run_id: str
    status: RunStatus
    results: DraftShortlist | None  # the shortlist and provisional list, once drafted
    scenarios: ScenarioComparison | None  # when a must-have change was proposed
    feedback: list[RecruiterFeedback]  # what the recruiter said, and what it changed


class ErrorView(BaseModel):
    detail: str
