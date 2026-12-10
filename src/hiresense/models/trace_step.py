"""One step in a run's trace: what the agent did, why, and what it cost.

The trace records decisions and short stated reasons, never hidden reasoning. Every step
records how long it took; a step that called the LLM must also record the model, the
tokens in and out, and the cost, so a run's spending can always be explained.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    NonNegativeFloat,
    NonNegativeInt,
    model_validator,
)

DECISION_MAX_LENGTH = 300


class StepAction(StrEnum):
    """What a step did. A closed list, so the trace can be filtered and counted reliably."""

    PARSE_BRIEF = "parse_brief"
    ASK_CLARIFICATION = "ask_clarification"
    RECEIVE_CLARIFICATION = "receive_clarification"
    PLAN = "plan"
    SEARCH_PROFILES = "search_profiles"
    READ_PROFILE = "read_profile"
    REVISE_STRATEGY = "revise_strategy"
    PROPOSE_REQUIREMENT_CHANGE = "propose_requirement_change"
    DECIDE_REQUIREMENT_CHANGE = "decide_requirement_change"  # the recruiter's answer
    ASSESS_CANDIDATES = "assess_candidates"
    SECOND_OPINION = "second_opinion"
    RERANK = "rerank"
    REFLECT = "reflect"
    WRITE_RATIONALE = "write_rationale"
    INTERPRET_FEEDBACK = "interpret_feedback"
    APPLY_FEEDBACK = "apply_feedback"  # what the recruiter's feedback changed in the run
    REQUEST_APPROVAL = "request_approval"
    APPROVE_SHORTLIST = "approve_shortlist"  # the recruiter approved the draft
    REJECT_SHORTLIST = "reject_shortlist"  # the recruiter rejected it, with a reason
    SAVE_SHORTLIST = "save_shortlist"
    STOP = "stop"


class LLMCallUsage(BaseModel):
    """What one LLM call used, as reported by the provider (or the cache)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1)
    tokens_in: NonNegativeInt
    tokens_out: NonNegativeInt
    cost_usd: NonNegativeFloat
    served_from_cache: bool = False

    @model_validator(mode="after")
    def _cached_calls_cost_nothing(self) -> Self:
        if self.served_from_cache and self.cost_usd > 0:
            raise ValueError("a response served from the cache costs nothing")
        return self


class TraceStep(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str = Field(min_length=1)
    seq: int = Field(ge=1, description="1, 2, 3... in the order the steps happened")
    recorded_at: datetime
    action: StepAction
    strategy: str | None = Field(default=None, description="e.g. 'S1_expand_terms'")
    input: JsonValue = None
    output: JsonValue = None
    decision: str = Field(
        min_length=1,
        max_length=DECISION_MAX_LENGTH,
        description="A short stated reason, e.g. 'Only 1 qualified; expanding to aliases.'",
    )
    latency_ms: NonNegativeInt
    llm_call: LLMCallUsage | None = Field(default=None, description="Set when the LLM was called")
    error: str | None = None

    @property
    def called_llm(self) -> bool:
        return self.llm_call is not None
