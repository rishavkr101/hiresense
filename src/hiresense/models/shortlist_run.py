"""One shortlist run: a brief being worked on, its state, its limits and what it has spent.

A run is what survives between human actions. When the agent pauses (to ask a clarifying
question, or to wait for approval) the run is saved; when the human answers, it is loaded
again and continues from ``status``.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt


class RunStatus(StrEnum):
    """Where a run is in the agent's state machine.

    The states are those of the agent loop. Which moves between them are allowed is
    enforced by the agent (shortlist_agent/); storage only records the current one.
    """

    PARSING = "parsing"  # turning the brief into requirements
    AWAITING_CLARIFICATION = "awaiting_clarification"  # paused: questions for the recruiter
    PLANNING = "planning"  # choosing the next search strategy or tool
    ACTING = "acting"  # calling a tool
    OBSERVING = "observing"  # reading what the tool returned
    REFLECTING = "reflecting"  # deciding: search again, change strategy, or stop
    AWAITING_REQUIREMENT_APPROVAL = "awaiting_requirement_approval"  # paused: must-have change
    ASSESSING = "assessing"  # judging candidates, building the shortlist
    AWAITING_APPROVAL = "awaiting_approval"  # paused: the shortlist awaits the recruiter
    STOPPED_BUDGET = "stopped_budget"  # a limit was reached: partial result with a reason
    SAVED = "saved"  # approved and saved
    REJECTED = "rejected"  # the recruiter rejected the shortlist
    FAILED = "failed"  # an error the run cannot recover from

    @property
    def is_paused(self) -> bool:
        """Waiting for a human; nothing runs until the API receives their action."""
        return self in _PAUSED

    @property
    def is_finished(self) -> bool:
        return self in _FINISHED


_PAUSED = frozenset(
    {
        RunStatus.AWAITING_CLARIFICATION,
        RunStatus.AWAITING_REQUIREMENT_APPROVAL,
        RunStatus.AWAITING_APPROVAL,
    }
)
_FINISHED = frozenset({RunStatus.SAVED, RunStatus.REJECTED, RunStatus.FAILED})


class RunLimits(BaseModel):
    """The budget a run may spend. Copied from settings when the run starts, so changing
    the settings later does not change the rules for a run already under way."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_steps: int = Field(gt=0)
    max_tokens: int = Field(gt=0)
    max_cost_usd: float = Field(gt=0)


class RunUsage(BaseModel):
    """What a run has spent so far. Updated together with each trace step."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    steps: NonNegativeInt = 0
    tokens_in: NonNegativeInt = 0
    tokens_out: NonNegativeInt = 0
    cost_usd: NonNegativeFloat = 0.0

    @property
    def tokens(self) -> int:
        return self.tokens_in + self.tokens_out


class ShortlistRun(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str = Field(min_length=1)
    brief_id: str | None = Field(default=None, description="e.g. 'B4' for a known brief")
    brief_text: str = Field(min_length=1)
    status: RunStatus
    strategy_version: int = Field(default=1, ge=1)
    limits: RunLimits
    usage: RunUsage = RunUsage()
    created_at: datetime
    updated_at: datetime

    def exceeded_limit(self) -> str | None:
        """The first limit the run has reached, in words, or ``None`` if it may go on."""
        if self.usage.steps >= self.limits.max_steps:
            return f"step limit reached ({self.usage.steps} of {self.limits.max_steps})"
        if self.usage.tokens >= self.limits.max_tokens:
            return f"token limit reached ({self.usage.tokens} of {self.limits.max_tokens})"
        if self.usage.cost_usd >= self.limits.max_cost_usd:
            return (
                f"cost limit reached (${self.usage.cost_usd:.4f} of "
                f"${self.limits.max_cost_usd:.2f})"
            )
        return None
