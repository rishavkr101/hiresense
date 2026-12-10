"""The LLM's second look at "not found" must-haves: it can raise a verdict, never lower one."""

from hiresense.second_opinion.second_opinion_task import (
    RequirementCheckDraft,
    SecondOpinionDraft,
    SecondOpinionRequest,
    SecondOpinionResult,
    SecondOpinionTask,
    second_opinion_records,
)

__all__ = [
    "RequirementCheckDraft",
    "SecondOpinionDraft",
    "SecondOpinionRequest",
    "SecondOpinionResult",
    "SecondOpinionTask",
    "second_opinion_records",
]
