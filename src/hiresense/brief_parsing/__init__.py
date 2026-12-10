"""Reading a hiring brief into requirements: by the LLM, or by rules when it can't be used."""

from hiresense.brief_parsing.brief_parse_task import BriefDraft, BriefParseTask, RequirementDraft
from hiresense.brief_parsing.recruiter_answers import (
    ANSWERS_HEADING,
    brief_with_answers,
    mark_clarification_sources,
)
from hiresense.brief_parsing.rule_based_brief_parser import BLOCKING_QUESTIONS, RuleBasedBriefParser

__all__ = [
    "ANSWERS_HEADING",
    "BLOCKING_QUESTIONS",
    "BriefDraft",
    "BriefParseTask",
    "RequirementDraft",
    "RuleBasedBriefParser",
    "brief_with_answers",
    "mark_clarification_sources",
]
