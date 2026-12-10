"""A brief with the recruiter's answers to its clarifying questions.

The answers are appended under a fixed heading, so the brief parser (LLM or rules) reads
brief and answers as one text, every requirement can still quote the exact words it came
from, and a requirement quoted from the answers is marked as coming from a clarification.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from hiresense.models import ParsedBrief, RequirementSource

ANSWERS_HEADING: Final = "Recruiter's answers to the clarifying questions:"


def brief_with_answers(brief_text: str, answers: Sequence[tuple[str, str]]) -> str:
    """The brief followed by each question and its answer, one per line."""
    if not answers:
        return brief_text
    lines = "\n".join(f"- {question.strip()} {answer.strip()}" for question, answer in answers)
    return f"{brief_text.rstrip()}\n\n{ANSWERS_HEADING}\n{lines}"


def answers_start(text: str) -> int:
    """Where the answers begin in ``text``; ``len(text)`` when there are none."""
    position = text.find(ANSWERS_HEADING)
    return len(text) if position < 0 else position


def mark_clarification_sources(parsed: ParsedBrief, text: str) -> ParsedBrief:
    """Requirements whose quote appears only in the answers came from a clarification."""
    start = answers_start(text)
    if start == len(text):
        return parsed
    requirements = tuple(
        requirement.model_copy(update={"source": RequirementSource.CLARIFICATION})
        if requirement.source is RequirementSource.BRIEF
        and requirement.source_quote
        and text.find(requirement.source_quote) >= start
        else requirement
        for requirement in parsed.requirements
    )
    return parsed.model_copy(update={"requirements": requirements})
