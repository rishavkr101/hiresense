"""A brief with the recruiter's answers to its clarifying questions.

The answers are appended under a fixed heading, so the brief parser (LLM or rules) reads
brief and answers as one text, every requirement can still quote the exact words it came
from, and a requirement quoted from the answers is marked as coming from a clarification.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from hiresense.models import ParsedBrief, Requirement, RequirementKind, RequirementSource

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
    """Requirements whose quote appears only in the answers came from a clarification.

    The recruiter stated those in answer to "what is required?", so one the parser filed as
    merely inferred becomes a must-have (with the next free M id). Preferences stay as they
    are: an answer can name a nice-to-have.
    """
    start = answers_start(text)
    if start == len(text):
        return parsed
    next_must = 1 + sum(r.kind is RequirementKind.MUST for r in parsed.requirements)
    requirements: list[Requirement] = []
    for requirement in parsed.requirements:
        quote = requirement.source_quote
        from_answers = bool(quote) and text.find(quote or "") >= start
        if from_answers and requirement.kind is RequirementKind.INFERRED:
            requirement = requirement.model_copy(
                update={
                    "id": f"M{next_must}",
                    "kind": RequirementKind.MUST,
                    "source": RequirementSource.CLARIFICATION,
                }
            )
            next_must += 1
        elif from_answers and requirement.source is RequirementSource.BRIEF:
            requirement = requirement.model_copy(update={"source": RequirementSource.CLARIFICATION})
        requirements.append(requirement)
    return parsed.model_copy(update={"requirements": tuple(requirements)})
