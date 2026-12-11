"""The LLM task that turns a brief into requirements.

The model sorts the brief into must-haves, preferences and inferred requirements, writes a
one-line definition of each (what it means in practice; the reranker compares profile
sentences against it), and drafts clarifying questions. Code then checks the answer:

- every requirement must quote the exact words of the brief it came from;
- numbers must be consistent ("5-8 years": min 5, max 8; an either-or needs two options);
- whether the brief is blocking is decided by a rule as well as by the model: with no
  must-have the evidence can be judged on (a skill, or described work such as "technical
  recruiting" or "ships ML features to production") there is nothing meaningful to search
  for, so the recruiter is asked; the model may also ask when the role itself is unclear.
  Once the recruiter has answered, the questions are settled: the brief goes ahead if it
  has such a must-have, whatever the model's flag says; we never ask twice.

Anything the checks reject goes back to the model once; after that, the rule-based parser
reads the brief instead.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from hiresense.brief_parsing.recruiter_answers import ANSWERS_HEADING, mark_clarification_sources
from hiresense.brief_parsing.rule_based_brief_parser import (
    BLOCKING_QUESTIONS,
    RuleBasedBriefParser,
)
from hiresense.llm import InvalidDraftError, LLMTask
from hiresense.models import (
    ParsedBrief,
    Requirement,
    RequirementCategory,
    RequirementKind,
    RequirementSource,
    StepAction,
)

# Must-haves the evidence scorer judges from what the profile says (not facts like city).
JUDGED_FROM_EVIDENCE = frozenset({RequirementCategory.SKILL, RequirementCategory.OTHER})


# A must-have that only says what the candidate must not be ("Not pure BI work").
_NEGATIVE = re.compile(r"^\s*(not|no|non[- ]|never|without|excluding|except)\b", re.IGNORECASE)


class RequirementDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["must", "preference", "inferred"]
    category: Literal["skill", "location", "years", "title", "industry", "other"]
    text: str = Field(description="The requirement in a few words, e.g. 'Strong Kafka'")
    source_quote: str = Field(description="The exact words of the brief it comes from")
    either_of: list[str] = Field(
        description="For 'X or Y' requirements, the options; otherwise an empty list"
    )
    min_value: float | None = Field(description="e.g. 5 for '5-8 years' or '5+'; else null")
    max_value: float | None = Field(description="e.g. 8 for '5-8 years'; else null")
    definition: str = Field(description="One line: what this means in practice")


class BriefDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requirements: list[RequirementDraft]
    clarifying_questions: list[str]
    blocking: bool
    assumptions: list[str]


SYSTEM_PROMPT = """\
You turn a hiring brief into structured requirements for a candidate search.

Sort what the brief asks for:
- "must": explicit hard requirements. A candidate who clearly fails one is excluded, so
  only use "must" for what the brief actually requires.
- "preference": "preferably", "nice to have", "bonus" and similar. These only affect ranking.
- "inferred": capabilities the brief implies but does not state.

For every requirement:
- source_quote: copy the exact words of the brief it comes from, character for character.
  An inferred requirement quotes the words it was inferred from.
- category: "location" for where the person must be (name the city, or say "remote within
  <country>"); "years" only for total years of experience, with min_value/max_value; time
  spent doing something specific ("2 years managing a team") is "other", with min_value.
- either_of: the options when the brief accepts any one of several ("Go or Java").
- definition: one line saying what the requirement means in practice, e.g. "Incident
  handling: on-call duty, incident response, postmortems, production triage".

The job title in the brief ("Staff ML engineer", "Site Reliability Engineer") names the
role being filled; it is not a requirement on the title a candidate holds, so it is never
a "must". People with the right experience often hold other titles. Express what the title
implies (seniority, the work itself) as "inferred" requirements or as assumptions.

The brief may end with the recruiter's answers to earlier clarifying questions: treat each
answer as a statement of what is required, and quote it like the brief. Answered questions
are settled: do not ask them again, and set blocking to false unless the answers still
leave no requirement to search for.

Write clarifying questions only where the answer would change who is shortlisted. Set
blocking to true when the must-haves cannot be determined from the brief (for example, the
role itself is unclear). Record assumptions you made instead of asking.

A must-have needs the brief to name a skill, a tool or a concrete piece of work. Never
invent one from a label of praise or a vague area ("a ninja developer", "a tech wizard",
"someone to help with our cloud stuff"): those name no skill. If the brief names neither the
role nor its core skills, write no skill must-haves, set blocking to true and ask.

An exclusion ("pure reporting does not count", "no agency work") is never a requirement of
its own: a profile can't show what someone doesn't do. Put it in the definition of the
requirement it narrows.

Never use name, gender, age, college or prestige as a requirement.\
"""


class BriefParseTask(LLMTask[str, BriefDraft, ParsedBrief]):
    name = "parse_brief"
    action = StepAction.PARSE_BRIEF
    draft_model = BriefDraft
    max_output_tokens = 4000
    system_prompt = SYSTEM_PROMPT

    def __init__(self, fallback_parser: RuleBasedBriefParser) -> None:
        self._fallback_parser = fallback_parser

    def user_message(self, task_input: str) -> str:
        return f"<brief>\n{task_input}\n</brief>"

    def interpret(self, draft: BriefDraft, task_input: str) -> ParsedBrief:
        problems: list[str] = []
        requirements: list[Requirement] = []
        counters: dict[RequirementKind, int] = {}
        for position, item in enumerate(draft.requirements, start=1):
            label = f"requirements[{position - 1}] ({item.text!r})"
            if not item.source_quote.strip() or item.source_quote not in task_input:
                problems.append(f"{label}: source_quote is not an exact quote from the brief")
            if item.category == "years" and item.min_value is None and item.max_value is None:
                problems.append(f"{label}: a years requirement needs min_value or max_value")
            if item.category == "title" and item.kind == "must":
                problems.append(
                    f"{label}: the role's title is not a must-have; people with the right "
                    "experience hold other titles. Make it inferred, or an assumption"
                )
            if item.kind == "must" and _NEGATIVE.match(item.text):
                problems.append(
                    f"{label}: a must-have has to be something a profile can show; nobody's "
                    "profile shows what they don't do. Fold it into the definition of the "
                    "requirement it narrows (e.g. 'ships ML features to production; pure BI "
                    "work does not count')"
                )
            kind = RequirementKind(item.kind)
            counters[kind] = counters.get(kind, 0) + 1
            try:
                requirements.append(
                    Requirement(
                        id=f"{_ID_PREFIX[kind]}{counters[kind]}",
                        kind=kind,
                        category=RequirementCategory(item.category),
                        text=item.text,
                        any_of=tuple(item.either_of) or None,
                        min_value=item.min_value,
                        max_value=item.max_value,
                        source=(
                            RequirementSource.INFERRED
                            if kind is RequirementKind.INFERRED
                            else RequirementSource.BRIEF
                        ),
                        definition=item.definition.strip() or None,
                        source_quote=item.source_quote,
                    )
                )
            except ValidationError as error:
                reasons = "; ".join(e["msg"] for e in error.errors(include_url=False))
                problems.append(f"{label}: {reasons}")
        if problems:
            raise InvalidDraftError(problems)

        stated = mark_clarification_sources(
            ParsedBrief(requirements=tuple(requirements)), task_input
        )
        requirements = list(stated.requirements)
        searchable = any(
            r.is_must_have and r.category in JUDGED_FROM_EVIDENCE for r in requirements
        )
        if ANSWERS_HEADING in task_input:  # the recruiter has answered: we never ask twice
            blocking = not searchable
        else:  # ask when the model finds the role unclear, or there is nothing to judge on
            blocking = draft.blocking or not searchable
        questions = tuple(q.strip() for q in draft.clarifying_questions if q.strip())
        if blocking and not questions:
            questions = BLOCKING_QUESTIONS
        return ParsedBrief(
            requirements=tuple(requirements),
            clarifying_questions=questions,
            blocking=blocking,
            assumptions=tuple(a.strip() for a in draft.assumptions if a.strip()),
        )

    def fallback(self, task_input: str) -> ParsedBrief:
        return self._fallback_parser.parse(task_input)

    def describe_input(self, task_input: str) -> object:
        return {"brief": task_input}

    def describe_result(self, result: ParsedBrief) -> object:
        return {
            "requirements": [
                {"id": r.id, "text": r.text, "quote": r.source_quote} for r in result.requirements
            ],
            "blocking": result.blocking,
            "questions": list(result.clarifying_questions),
        }


_ID_PREFIX = {
    RequirementKind.MUST: "M",
    RequirementKind.PREFERENCE: "P",
    RequirementKind.INFERRED: "I",
    RequirementKind.UNKNOWN: "U",
}
