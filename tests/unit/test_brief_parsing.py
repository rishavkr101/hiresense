"""Brief parsing: the rule-based reader, and the checks on the model's answer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hiresense.brief_parsing import (
    BLOCKING_QUESTIONS,
    BriefDraft,
    BriefParseTask,
    RuleBasedBriefParser,
)
from hiresense.llm import InvalidDraftError
from hiresense.models import RequirementCategory, RequirementKind, RequirementSource
from hiresense.profile_normalization import CityNormalizer
from hiresense.retrieval import SearchTokenizer, SkillVocabulary

ROOT = Path(__file__).resolve().parents[2]
BRIEFS = {b["id"]: b["text"] for b in json.loads((ROOT / "data" / "briefs.json").read_text())}
_TOKENIZER = SearchTokenizer.from_yaml_file(ROOT / "config" / "search_vocabulary.yaml")
_GROUPS = SkillVocabulary.from_yaml_file(
    ROOT / "config" / "skill_aliases.yaml", _TOKENIZER
).synonym_groups
PARSER = RuleBasedBriefParser(
    CityNormalizer.from_yaml_file(ROOT / "config" / "cities.yaml"), _GROUPS
)
TASK = BriefParseTask(PARSER)


@pytest.mark.parametrize(
    ("brief_id", "skills"),
    [
        ("B1", ["Java", "Kafka", "distributed systems"]),
        ("B3", ["Go or Java", "PCI-DSS"]),
        ("B4", ["Rust", "CUDA", "LLM inference serving", "published research"]),
        ("B5", ["Linux", "scripting", "incident-handling"]),
    ],
)
def test_rules_find_the_skill_must_haves(brief_id: str, skills: list[str]) -> None:
    parsed = PARSER.parse(BRIEFS[brief_id])

    found = [r.text for r in parsed.must_haves if r.category is RequirementCategory.SKILL]
    assert found == skills
    assert not parsed.blocking


def test_rules_quote_the_brief_for_every_requirement() -> None:
    for text in BRIEFS.values():
        for requirement in PARSER.parse(text).requirements:
            assert requirement.source_quote
            assert requirement.source_quote in text


def test_rules_read_years_location_and_either_or() -> None:
    b3 = {r.id: r for r in PARSER.parse(BRIEFS["B3"]).requirements}

    assert b3["M1"].text == "Based in Pune, or remote within India"
    assert (b3["M2"].category, b3["M2"].min_value) == (RequirementCategory.OTHER, 2.0)
    assert (b3["M3"].category, b3["M3"].min_value) == (RequirementCategory.YEARS, 8.0)
    assert b3["M4"].any_of == ("Go", "Java")
    assert [r.text for r in b3.values() if r.kind is RequirementKind.PREFERENCE] == [
        "fintech",
        "Kubernetes",
    ]


def test_rules_skip_the_job_title_and_skills_after_without() -> None:
    b4 = PARSER.parse(BRIEFS["B4"])  # "Staff ML engineer..."
    b5 = PARSER.parse(BRIEFS["B5"])  # "...even without the SRE title"

    assert "ML" not in [r.text for r in b4.requirements]
    assert not any("SRE" in r.text for r in b5.requirements)


def test_a_vague_brief_is_blocking_with_questions() -> None:
    parsed = PARSER.parse(BRIEFS["B2"])

    assert parsed.blocking
    assert parsed.clarifying_questions == BLOCKING_QUESTIONS


def _requirement(**overrides: Any) -> dict[str, Any]:
    item: dict[str, Any] = {
        "kind": "must",
        "category": "skill",
        "text": "Strong Kafka",
        "source_quote": "strong Java and Kafka",
        "either_of": [],
        "min_value": None,
        "max_value": None,
        "definition": "Kafka: building or running event streams in production.",
    }
    return {**item, **overrides}


def _draft(*requirements: dict[str, Any], blocking: bool = False) -> BriefDraft:
    return BriefDraft.model_validate(
        {
            "requirements": list(requirements),
            "clarifying_questions": [],
            "blocking": blocking,
            "assumptions": ["Remote work is not acceptable."],
        }
    )


def test_a_good_answer_becomes_requirements_with_ids_quotes_and_definitions() -> None:
    draft = _draft(
        _requirement(),
        _requirement(
            category="years",
            text="5-8 years",
            source_quote="5-8 years",
            min_value=5,
            max_value=8,
            definition="Total professional experience.",
        ),
        _requirement(
            kind="inferred", text="Backend service design", source_quote="Senior backend engineer"
        ),
        _requirement(
            kind="preference",
            category="industry",
            text="Product company",
            source_quote="Product company background preferred",
        ),
    )

    parsed = TASK.interpret(draft, BRIEFS["B1"])

    assert [r.id for r in parsed.requirements] == ["M1", "M2", "I1", "P1"]
    assert parsed.requirements[0].definition is not None
    assert parsed.requirements[2].source is RequirementSource.INFERRED
    assert not parsed.blocking


@pytest.mark.parametrize(
    ("bad", "problem"),
    [
        (_requirement(source_quote="strong Kafka skills"), "exact quote"),
        (_requirement(category="years", text="Senior", source_quote="Senior"), "min_value"),
        (_requirement(either_of=["Java"]), "two alternatives"),
        (_requirement(category="years", source_quote="5-8 years", min_value=8, max_value=5), "min"),
        (
            _requirement(
                category="title",
                text="Senior backend engineer",
                source_quote="Senior backend engineer",
            ),
            "the role's title is not a must-have",
        ),
    ],
)
def test_answers_that_break_a_rule_are_rejected_with_the_reason(
    bad: dict[str, Any], problem: str
) -> None:
    with pytest.raises(InvalidDraftError) as error:
        TASK.interpret(_draft(bad), BRIEFS["B1"])

    assert problem in str(error.value)


def test_without_a_must_have_to_judge_the_brief_is_blocking_whatever_the_model_says() -> None:
    draft = _draft(
        _requirement(
            category="location", text="Based in Bengaluru", source_quote="smart and move fast"
        )
    )

    parsed = TASK.interpret(draft, BRIEFS["B2"])

    assert parsed.blocking
    assert parsed.clarifying_questions == BLOCKING_QUESTIONS


def test_the_model_may_ask_when_the_role_itself_is_unclear() -> None:
    draft = _draft(
        _requirement(category="other", text="Smart and fast", source_quote="smart and move fast"),
        blocking=True,
    )

    assert TASK.interpret(draft, BRIEFS["B2"]).blocking


def test_a_clear_brief_for_a_described_role_is_not_blocking() -> None:
    """A technical recruiter is described work ("other"), not a tool: still a clear brief."""
    brief = "Technical recruiter in Bengaluru with 3+ years of hiring software engineers."
    draft = _draft(
        _requirement(
            category="other",
            text="3+ years hiring software engineers",
            source_quote="3+ years of hiring software engineers",
        )
    )

    assert not TASK.interpret(draft, brief).blocking


def test_the_default_questions_name_no_particular_role() -> None:
    text = " ".join(BLOCKING_QUESTIONS).lower()
    assert "ml engineer" not in text
    assert "data scientist" not in text


def _answered_b2() -> str:
    from hiresense.brief_parsing import brief_with_answers

    return brief_with_answers(
        BRIEFS["B2"],
        [
            (
                "Which role?",
                "An engineer who builds machine-learning or LLM-powered features and ships "
                "them to production.",
            ),
            ("Which city?", "Bengaluru only."),
        ],
    )


def test_once_answered_a_brief_with_an_other_type_must_have_goes_ahead() -> None:
    """Live finding: the model filed "ships ML features to production" as "other" and said
    not blocking; the skill-only rule blocked it anyway, and the run failed."""
    draft = _draft(
        _requirement(
            category="location", text="Based in Bengaluru", source_quote="Bengaluru only."
        ),
        _requirement(
            category="other",
            text="Ships ML or LLM-powered features to production",
            source_quote="builds machine-learning or LLM-powered features",
        ),
    )

    parsed = TASK.interpret(draft, _answered_b2())

    assert not parsed.blocking


def test_once_answered_the_models_blocking_flag_does_not_ask_again() -> None:
    draft = _draft(
        _requirement(
            category="other",
            text="Ships ML or LLM-powered features to production",
            source_quote="builds machine-learning or LLM-powered features",
        ),
        blocking=True,
    )

    assert not TASK.interpret(draft, _answered_b2()).blocking


@pytest.mark.parametrize(
    "text", ["Not pure reporting or BI work", "No agency work", "Non-BI role", "Without BI"]
)
def test_a_negative_must_have_is_sent_back_for_repair(text: str) -> None:
    """Live finding: "Pure reporting or BI work does not count" became its own must-have,
    which no profile can show, so nobody qualified."""
    with pytest.raises(InvalidDraftError) as error:
        TASK.interpret(
            _draft(_requirement(category="other", text=text, source_quote="Bengaluru only.")),
            _answered_b2(),
        )

    assert "nobody's profile shows what they don't do" in str(error.value)


def test_an_exclusion_inside_a_definition_is_fine() -> None:
    draft = _draft(
        _requirement(
            category="other",
            text="Ships ML or LLM-powered features to production",
            source_quote="builds machine-learning or LLM-powered features",
            definition="Ships ML features to users; pure reporting or BI work does not count.",
        )
    )

    assert not TASK.interpret(draft, _answered_b2()).blocking


def test_a_requirement_the_recruiter_stated_in_an_answer_is_a_must_have() -> None:
    """Live finding: the model filed the role the recruiter described as merely inferred,
    so the answered brief looked like it had nothing to search for."""
    draft = _draft(
        _requirement(category="location", text="Bengaluru", source_quote="Bengaluru only."),
        _requirement(
            kind="inferred",
            category="other",
            text="Builds ML/LLM features and ships them to production",
            source_quote="builds machine-learning or LLM-powered features",
        ),
        _requirement(
            kind="inferred", category="other", text="Moves fast", source_quote="move fast"
        ),
        blocking=True,
    )

    parsed = TASK.interpret(draft, _answered_b2())

    stated = [r for r in parsed.requirements if r.text.startswith("Builds")]
    assert (stated[0].id, stated[0].kind) == ("M2", RequirementKind.MUST)
    assert stated[0].source is RequirementSource.CLARIFICATION
    inferred = [r for r in parsed.requirements if r.text == "Moves fast"]
    assert inferred[0].kind is RequirementKind.INFERRED  # quoted from the brief, not an answer
    assert not parsed.blocking


def test_once_answered_a_brief_with_only_facts_is_still_blocking() -> None:
    draft = _draft(
        _requirement(category="location", text="Based in Bengaluru", source_quote="Bengaluru only.")
    )

    assert TASK.interpret(draft, _answered_b2()).blocking


def test_b1_separates_must_haves_from_preferences_without_the_llm() -> None:
    """Design test 5 (mock mode: the rule-based parser)."""
    parsed = PARSER.parse(BRIEFS["B1"])

    must = [(r.category.value, r.text) for r in parsed.must_haves]
    preferences = [r.text for r in parsed.requirements if r.kind is RequirementKind.PREFERENCE]
    assert must == [
        ("location", "Based in Bengaluru"),
        ("years", "5-8 years"),
        ("skill", "Java"),
        ("skill", "Kafka"),
        ("skill", "distributed systems"),
    ]
    assert preferences == ["Product company background"]
    assert parsed.assumptions


def test_the_recruiters_answers_are_read_as_requirements() -> None:
    from hiresense.brief_parsing import brief_with_answers

    text = brief_with_answers(
        BRIEFS["B2"],
        [
            ("Which role?", "An engineer who builds machine-learning features in production."),
            ("Which city?", "Bengaluru only."),
            ("What seniority?", "3 or more years of experience."),
        ],
    )

    parsed = PARSER.parse(text)

    assert not parsed.blocking
    assert {r.source for r in parsed.requirements} == {RequirementSource.CLARIFICATION}
    assert [r.category for r in parsed.must_haves] == [
        RequirementCategory.LOCATION,
        RequirementCategory.YEARS,
        RequirementCategory.SKILL,
    ]
