from __future__ import annotations

import pytest
from pydantic import ValidationError

from hiresense.models import (
    CandidateProfile,
    EvidenceQuote,
    HiringBrief,
    NotMetReason,
    ParsedBrief,
    Requirement,
    RequirementAssessment,
    RequirementCategory,
    RequirementKind,
    RequirementSource,
    Verdict,
)

# --- CandidateProfile --------------------------------------------------------


def test_profile_with_only_id_is_valid() -> None:
    profile = CandidateProfile.model_validate({"id": "P0001"})

    assert profile.skills == ()
    assert profile.jobs == ()
    assert profile.city is None


def test_profile_treats_null_lists_as_empty() -> None:
    profile = CandidateProfile.model_validate({"id": "P0001", "skills": None, "jobs": None})

    assert profile.skills == ()
    assert profile.jobs == ()


def test_profile_drops_unknown_fields() -> None:
    profile = CandidateProfile.model_validate(
        {"id": "P0001", "college": "Some Institute", "age": 31}
    )

    assert "college" not in profile.model_dump()


def test_profile_keeps_source_text_verbatim() -> None:
    description = "Built Kafka pipelines  processing 1M events/day."  # double space kept
    profile = CandidateProfile.model_validate(
        {"id": "P1", "jobs": [{"description": description, "end": None}]}
    )

    assert profile.jobs[0].description == description


def test_profile_without_id_is_rejected() -> None:
    with pytest.raises(ValidationError):
        CandidateProfile.model_validate({"name": "No Id"})


# --- HiringBrief -------------------------------------------------------------


def test_brief_reads_type_alias() -> None:
    brief = HiringBrief.model_validate({"id": "B1", "text": "Backend engineer", "type": "clear"})

    assert brief.brief_type == "clear"


def test_brief_type_is_optional() -> None:
    assert HiringBrief.model_validate({"id": "B9", "text": "Unseen brief"}).brief_type is None


# --- Requirement / ParsedBrief -----------------------------------------------


def _requirement(**overrides: object) -> Requirement:
    fields: dict[str, object] = {
        "id": "r1",
        "kind": "must",
        "text": "Kafka",
        "category": "skill",
        "source": "brief",
    }
    fields.update(overrides)
    return Requirement.model_validate(fields)


def test_requirement_parses_enums() -> None:
    requirement = _requirement()

    assert requirement.kind is RequirementKind.MUST
    assert requirement.category is RequirementCategory.SKILL
    assert requirement.source is RequirementSource.BRIEF
    assert requirement.is_must_have


def test_requirement_rejects_inverted_range() -> None:
    with pytest.raises(ValidationError, match="min_value"):
        _requirement(category="years", text="5-8 years", min_value=8, max_value=5)


def test_requirement_any_of_needs_two_options() -> None:
    assert _requirement(text="Go or Java", any_of=["Go", "Java"]).any_of == ("Go", "Java")
    with pytest.raises(ValidationError, match="any_of"):
        _requirement(any_of=["Go"])


def test_requirement_is_immutable() -> None:
    requirement = _requirement()
    with pytest.raises(ValidationError):
        requirement.text = "RabbitMQ"  # type: ignore[misc]


def test_parsed_brief_groups_by_kind() -> None:
    parsed = ParsedBrief(
        requirements=(
            _requirement(id="r1"),
            _requirement(id="r2", kind="preference", text="Product company", category="industry"),
        )
    )

    assert [r.id for r in parsed.must_haves] == ["r1"]
    assert [r.id for r in parsed.of_kind(RequirementKind.PREFERENCE)] == ["r2"]


def test_parsed_brief_rejects_duplicate_ids() -> None:
    with pytest.raises(ValidationError, match="unique"):
        ParsedBrief(requirements=(_requirement(id="r1"), _requirement(id="r1")))


def test_blocking_brief_requires_questions() -> None:
    with pytest.raises(ValidationError, match="clarifying questions"):
        ParsedBrief(requirements=(), blocking=True)


# --- RequirementAssessment ---------------------------------------------------


def test_met_requires_evidence() -> None:
    with pytest.raises(ValidationError, match="evidence"):
        RequirementAssessment(profile_id="P1", requirement_id="r1", verdict=Verdict.MET)


def test_unknown_without_evidence_is_fine() -> None:
    assessment = RequirementAssessment(
        profile_id="P1", requirement_id="r1", verdict=Verdict.UNKNOWN
    )

    assert assessment.evidence is None


def test_met_with_evidence() -> None:
    assessment = RequirementAssessment(
        profile_id="P1",
        requirement_id="r1",
        verdict=Verdict.MET,
        evidence=EvidenceQuote(quote="Built Kafka pipelines", source_field="jobs[0].description"),
    )

    assert assessment.evidence is not None
    assert assessment.evidence.source_field == "jobs[0].description"


def test_not_met_needs_a_reason_and_only_not_met_has_one() -> None:
    with pytest.raises(ValidationError, match="reason"):
        RequirementAssessment(profile_id="P1", requirement_id="r1", verdict=Verdict.NOT_MET)
    with pytest.raises(ValidationError, match="reason"):
        RequirementAssessment(
            profile_id="P1",
            requirement_id="r1",
            verdict=Verdict.UNKNOWN,
            not_met_reason=NotMetReason.NOT_FOUND,
        )


def test_only_absence_is_open_to_a_second_opinion() -> None:
    def not_met(reason: NotMetReason) -> RequirementAssessment:
        return RequirementAssessment(
            profile_id="P1", requirement_id="r1", verdict=Verdict.NOT_MET, not_met_reason=reason
        )

    assert not_met(NotMetReason.NOT_FOUND).is_not_found
    assert not not_met(NotMetReason.DIFFERENT_LOCATION).is_not_found


def test_requirement_meaning_prefers_the_definition() -> None:
    plain = Requirement(
        id="r1",
        kind=RequirementKind.MUST,
        text="Incident handling",
        category=RequirementCategory.SKILL,
        source=RequirementSource.BRIEF,
    )
    defined = plain.model_copy(update={"definition": "On-call duty and incident response."})

    assert plain.meaning == "Incident handling"
    assert defined.meaning == "On-call duty and incident response."
