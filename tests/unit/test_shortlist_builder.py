"""Building the lists: ordering, the five-member cap, injection, rationales from quotes."""

from __future__ import annotations

from pathlib import Path

from hiresense.models import (
    AssessmentFlag,
    AssessmentRecord,
    CandidateProfile,
    DecisionSource,
    EvidenceQuote,
    NotMetReason,
    Requirement,
    RequirementAssessment,
    Verdict,
    YearMonth,
)
from hiresense.profile_normalization import CityNormalizer, DataQualityChecker, ProfileNormalizer
from hiresense.ranking import EvidenceReranker
from hiresense.safety import InjectionDetector
from hiresense.shortlist_agent import RankingAdjustments, ShortlistBuilder

CONFIG = Path(__file__).resolve().parents[2] / "config"
NORMALIZER = ProfileNormalizer(
    CityNormalizer.from_yaml_file(CONFIG / "cities.yaml"), DataQualityChecker(), YearMonth(2026, 12)
)
BUILDER = ShortlistBuilder(
    EvidenceReranker(None, InjectionDetector.from_yaml_file(CONFIG / "injection_patterns.yaml"))
)
JAVA = Requirement.model_validate(
    {"id": "M1", "kind": "must", "category": "skill", "text": "Java", "source": "brief"}
)
KAFKA = Requirement.model_validate(
    {"id": "M2", "kind": "must", "category": "skill", "text": "Kafka", "source": "brief"}
)
FINTECH = Requirement.model_validate(
    {"id": "P1", "kind": "preference", "category": "industry", "text": "Fintech", "source": "brief"}
)


def _record(
    pid: str, requirement: Requirement, verdict: Verdict, **extra: object
) -> AssessmentRecord:
    evidence = (
        EvidenceQuote(
            quote=f"Built {requirement.text} services.", source_field="jobs[0].description"
        )
        if verdict is Verdict.MET
        else None
    )
    reason = NotMetReason.DIFFERENT_LOCATION if verdict is Verdict.NOT_MET else None
    return AssessmentRecord(
        assessment=RequirementAssessment(
            profile_id=pid,
            requirement_id=requirement.id,
            verdict=verdict,
            evidence=evidence,
            not_met_reason=reason,
            **extra,  # type: ignore[arg-type]
        ),
        decided_by=DecisionSource.RULES,
    )


def _build(  # type: ignore[no-untyped-def]
    verdicts: dict[str, tuple[Verdict, Verdict]],
    *,
    flagged: frozenset[str] = frozenset(),
    adjustments: RankingAdjustments | None = None,
    fintech: frozenset[str] = frozenset({"P2"}),
):
    records: dict[str, dict[str, AssessmentRecord]] = {}
    for pid, (java, kafka) in verdicts.items():
        flags = (AssessmentFlag.INJECTION,) if pid in flagged else ()
        records[pid] = {
            "M1": _record(pid, JAVA, java, flags=flags),
            "M2": _record(pid, KAFKA, kafka),
            "P1": _record(pid, FINTECH, Verdict.MET if pid in fintech else Verdict.UNKNOWN),
        }
    profiles = {
        pid: NORMALIZER.normalize(CandidateProfile(id=pid, title="Engineer")) for pid in verdicts
    }
    return BUILDER.build(
        (JAVA, KAFKA, FINTECH),
        records,
        profiles,
        found_order=list(verdicts),
        stop_reason="done",
        partial=False,
        adjustments=adjustments,
    )


MET, UNKNOWN, NOT_MET = Verdict.MET, Verdict.UNKNOWN, Verdict.NOT_MET


def test_at_most_five_on_the_shortlist_the_rest_are_kept_aside() -> None:
    draft = _build({f"P{i}": (MET, MET) for i in range(1, 8)})

    # P2 meets the fintech preference, so it leads; the rest keep the order found.
    assert [e.profile_id for e in draft.members] == ["P2", "P1", "P3", "P4", "P5"]
    assert draft.more_qualified_ids == ("P6", "P7")


def test_each_candidate_lands_where_their_verdicts_put_them() -> None:
    draft = _build({"P1": (MET, MET), "P2": (MET, UNKNOWN), "P3": (MET, NOT_MET)})

    assert [e.profile_id for e in draft.members] == ["P1"]
    assert [e.profile_id for e in draft.provisional] == ["P2"]
    assert draft.excluded == 1
    assert draft.exclusion_reasons == {"different_location": 1}


def test_provisional_candidates_with_less_unconfirmed_come_first() -> None:
    draft = _build({"P1": (UNKNOWN, UNKNOWN), "P2": (MET, UNKNOWN)})

    assert [e.profile_id for e in draft.provisional] == ["P2", "P1"]
    assert draft.provisional[0].unconfirmed == ("Kafka",)


def test_a_profile_with_injected_instructions_is_flagged_and_not_moved_up() -> None:
    """Design test 18 (the list part; the scorer and prompts drop the injected lines)."""
    draft = _build(
        {"P1": (MET, MET), "P2": (MET, MET), "P3": (MET, MET)}, flagged=frozenset({"P1"})
    )

    assert [e.profile_id for e in draft.members] == ["P2", "P3", "P1"]
    assert draft.members[2].flags == ("injection",)
    assert "instruction-like text" in draft.members[2].rationale


def test_rationales_quote_the_evidence_and_preferences_are_reported() -> None:
    draft = _build({"P2": (MET, MET)})

    (entry,) = draft.members
    assert entry.rationale == 'Java: "Built Java services."; Kafka: "Built Kafka services.".'
    assert entry.preferences_met == ("Fintech",)


def test_the_draft_becomes_the_submission_the_recruiter_approves() -> None:
    draft = _build({"P1": (MET, MET), "P2": (MET, UNKNOWN)})

    submission = draft.submission()

    assert submission.profile_ids == ("P1", "P2")
    assert submission.members[0].rationale == draft.members[0].rationale


def test_a_not_found_confirmed_by_the_second_opinion_excludes_the_candidate() -> None:
    from hiresense.shortlist_agent import Standing, standing

    def not_found(decided_by: DecisionSource) -> AssessmentRecord:
        return AssessmentRecord(
            assessment=RequirementAssessment(
                profile_id="P1",
                requirement_id="M2",
                verdict=Verdict.NOT_MET,
                not_met_reason=NotMetReason.NOT_FOUND,
            ),
            decided_by=decided_by,
        )

    met = _record("P1", JAVA, Verdict.MET)
    assert (
        standing((JAVA, KAFKA), [met, not_found(DecisionSource.RULES)]) is Standing.SECOND_OPINION
    )
    confirmed = not_found(DecisionSource.LLM_SECOND_OPINION)
    assert standing((JAVA, KAFKA), [met, confirmed]) is Standing.EXCLUDED


# --- preferences and recruiter feedback ---


def test_a_preference_orders_candidates_but_never_moves_them_between_lists() -> None:
    draft = _build(
        {"P1": (MET, MET), "P2": (MET, UNKNOWN), "P3": (MET, MET)}, fintech=frozenset({"P2", "P3"})
    )

    assert [e.profile_id for e in draft.members] == ["P3", "P1"]
    assert [e.profile_id for e in draft.provisional] == ["P2"]


def test_a_dropped_candidate_is_left_out_and_counted_as_excluded_by_the_recruiter() -> None:
    draft = _build(
        {"P1": (MET, MET), "P3": (MET, MET)},
        adjustments=RankingAdjustments(dropped_ids=("P1",)),
    )

    assert [e.profile_id for e in draft.members] == ["P3"]
    assert draft.exclusion_reasons == {"recruiter_feedback": 1}


def test_a_demoted_candidate_goes_after_everyone_else_in_their_list() -> None:
    draft = _build(
        {"P1": (MET, MET), "P2": (MET, MET), "P3": (MET, MET)},
        adjustments=RankingAdjustments(demoted_ids=("P2",)),
    )

    assert [e.profile_id for e in draft.members] == ["P1", "P3", "P2"]


def test_a_preference_weight_raised_by_feedback_outweighs_another_preference() -> None:
    remote = Requirement.model_validate(
        {"id": "P9", "kind": "preference", "category": "other", "text": "Remote", "source": "brief"}
    )
    records = {
        pid: {
            "M1": _record(pid, JAVA, MET),
            "M2": _record(pid, KAFKA, MET),
            "P1": _record(pid, FINTECH, MET if pid == "A" else UNKNOWN),
            "P9": _record(pid, remote, MET if pid == "B" else UNKNOWN),
        }
        for pid in ("A", "B")
    }
    profiles = {pid: NORMALIZER.normalize(CandidateProfile(id=pid)) for pid in records}

    def order(weights: dict[str, float]) -> list[str]:
        draft = BUILDER.build(
            (JAVA, KAFKA, FINTECH, remote),
            records,
            profiles,
            found_order=["A", "B"],
            stop_reason="done",
            partial=False,
            adjustments=RankingAdjustments(preference_weights=weights),
        )
        return [e.profile_id for e in draft.members]

    assert order({}) == ["A", "B"]
    assert order({"P9": 2.0}) == ["B", "A"]


def test_candidates_waiting_for_a_check_are_listed_apart_from_the_provisional_list() -> None:
    unchecked = {
        "M1": AssessmentRecord(
            assessment=RequirementAssessment(
                profile_id="P9", requirement_id="M1", verdict=Verdict.UNKNOWN
            ),
            decided_by=DecisionSource.UNCHECKED,
        )
    }
    draft = BUILDER.build(
        [JAVA],
        {"P9": unchecked},
        {"P9": NORMALIZER.normalize(CandidateProfile(id="P9", title="Engineer"))},
        found_order=["P9"],
        stop_reason="done",
        partial=False,
    )

    assert draft.unchecked_ids == ("P9",)
    assert draft.provisional == ()
    assert draft.excluded == 0
