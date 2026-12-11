"""From everyone's verdicts to the draft shortlist and provisional list.

- Shortlist: at most five candidates who meet every must-have.
- Provisional: nothing failed, something still unknown (including "not found" cases the LLM
  did not check), at most ``max_provisional``.
- Within each list, candidates with fewer must-haves still unconfirmed come first (on the
  shortlist that is everyone), then those meeting more preferences (each preference counts
  1, or more when the recruiter asked for it), then the cross-encoder orders them by how
  strongly their work text shows the must-haves; without it, they keep the order found.
  Preferences only order: they never move anyone between lists.
- Recruiter feedback: dropped candidates are left out of both lists (counted as excluded,
  reason "recruiter_feedback"); demoted ones go after everyone else in their list.
- A candidate whose profile contains instruction-like text is never moved up for it: they
  go after everyone else in their list, flagged, so a person looks at them deliberately.
  The injected lines themselves were never evidence (the scorer drops them).
- Rationales here are built from the verified quotes only (no LLM yet).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Final

from hiresense.models import (
    MAX_SHORTLIST_MEMBERS,
    AssessmentFlag,
    AssessmentRecord,
    Requirement,
    RequirementKind,
    Verdict,
)
from hiresense.profile_normalization import NormalizedProfile
from hiresense.ranking import EvidenceReranker
from hiresense.shortlist_agent.agent_memory import (
    DraftShortlist,
    EvidenceLine,
    RankingAdjustments,
    ShortlistEntry,
)
from hiresense.shortlist_agent.candidate_standing import Standing, standing

_QUOTE_LENGTH: Final = 110
DROPPED_BY_RECRUITER: Final = "recruiter_feedback"


class ShortlistBuilder:
    def __init__(self, reranker: EvidenceReranker, *, max_provisional: int = 10) -> None:
        self._reranker = reranker
        self._max_provisional = max_provisional

    def build(
        self,
        requirements: Sequence[Requirement],
        records: Mapping[str, Mapping[str, AssessmentRecord]],
        profiles: Mapping[str, NormalizedProfile],
        *,
        found_order: Sequence[str],
        stop_reason: str,
        partial: bool,
        adjustments: RankingAdjustments | None = None,
    ) -> DraftShortlist:
        adjust = adjustments or RankingAdjustments()
        must_haves = [r for r in requirements if r.is_must_have]
        places: dict[Standing, list[str]] = {s: [] for s in Standing}
        reasons: Counter[str] = Counter()
        for profile_id in found_order:
            if profile_id in adjust.dropped_ids:
                places[Standing.EXCLUDED].append(profile_id)
                reasons[DROPPED_BY_RECRUITER] += 1
                continue
            verdicts = records.get(profile_id, {})
            place = standing(must_haves, verdicts.values())
            # Waiting for a check that hasn't happened: reported apart, never silently dropped.
            places[Standing.UNCHECKED if place is Standing.SECOND_OPINION else place].append(
                profile_id
            )
            if place is Standing.EXCLUDED:
                reasons.update(
                    str(r.assessment.not_met_reason)
                    for r in verdicts.values()
                    if r.assessment.verdict is Verdict.NOT_MET
                    and r.assessment.requirement_id in {m.id for m in must_haves}
                )

        qualified = self._ordered(
            places[Standing.QUALIFIED], requirements, records, profiles, adjust
        )
        provisional = self._ordered(
            places[Standing.PROVISIONAL], requirements, records, profiles, adjust
        )
        members = [
            self._entry(pid, rank, "qualified", requirements, records, profiles, strength)
            for rank, (pid, strength) in enumerate(qualified[:MAX_SHORTLIST_MEMBERS], start=1)
        ]
        waiting = [
            self._entry(pid, rank, "provisional", requirements, records, profiles, strength)
            for rank, (pid, strength) in enumerate(provisional[: self._max_provisional], start=1)
        ]
        return DraftShortlist(
            members=tuple(members),
            provisional=tuple(waiting),
            more_qualified_ids=tuple(pid for pid, _ in qualified[MAX_SHORTLIST_MEMBERS:]),
            unchecked_ids=tuple(places[Standing.UNCHECKED]),
            assessed=len(found_order),
            excluded=len(places[Standing.EXCLUDED]),
            exclusion_reasons=dict(reasons.most_common()),
            stop_reason=stop_reason,
            partial=partial,
        )

    def _ordered(
        self,
        profile_ids: Sequence[str],
        requirements: Sequence[Requirement],
        records: Mapping[str, Mapping[str, AssessmentRecord]],
        profiles: Mapping[str, NormalizedProfile],
        adjust: RankingAdjustments,
    ) -> list[tuple[str, float | None]]:
        """Fewest must-haves still unconfirmed first, then most preference weight met, then
        strongest evidence; demoted candidates, then those with instruction-like text, last.
        ``sorted`` is stable, so ties keep the reranker's order (the order found, without
        the cross-encoder)."""
        must_haves = [r for r in requirements if r.is_must_have]
        preferences = [r for r in requirements if r.kind is RequirementKind.PREFERENCE]
        ranked = self._reranker.rerank([profiles[pid] for pid in profile_ids], must_haves)
        order = [(r.candidate.id, r.strength) for r in ranked]

        def unconfirmed(profile_id: str) -> int:
            verdicts = records.get(profile_id, {})
            return sum(
                1
                for requirement in must_haves
                if (record := verdicts.get(requirement.id)) is None
                or record.assessment.verdict is not Verdict.MET
            )

        def preference_weight(profile_id: str) -> float:
            verdicts = records.get(profile_id, {})
            return sum(
                adjust.weight(requirement.id)
                for requirement in preferences
                if (record := verdicts.get(requirement.id)) is not None
                and record.assessment.verdict is Verdict.MET
            )

        return sorted(
            order,
            key=lambda item: (
                _has_injection(records.get(item[0], {})),
                item[0] in adjust.demoted_ids,
                unconfirmed(item[0]),
                -preference_weight(item[0]),
            ),
        )

    def _entry(
        self,
        profile_id: str,
        rank: int,
        place: str,
        requirements: Sequence[Requirement],
        records: Mapping[str, Mapping[str, AssessmentRecord]],
        profiles: Mapping[str, NormalizedProfile],
        strength: float | None,
    ) -> ShortlistEntry:
        verdicts = records.get(profile_id, {})
        profile = profiles[profile_id]
        evidence: list[EvidenceLine] = []
        unconfirmed: list[str] = []
        preferences: list[str] = []
        for requirement in requirements:
            record = verdicts.get(requirement.id)
            if record is None:
                continue
            assessment = record.assessment
            if not requirement.is_must_have:
                if assessment.verdict is Verdict.MET:
                    preferences.append(requirement.text)
                continue
            if assessment.verdict is Verdict.MET and assessment.evidence is not None:
                evidence.append(
                    EvidenceLine(
                        requirement_id=requirement.id,
                        requirement=requirement.text,
                        quote=assessment.evidence.quote,
                        source_field=assessment.evidence.source_field,
                        decided_by=record.decided_by.value,
                    )
                )
            else:
                unconfirmed.append(requirement.text)
        flags = sorted({flag.value for r in verdicts.values() for flag in r.assessment.flags})
        return ShortlistEntry(
            profile_id=profile_id,
            rank=rank,
            standing="qualified" if place == "qualified" else "provisional",
            title=profile.profile.title,
            city=profile.location.city,
            strength=strength,
            evidence=tuple(evidence),
            unconfirmed=tuple(unconfirmed),
            preferences_met=tuple(preferences),
            flags=tuple(flags),
            rationale=_rationale(evidence, unconfirmed, flags),
        )


def _has_injection(verdicts: Mapping[str, AssessmentRecord]) -> bool:
    return any(AssessmentFlag.INJECTION in r.assessment.flags for r in verdicts.values())


def _rationale(
    evidence: Sequence[EvidenceLine], unconfirmed: Sequence[str], flags: Sequence[str]
) -> str:
    """A rationale from verified quotes only: nothing here is the system's own claim."""
    parts = [f'{line.requirement}: "{_short(line.quote)}"' for line in evidence]
    text = "; ".join(parts) + "." if parts else "No must-have confirmed yet."
    if unconfirmed:
        text += f" Not yet confirmed: {', '.join(unconfirmed)}."
    if AssessmentFlag.INJECTION.value in flags:
        text += " The profile contains instruction-like text, which was ignored."
    return text


def _short(quote: str) -> str:
    return quote if len(quote) <= _QUOTE_LENGTH else quote[: _QUOTE_LENGTH - 1].rstrip() + "…"
