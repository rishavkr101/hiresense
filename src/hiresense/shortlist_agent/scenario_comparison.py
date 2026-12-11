"""Two scenarios side by side: one requirement as a must-have, and as a preference.

When a must-have change is proposed (by the agent on a hard-to-fill brief, or by the
recruiter's feedback), the recruiter sees what each choice means before and after deciding:
who qualifies in each scenario, who qualifies in both, and what each extra candidate gives
up. Nothing is searched or changed to build it: it re-reads the verdicts the run already
has, over everyone assessed, so both scenarios are judged on the same people. Applying the
change still needs the recruiter's approval.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

from hiresense.models import AssessmentRecord, Requirement, Verdict
from hiresense.shortlist_agent.candidate_standing import Standing, standings, verdicts_by_candidate

type ChangeDecision = Literal["awaiting the recruiter", "approved", "declined"]


class ScenarioOutcome(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    must_haves: tuple[str, ...]
    qualified: tuple[str, ...]  # in the order they were found
    provisional: tuple[str, ...]


class TradeOff(BaseModel):
    """What a candidate who qualifies only with the requirement relaxed is missing."""

    model_config = ConfigDict(frozen=True)

    profile_id: str
    gives_up: str  # the requirement's text
    verdict: Verdict  # not met, or unknown
    reason: str | None  # why not met, when known (e.g. "not_found", "adjacent")


class ScenarioComparison(BaseModel):
    model_config = ConfigDict(frozen=True)

    requirement_id: str
    requirement: str
    decision: ChangeDecision
    strict: ScenarioOutcome
    relaxed: ScenarioOutcome
    in_both: tuple[str, ...]
    only_relaxed: tuple[str, ...]
    trade_offs: tuple[TradeOff, ...]
    summary: str


def compare_scenarios(
    requirements: Sequence[Requirement],
    target_id: str,
    records: Iterable[AssessmentRecord],
    found_order: Sequence[str],
    *,
    decision: ChangeDecision,
    left_out: Iterable[str] = (),
) -> ScenarioComparison | None:
    """Strict (the target is a must-have) against relaxed (it is a preference).

    ``requirements`` are the run's current ones, whichever kind the target has now.
    ``left_out``: candidates the recruiter dropped, in neither scenario. ``None`` when no
    one has a verdict on the target yet (a brand-new requirement nobody was checked on).
    """
    current = list(records)
    target = next((r for r in requirements if r.id == target_id), None)
    if target is None or not any(r.assessment.requirement_id == target_id for r in current):
        return None
    others = [r for r in requirements if r.is_must_have and r.id != target_id]
    dropped = set(left_out)
    order = [pid for pid in dict.fromkeys(found_order) if pid not in dropped]

    strict = _outcome(f"A: {target.text!r} as a must-have", [*others, target], current, order)
    relaxed = _outcome(f"B: {target.text!r} as a preference", others, current, order)
    in_both = tuple(pid for pid in strict.qualified if pid in set(relaxed.qualified))
    only_relaxed = tuple(pid for pid in relaxed.qualified if pid not in set(strict.qualified))
    by_candidate = verdicts_by_candidate(current)
    trade_offs = tuple(
        TradeOff(
            profile_id=pid,
            gives_up=target.text,
            verdict=record.assessment.verdict,
            reason=(
                str(record.assessment.not_met_reason) if record.assessment.not_met_reason else None
            ),
        )
        for pid in only_relaxed
        if (record := by_candidate.get(pid, {}).get(target_id)) is not None
    )
    return ScenarioComparison(
        requirement_id=target_id,
        requirement=target.text,
        decision=decision,
        strict=strict,
        relaxed=relaxed,
        in_both=in_both,
        only_relaxed=only_relaxed,
        trade_offs=trade_offs,
        summary=_summary(target.text, strict, relaxed, only_relaxed, decision),
    )


def _outcome(
    name: str,
    must_haves: Sequence[Requirement],
    records: Sequence[AssessmentRecord],
    order: Sequence[str],
) -> ScenarioOutcome:
    places: Mapping[str, Standing] = standings(must_haves, records)
    return ScenarioOutcome(
        name=name,
        must_haves=tuple(r.text for r in must_haves),
        qualified=tuple(pid for pid in order if places.get(pid) is Standing.QUALIFIED),
        provisional=tuple(
            pid
            for pid in order
            if places.get(pid)
            in (Standing.PROVISIONAL, Standing.SECOND_OPINION, Standing.UNCHECKED)
        ),
    )


def _summary(
    requirement: str,
    strict: ScenarioOutcome,
    relaxed: ScenarioOutcome,
    only_relaxed: Sequence[str],
    decision: ChangeDecision,
) -> str:
    gained = len(only_relaxed)
    text = (
        f"With {requirement!r} as a must-have, {len(strict.qualified)} qualify; as a "
        f"preference, {len(relaxed.qualified)} do"
    )
    text += (
        f" ({gained} more, each without confirmed evidence of it)." if gained else " (no change)."
    )
    applying = {
        "awaiting the recruiter": "Applying the change needs the recruiter's approval.",
        "approved": "The recruiter approved the change.",
        "declined": "The recruiter declined the change; the requirements stay as they were.",
    }[decision]
    return f"{text} {applying}"
