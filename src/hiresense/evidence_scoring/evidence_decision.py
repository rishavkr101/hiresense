"""The rubric as code: from what a profile says to a verdict, a quote, flags and a reason.

The rules, in the order they are applied:

1. **Shown** (named in a job, or in the summary with an action word):
   - a team size the requirement names but the profile doesn't state → **unknown**;
     a stated size below it → **not met** (team too small);
   - years the requirement names ("2+ years managing") that the evidence's jobs don't
     cover → **unknown** when some of those jobs' dates are missing; **not met, not found**
     when the profile's other described jobs could make up the gap (the shortfall rests on
     wording the rules didn't recognise, so the second opinion may still confirm it);
     otherwise **not met** (too few years);
   - otherwise **met**, quoting the best sentence (flagged "stale" if the most recent such
     job ended more than 5 years ago). Shown only in a self-assessing summary → **unknown**.
2. **Not shown:**
   - only an adjacent skill → **not met**, flagged "adjacent";
   - only weak wording ("exposure to") → **not met**;
   - only unverifiable evidence (an arXiv preprint) or only a claim (skills list, headline,
     summary) → **unknown**;
   - no job descriptions at all → **unknown**: absence can't be judged;
   - jobs described and none shows it → **not met**, reason ``not_found``.

Order matters: "not met" is reached only when no rule above found a reason for doubt,
because a false exclusion is the costliest mistake. ``not_found`` is the one "not met" that
rests on absence rather than on something the profile says, so it is the one a later check
(the LLM confirming a paraphrase) may overturn.
"""

from __future__ import annotations

from dataclasses import dataclass

from hiresense.evidence_scoring.evidence_lexicon import MODERATE_ACTION
from hiresense.evidence_scoring.evidence_matching import EvidenceFindings, SentenceMatch
from hiresense.models import AssessmentFlag, NotMetReason, Verdict


@dataclass(frozen=True, slots=True)
class Decision:
    verdict: Verdict
    quoted: SentenceMatch | None
    flags: tuple[AssessmentFlag, ...] = ()
    not_met_reason: NotMetReason | None = None


def decide(findings: EvidenceFindings) -> Decision:
    base_flags = (AssessmentFlag.INJECTION,) if findings.injected_mention else ()

    def decision(
        verdict: Verdict,
        quoted: SentenceMatch | None,
        *flags: AssessmentFlag,
        reason: NotMetReason | None = None,
    ) -> Decision:
        return Decision(verdict, quoted, (*base_flags, *flags), reason)

    evidence = findings.evidence()
    if evidence:
        best = evidence[0]
        if findings.required_team_size is not None:
            sizes = [m.team_size for m in evidence if m.team_size is not None]
            if not sizes:
                return decision(Verdict.UNKNOWN, best)
            if max(sizes) < findings.required_team_size:
                return decision(Verdict.NOT_MET, best, reason=NotMetReason.TEAM_TOO_SMALL)
        if (
            findings.required_months is not None
            and findings.evidence_months < findings.required_months
        ):
            if not findings.evidence_dates_complete:
                return decision(Verdict.UNKNOWN, best)
            if findings.described_months >= findings.required_months:
                return decision(Verdict.NOT_MET, None, reason=NotMetReason.NOT_FOUND)
            return decision(Verdict.NOT_MET, best, reason=NotMetReason.TOO_FEW_YEARS_DOING_IT)
        if best.in_work_text or best.action >= MODERATE_ACTION:
            stale = (AssessmentFlag.STALE,) if findings.stale else ()
            return decision(Verdict.MET, best, *stale)
        return decision(Verdict.UNKNOWN, best)  # only a self-assessing summary line

    adjacent = findings.first(lambda m: m.adjacent)
    if adjacent is not None:
        return decision(
            Verdict.NOT_MET, adjacent, AssessmentFlag.ADJACENT, reason=NotMetReason.ADJACENT_SKILL
        )
    weak = findings.first(lambda m: m.mentions and m.weak)
    if weak is not None:
        return decision(Verdict.NOT_MET, weak, reason=NotMetReason.WEAK_WORDING)
    unverified = findings.first(lambda m: m.unverified)
    if unverified is not None:
        return decision(Verdict.UNKNOWN, unverified)
    claim = findings.first(lambda m: m.is_claim)
    if claim is not None:
        return decision(Verdict.UNKNOWN, claim)
    if not findings.has_work_text:
        return decision(Verdict.UNKNOWN, None)
    return decision(Verdict.NOT_MET, None, reason=NotMetReason.NOT_FOUND)
