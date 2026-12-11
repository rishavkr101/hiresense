"""System-level metrics: one run's lists against the labels, and verdicts against the labels.

Everything here is pure: the evaluation tool runs the systems and passes in what they
produced. Only labelled profiles have a known answer, so list metrics are computed over
the labelled profiles of the brief (the holdout, in the final evaluation).
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from hiresense.evaluation.retrieval_metrics import ndcg_at_k
from hiresense.models import Verdict

STRONG_OR_QUALIFIED = 2  # label grades: 3 strong, 2 qualified, 1 provisional, 0 not qualified
RELEVANT = 1


@dataclass(frozen=True, slots=True)
class SystemRun:
    """What one system produced for one brief, and what it cost."""

    system: str
    brief_id: str
    repeat: int
    seconds: float
    llm_calls: int
    tokens_in: int
    tokens_out: int
    cost_usd: float
    assessed: tuple[str, ...]  # every candidate the system read and judged
    qualified: tuple[str, ...]  # every candidate it found qualified, best first
    shortlist: tuple[str, ...]
    provisional: tuple[str, ...]
    note: str = ""
    unchecked: tuple[str, ...] = ()  # waiting for an LLM check: reported, not excluded


@dataclass(frozen=True, slots=True)
class ListQuality:
    labelled: int  # labelled profiles for the brief
    relevant: int  # of those, grade >= 1
    found: int  # relevant ones the system read and judged at all
    qualified_labelled: int  # labelled grade >= 2
    qualified_found: int  # of those, judged qualified by the system
    shortlisted_labelled: int  # shortlisted profiles that are labelled
    shortlisted_good: int  # of those, grade >= 2
    false_qualified: tuple[str, ...]  # shortlisted, but labelled grade 0 (a failed must-have)
    wrongly_excluded: tuple[str, ...]  # read, labelled grade >= 1, on neither list
    ndcg_at_5: float | None  # the system's order of the labelled profiles it listed
    over_five: bool  # more than five on the shortlist

    @property
    def found_recall(self) -> float | None:
        return self.found / self.relevant if self.relevant else None

    @property
    def qualified_recall(self) -> float | None:
        return self.qualified_found / self.qualified_labelled if self.qualified_labelled else None


def list_quality(run: SystemRun, grades: Mapping[str, int]) -> ListQuality:
    """One run's lists against the labels of its brief (profile id -> grade)."""
    relevant = {pid for pid, grade in grades.items() if grade >= RELEVANT}
    good = {pid for pid, grade in grades.items() if grade >= STRONG_OR_QUALIFIED}
    assessed, qualified = set(run.assessed), set(run.qualified)
    listed = set(run.qualified) | set(run.shortlist) | set(run.provisional) | set(run.unchecked)
    order = [pid for pid in (*run.shortlist, *run.provisional) if pid in grades]
    shortlisted = [pid for pid in run.shortlist if pid in grades]
    return ListQuality(
        labelled=len(grades),
        relevant=len(relevant),
        found=len(relevant & assessed),
        qualified_labelled=len(good),
        qualified_found=len(good & qualified),
        shortlisted_labelled=len(shortlisted),
        shortlisted_good=sum(1 for pid in shortlisted if pid in good),
        false_qualified=tuple(pid for pid in run.shortlist if grades.get(pid) == 0),
        wrongly_excluded=tuple(sorted(pid for pid in relevant & assessed if pid not in listed)),
        ndcg_at_5=ndcg_at_k(order, {pid: float(g) for pid, g in grades.items()}, 5),
        over_five=len(run.shortlist) > 5,
    )


@dataclass(frozen=True, slots=True)
class VerdictCheck:
    """One (candidate, must-have) judged by a system, next to its label."""

    profile_id: str
    requirement_id: str
    system: Verdict
    gold: Verdict
    quote_exact: bool | None = None  # for a "met" with a quote: copied exactly?


@dataclass(frozen=True, slots=True)
class VerdictQuality:
    items: int
    correct: int
    false_met: int  # said met; the label says not met or unknown
    false_not_met: int  # said not met; the label says met or unknown (wrongly excludes)
    met_with_quote: int
    exact_quotes: int
    confusion: dict[str, int] = field(default_factory=dict)  # "gold->system" -> count

    @property
    def accuracy(self) -> float:
        return self.correct / self.items if self.items else math.nan

    @property
    def false_met_rate(self) -> float:
        return self.false_met / self.items if self.items else math.nan

    @property
    def false_not_met_rate(self) -> float:
        return self.false_not_met / self.items if self.items else math.nan

    @property
    def quote_exactness(self) -> float | None:
        return self.exact_quotes / self.met_with_quote if self.met_with_quote else None


def verdict_quality(checks: Iterable[VerdictCheck]) -> VerdictQuality:
    items = list(checks)
    confusion: dict[str, int] = {}
    for check in items:
        key = f"{check.gold.value}->{check.system.value}"
        confusion[key] = confusion.get(key, 0) + 1
    quoted = [c for c in items if c.system is Verdict.MET and c.quote_exact is not None]
    return VerdictQuality(
        items=len(items),
        correct=sum(1 for c in items if c.system is c.gold),
        false_met=sum(1 for c in items if c.system is Verdict.MET and c.gold is not Verdict.MET),
        false_not_met=sum(
            1 for c in items if c.system is Verdict.NOT_MET and c.gold is not Verdict.NOT_MET
        ),
        met_with_quote=len(quoted),
        exact_quotes=sum(1 for c in quoted if c.quote_exact),
        confusion=dict(sorted(confusion.items())),
    )


def percentile(values: Sequence[float], share: float) -> float:
    """The value below which ``share`` of the values fall (nearest rank; no interpolation,
    so with few runs it is an observed value, and the report says how many runs)."""
    if not values:
        return math.nan
    ordered = sorted(values)
    rank = max(1, math.ceil(share * len(ordered)))
    return ordered[rank - 1]


def median(values: Sequence[float]) -> float:
    return statistics.median(values) if values else math.nan
