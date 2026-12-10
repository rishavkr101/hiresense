import math

from hiresense.evaluation import (
    SystemRun,
    VerdictCheck,
    list_quality,
    median,
    percentile,
    verdict_quality,
)
from hiresense.models import Verdict


def _run(**overrides: object) -> SystemRun:
    values: dict[str, object] = {
        "system": "improved",
        "brief_id": "B1",
        "repeat": 1,
        "seconds": 1.0,
        "llm_calls": 0,
        "tokens_in": 0,
        "tokens_out": 0,
        "cost_usd": 0.0,
        "assessed": ("P1", "P2", "P3", "P4"),
        "qualified": ("P1", "P3"),
        "shortlist": ("P1", "P3"),
        "provisional": ("P2",),
    }
    values.update(overrides)
    return SystemRun(**values)  # type: ignore[arg-type]


GRADES = {"P1": 3, "P2": 1, "P3": 0, "P4": 2, "P5": 2}


def test_list_quality_counts_found_qualified_and_mistakes() -> None:
    quality = list_quality(_run(), GRADES)

    assert (quality.relevant, quality.found) == (4, 3)  # P5 was never read
    assert (quality.qualified_labelled, quality.qualified_found) == (3, 1)  # only P1
    assert (quality.shortlisted_labelled, quality.shortlisted_good) == (2, 1)
    assert quality.false_qualified == ("P3",)  # grade 0 on the shortlist
    assert quality.wrongly_excluded == ("P4",)  # read, relevant, on neither list
    assert quality.found_recall == 0.75
    assert not quality.over_five


def test_list_quality_flags_more_than_five_shortlisted() -> None:
    six = tuple(f"P{i}" for i in range(1, 7))
    assert list_quality(_run(shortlist=six, qualified=six), GRADES).over_five


def test_a_perfect_order_has_ndcg_one() -> None:
    run = _run(shortlist=("P1", "P4", "P5"), provisional=("P2",), qualified=("P1", "P4", "P5"))
    assert list_quality(run, GRADES).ndcg_at_5 == 1.0


def test_verdict_quality_separates_the_two_costly_errors() -> None:
    checks = [
        VerdictCheck("P1", "M1", Verdict.MET, Verdict.MET, quote_exact=True),
        VerdictCheck("P1", "M2", Verdict.MET, Verdict.UNKNOWN, quote_exact=False),  # false met
        VerdictCheck("P2", "M1", Verdict.NOT_MET, Verdict.MET),  # wrongly excluded
        VerdictCheck("P2", "M2", Verdict.NOT_MET, Verdict.NOT_MET),
    ]

    quality = verdict_quality(checks)

    assert (quality.items, quality.correct) == (4, 2)
    assert (quality.false_met, quality.false_not_met) == (1, 1)
    assert (quality.met_with_quote, quality.exact_quotes) == (2, 1)
    assert quality.confusion["met->not_met"] == 1


def test_percentile_is_an_observed_value_and_median_is_standard() -> None:
    values = [3.0, 1.0, 2.0, 10.0]
    assert percentile(values, 0.95) == 10.0
    assert percentile(values, 0.5) == 2.0
    assert median(values) == 2.5
    assert math.isnan(percentile([], 0.95))
