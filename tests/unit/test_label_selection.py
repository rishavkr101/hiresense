from __future__ import annotations

from typing import Any

from tools.labelling.select_profiles import (
    PROFILES_PER_BRIEF,
    LookalikeScorer,
    ProfileSelector,
    SelectionReason,
)


def test_lookalike_scorer_counts_whole_words_once() -> None:
    scorer = LookalikeScorer(["java", "kafka", "c++"])
    record = {
        "title": "Java developer",
        "skills": ["JavaScript", "Kafka", "C++"],
        "jobs": [{"description": "More Java and kafka."}],
    }

    # "JavaScript" is not "java"; repeated words count once.
    assert scorer.score(record) == 3


def test_lookalike_scorer_tolerates_messy_records() -> None:
    scorer = LookalikeScorer(["java"])

    assert scorer.score({"id": "P1", "skills": "Java, Go", "jobs": None}) == 1


def _profiles(count: int) -> list[dict[str, Any]]:
    return [{"id": f"P{i:03}", "title": "Java dev" if i % 2 else "Chef"} for i in range(count)]


def test_selection_includes_planted_and_fills_to_the_target() -> None:
    manifest = {
        "planted": [
            {"profile_id": "P001", "brief_id": "B1"},
            {"profile_id": "P002", "brief_id": None},
            {"profile_id": "P003", "brief_id": None},
        ]
    }
    selector = ProfileSelector(_profiles(60), manifest, {"B1": ["java"]}, seed=7)

    (selection,) = selector.select(["B1"])

    reasons = selection.reason_by_profile_id
    assert len(reasons) == PROFILES_PER_BRIEF
    assert reasons["P001"] is SelectionReason.PLANTED
    assert {reasons["P002"], reasons["P003"]} == {SelectionReason.DATA_QUALITY}
    lookalikes = [pid for pid, reason in reasons.items() if reason is SelectionReason.LOOKALIKE]
    assert all(int(pid[1:]) % 2 for pid in lookalikes)  # the Java profiles come first
    assert selector.select(["B1"]) == [selection]  # deterministic
