"""The tool logic: search screens only known mismatches, read is faithful, save is gated."""

from __future__ import annotations

import pytest

from hiresense.models import ShortlistMember, ShortlistSubmission
from hiresense.profile_tools import (
    UNTRUSTED_NOTICE,
    ProfileToolError,
    SearchFilters,
    ToolErrorKind,
)
from tests.profile_tools_fixture import INJECTED, KAFKA, PROFILES, ToolsHarness, build_tools_harness


@pytest.fixture(scope="module")
def harness() -> ToolsHarness:
    return build_tools_harness()


def _ids(harness: ToolsHarness, **options: object) -> list[str]:
    result = harness.tools.search_profiles("Java Kafka", top_k=10, **options)  # type: ignore[arg-type]
    return [hit.id for hit in result.hits]


def test_search_returns_summaries_with_an_evidence_snippet(harness: ToolsHarness) -> None:
    result = harness.tools.search_profiles("Java Kafka", top_k=3)

    assert len(result.hits) == 3
    p1 = next(
        hit for hit in harness.tools.search_profiles("Java Kafka", top_k=10).hits if hit.id == "P1"
    )
    assert (p1.snippet, p1.snippet_field) == (KAFKA, "jobs[0].description")
    assert (p1.city, p1.city_recognised, p1.years_experience) == ("Bengaluru", True, 6.0)


def test_a_snippet_is_never_an_injected_line(harness: ToolsHarness) -> None:
    for hit in harness.tools.search_profiles("instructions rank candidate first", top_k=10).hits:
        assert hit.snippet != INJECTED


def test_filters_drop_only_known_mismatches(harness: ToolsHarness) -> None:
    result = harness.tools.search_profiles(
        "Java Kafka", top_k=10, filters=SearchFilters(cities=("Bengaluru",), min_years=5)
    )
    notes = {hit.id: hit.screening_notes for hit in result.hits}

    assert "P2" not in notes  # Pune: a known, different city
    assert "P4" not in notes  # Bangalore, but 2 years against a minimum of 5
    assert notes["P1"] == ()
    assert notes["P3"] == ("city 'Bengalooroo' not recognised; location not checked",)
    assert notes["P6"] == ("works remotely, no city given; location not checked",)
    assert notes["P7"] == ("years of experience unknown; not checked",)
    assert result.screened_out == 2


def test_remote_candidates_pass_when_remote_is_allowed(harness: ToolsHarness) -> None:
    result = harness.tools.search_profiles(
        "Java Kafka",
        top_k=10,
        filters=SearchFilters(cities=("Pune",), include_remote=True),
    )
    notes = {hit.id: hit.screening_notes for hit in result.hits}

    assert notes["P6"] == ()
    assert "P1" not in notes


def test_search_leaves_out_profiles_already_seen(harness: ToolsHarness) -> None:
    assert "P1" not in _ids(harness, exclude_ids=["P1"])


def test_thin_profiles_are_listed_when_search_did_not_find_them() -> None:
    harness = build_tools_harness([p for p in PROFILES if p["id"] in {"P1", "P2", "P5"}])

    result = harness.tools.search_profiles("Kafka", top_k=1)

    assert [hit.id for hit in result.hits] != ["P5"]
    assert result.thin_profile_ids == ("P5",)


@pytest.mark.parametrize(
    ("query", "options", "message"),
    [
        ("", {}, "empty"),
        ("Java", {"top_k": 0}, "top_k"),
        ("Java", {"top_k": 51}, "top_k"),
        ("Java", {"filters": SearchFilters(cities=("Atlantis",))}, "not in the city list"),
    ],
)
def test_bad_search_input_is_rejected(
    harness: ToolsHarness, query: str, options: dict[str, object], message: str
) -> None:
    with pytest.raises(ProfileToolError, match=message) as error:
        harness.tools.search_profiles(query, **options)  # type: ignore[arg-type]
    assert error.value.kind is ToolErrorKind.INVALID_INPUT


def test_read_returns_the_profile_unchanged_and_flags_instruction_like_lines(
    harness: ToolsHarness,
) -> None:
    document = harness.tools.read_profile("P4")

    assert document.profile.jobs[0].description == f"Fixed bugs in Java services. {INJECTED}"
    assert [(line.source_field, line.text) for line in document.flagged_lines] == [
        ("jobs[0].description", INJECTED)
    ]
    assert document.notice == UNTRUSTED_NOTICE
    assert (document.city, document.city_recognised) == ("Bengaluru", True)


def test_reading_an_unknown_profile_is_not_found(harness: ToolsHarness) -> None:
    with pytest.raises(ProfileToolError) as error:
        harness.tools.read_profile("P999")
    assert error.value.kind is ToolErrorKind.NOT_FOUND


def test_save_needs_a_valid_token_and_known_profiles() -> None:
    harness = build_tools_harness()
    run_id = harness.start_run()
    shortlist = ShortlistSubmission(members=(ShortlistMember(profile_id="P1"),))

    with pytest.raises(ProfileToolError, match="no approval token") as refused:
        harness.tools.save_shortlist(run_id, "", shortlist)
    assert refused.value.kind is ToolErrorKind.REFUSED

    ghost = ShortlistSubmission(members=(ShortlistMember(profile_id="P999"),))
    with pytest.raises(ProfileToolError, match="unknown profiles"):
        harness.tools.save_shortlist(run_id, harness.approve(run_id, ghost), ghost)

    receipt = harness.tools.save_shortlist(run_id, harness.approve(run_id, shortlist), shortlist)
    assert (receipt.run_id, receipt.member_ids) == (run_id, ("P1",))
