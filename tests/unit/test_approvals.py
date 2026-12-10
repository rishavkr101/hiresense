"""Approval tokens: single use, one run, one exact shortlist, limited life, never stored."""

from __future__ import annotations

import pytest

from hiresense.models import ShortlistMember, ShortlistSubmission
from hiresense.storage import ApprovalRefusedError, RunNotFoundError
from tests.profile_tools_fixture import ToolsHarness, build_tools_harness

SHORTLIST = ShortlistSubmission(
    members=(ShortlistMember(profile_id="P1", rationale="Kafka in production"),),
    provisional=(ShortlistMember(profile_id="P3"),),
)


@pytest.fixture
def harness() -> ToolsHarness:
    return build_tools_harness()


def test_an_approved_shortlist_is_saved_once(harness: ToolsHarness) -> None:
    run_id = harness.start_run()
    token = harness.approve(run_id, SHORTLIST)

    saved = harness.shortlists.save_approved(run_id, token, SHORTLIST)

    assert harness.shortlists.for_run(run_id) == [saved]
    with pytest.raises(ApprovalRefusedError, match="already been used"):
        harness.shortlists.save_approved(run_id, token, SHORTLIST)
    assert len(harness.shortlists.for_run(run_id)) == 1


@pytest.mark.parametrize(
    ("token", "reason"),
    [("", "no approval token"), ("made-up-token", "not valid")],
)
def test_a_missing_or_made_up_token_is_refused(
    harness: ToolsHarness, token: str, reason: str
) -> None:
    run_id = harness.start_run()
    harness.approve(run_id, SHORTLIST)

    with pytest.raises(ApprovalRefusedError, match=reason):
        harness.shortlists.save_approved(run_id, token, SHORTLIST)
    assert harness.shortlists.for_run(run_id) == []


def test_a_token_works_only_for_its_own_run(harness: ToolsHarness) -> None:
    approved_run, other_run = harness.start_run(), harness.start_run()
    token = harness.approve(approved_run, SHORTLIST)

    with pytest.raises(ApprovalRefusedError, match="another run"):
        harness.shortlists.save_approved(other_run, token, SHORTLIST)


def test_a_changed_shortlist_is_refused_and_the_token_stays_usable(harness: ToolsHarness) -> None:
    run_id = harness.start_run()
    token = harness.approve(run_id, SHORTLIST)
    swapped = SHORTLIST.model_copy(update={"members": (ShortlistMember(profile_id="P6"),)})

    with pytest.raises(ApprovalRefusedError, match="differs from the one the recruiter approved"):
        harness.shortlists.save_approved(run_id, token, swapped)
    harness.shortlists.save_approved(run_id, token, SHORTLIST)  # a refusal spends nothing


def test_even_a_changed_rationale_counts_as_a_different_shortlist() -> None:
    reworded = SHORTLIST.model_copy(
        update={"members": (ShortlistMember(profile_id="P1", rationale="Strong fit"),)}
    )
    assert reworded.fingerprint() != SHORTLIST.fingerprint()
    assert SHORTLIST.model_copy().fingerprint() == SHORTLIST.fingerprint()


def test_a_token_expires(harness: ToolsHarness) -> None:
    run_id = harness.start_run()
    token = harness.approve(run_id, SHORTLIST)
    harness.clock.advance(24 * 3600)

    with pytest.raises(ApprovalRefusedError, match="expired"):
        harness.shortlists.save_approved(run_id, token, SHORTLIST)


def test_only_a_hash_of_the_token_is_stored(harness: ToolsHarness) -> None:
    run_id = harness.start_run()
    token = harness.approve(run_id, SHORTLIST)

    rows = harness.runs._database.query("SELECT * FROM approvals")
    stored = " ".join(str(value) for row in rows for value in tuple(row))
    assert token not in stored


def test_approving_needs_an_existing_run(harness: ToolsHarness) -> None:
    with pytest.raises(RunNotFoundError):
        harness.approve("run_that_does_not_exist", SHORTLIST)


def test_a_shortlist_has_at_most_five_members_each_named_once() -> None:
    with pytest.raises(ValueError, match="at most 5"):
        ShortlistSubmission(members=tuple(ShortlistMember(profile_id=f"P{i}") for i in range(6)))
    with pytest.raises(ValueError, match="only once"):
        ShortlistSubmission(
            members=(ShortlistMember(profile_id="P1"),),
            provisional=(ShortlistMember(profile_id="P1"),),
        )
