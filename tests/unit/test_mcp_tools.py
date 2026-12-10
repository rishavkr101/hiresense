"""The MCP server and the agent's client, connected in-process through the real MCP SDK."""

from __future__ import annotations

import pytest
from mcp import Client

from hiresense.mcp_client import ProfileToolsClient, ToolCallFailedError, ToolCallRejectedError
from hiresense.mcp_server import TOOL_NAMES, build_profile_server
from hiresense.models import ShortlistMember, ShortlistSubmission, StepAction
from hiresense.profile_tools import ProfileDocument, ProfileTools, ToolErrorKind
from tests.profile_tools_fixture import KAFKA, ToolsHarness, build_tools_harness

pytestmark = pytest.mark.anyio

SHORTLIST = ShortlistSubmission(members=(ShortlistMember(profile_id="P1", rationale="Kafka"),))


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def harness() -> ToolsHarness:
    return build_tools_harness()


class FlakyProfileTools(ProfileTools):
    """read_profile crashes the first ``failures`` times it is called."""

    def __init__(self, tools: ProfileTools, failures: int) -> None:
        self.__dict__.update(tools.__dict__)
        self.failures_left = failures

    def read_profile(self, profile_id: str) -> ProfileDocument:
        if self.failures_left > 0:
            self.failures_left -= 1
            raise RuntimeError("database is locked")
        return super().read_profile(profile_id)


class RecordedWaits:
    def __init__(self) -> None:
        self.seconds: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.seconds.append(seconds)


async def test_an_independent_client_can_list_and_call_the_tools(harness: ToolsHarness) -> None:
    """Design test 28 (in-process; the stdio version is in tests/integration)."""
    async with Client(build_profile_server(harness.tools)) as client:
        listed = await client.list_tools()
        found = await client.call_tool("search_profiles", {"query": "Java Kafka", "top_k": 2})

    assert sorted(tool.name for tool in listed.tools) == sorted(TOOL_NAMES)
    assert not found.is_error
    assert len(found.structured_content["hits"]) == 2


async def test_save_without_a_valid_token_is_refused_by_the_server(harness: ToolsHarness) -> None:
    """Design test 19: the gate is inside the MCP server, so no caller can skip it."""
    run_id = harness.start_run()
    shortlist = SHORTLIST.model_dump(mode="json")
    async with Client(build_profile_server(harness.tools)) as client:
        for token in ("", "forged"):
            refused = await client.call_tool(
                "save_shortlist",
                {"run_id": run_id, "approval_token": token, "shortlist": shortlist},
            )
            assert refused.is_error
            assert "[refused]" in refused.content[0].text  # type: ignore[union-attr]

    assert harness.shortlists.for_run(run_id) == []


async def test_the_client_returns_typed_results_and_records_each_call(
    harness: ToolsHarness,
) -> None:
    run_id = harness.start_run()
    async with ProfileToolsClient.connect(
        build_profile_server(harness.tools), harness.recorder
    ) as client:
        found = await client.search_profiles(run_id, "Java Kafka", top_k=3, strategy="strict")
        document = await client.read_profile(run_id, "P1")

    search_step, read_step = harness.steps.for_run(run_id)
    assert isinstance(search_step.output, dict)
    assert search_step.output["result"] == {
        "hit_ids": [hit.id for hit in found.hits],
        "screened_out": 0,
        "thin_profile_ids": list(found.thin_profile_ids),
    }
    assert (search_step.action, search_step.strategy) == (StepAction.SEARCH_PROFILES, "strict")
    assert document.profile.jobs[0].description == KAFKA
    assert read_step.action is StepAction.READ_PROFILE
    assert KAFKA not in str(read_step.output)  # the trace never holds profile text


async def test_a_saved_shortlist_keeps_the_token_out_of_the_trace(harness: ToolsHarness) -> None:
    run_id = harness.start_run()
    token = harness.approve(run_id, SHORTLIST)
    async with ProfileToolsClient.connect(
        build_profile_server(harness.tools), harness.recorder
    ) as client:
        receipt = await client.save_shortlist(run_id, token, SHORTLIST)

    (step,) = harness.steps.for_run(run_id)
    assert receipt.member_ids == ("P1",)
    assert token not in str(step.input)
    assert len(harness.shortlists.for_run(run_id)) == 1


async def test_a_refusal_is_not_retried(harness: ToolsHarness) -> None:
    run_id = harness.start_run()
    waits = RecordedWaits()
    async with ProfileToolsClient.connect(
        build_profile_server(harness.tools), harness.recorder, sleep=waits
    ) as client:
        with pytest.raises(ToolCallRejectedError) as rejected:
            await client.save_shortlist(run_id, "forged", SHORTLIST)

    assert rejected.value.kind is ToolErrorKind.REFUSED
    assert waits.seconds == []
    (step,) = harness.steps.for_run(run_id)
    assert step.output == {"attempts": 1, "rejected": "refused"}
    assert step.error is not None


async def test_a_passing_failure_is_retried_with_growing_waits(harness: ToolsHarness) -> None:
    run_id = harness.start_run()
    waits = RecordedWaits()
    flaky = FlakyProfileTools(harness.tools, failures=2)
    async with ProfileToolsClient.connect(
        build_profile_server(flaky), harness.recorder, sleep=waits, first_wait_seconds=0.5
    ) as client:
        document = await client.read_profile(run_id, "P1")

    assert document.profile.id == "P1"
    assert waits.seconds == [0.5, 1.0]
    (step,) = harness.steps.for_run(run_id)
    assert isinstance(step.output, dict)
    assert step.output["attempts"] == 3
    assert "after 3 attempts" in step.decision


async def test_a_tool_that_keeps_failing_is_logged_and_the_run_goes_on(
    harness: ToolsHarness,
) -> None:
    """Design test 23: MCP tool failure -> retried, logged, run continues."""
    run_id = harness.start_run()
    flaky = FlakyProfileTools(harness.tools, failures=10)
    async with ProfileToolsClient.connect(
        build_profile_server(flaky), harness.recorder, sleep=RecordedWaits(), attempts=3
    ) as client:
        with pytest.raises(ToolCallFailedError) as failed:
            await client.read_profile(run_id, "P1")
        found = await client.search_profiles(run_id, "Java Kafka")  # the run carries on

    assert len(failed.value.errors) == 3
    failed_step, next_step = harness.steps.for_run(run_id)
    assert failed_step.error is not None
    assert "failed after 3 attempts; run continues" in failed_step.decision
    assert next_step.error is None
    assert found.hits
    assert harness.runs.get(run_id).usage.steps == 2
