"""The HTTP API end to end: real agent, real dataset, mock LLM, MCP server in-process.

Design tests 6 and 7 (pause and resume over HTTP), 20 (a must-have change needs approval)
and 21 (a duplicate POST /runs returns the same run without running again).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from hiresense.api import create_app
from hiresense.container import Container
from hiresense.mcp_client import ProfileToolsClient
from hiresense.mcp_server import build_profile_server
from tests.agent_fixture import ROOT, build_container

BRIEFS = {b["id"]: b["text"] for b in json.loads((ROOT / "data" / "briefs.json").read_text())}
B2_ANSWERS = [
    "An engineer who builds machine-learning or LLM-powered features and ships them to "
    "production. Pure reporting or BI work does not count.",
    "Bengaluru only.",
    "3 or more years of experience.",
    "No specific tool is required.",
]


def _client(container: Container) -> TestClient:
    def in_process() -> AbstractAsyncContextManager[ProfileToolsClient]:
        server = build_profile_server(container.profile_tools)
        return ProfileToolsClient.connect(server, container.trace_recorder)

    return TestClient(create_app(container, connect_tools=in_process))


@pytest.fixture
def container() -> Container:
    return build_container()


@pytest.fixture
def api(container: Container) -> Iterator[TestClient]:
    with _client(container) as client:
        yield client


def _start(api: TestClient, brief_id: str, **headers: str) -> Any:
    response = api.post(
        "/runs", json={"brief_text": BRIEFS[brief_id], "brief_id": brief_id}, headers=headers
    )
    assert response.status_code == 201, response.text
    return response.json()


def _actions(api: TestClient, run_id: str) -> list[str]:
    trace = api.get(f"/runs/{run_id}/trace").json()
    return [step["action"] for step in trace]


# --- the happy path ---


def test_a_run_works_until_the_draft_and_says_what_can_be_done_next(api: TestClient) -> None:
    run = _start(api, "B5")

    assert run["status"] == "awaiting_approval"
    assert run["next_actions"] == [
        f"POST /runs/{run['run_id']}/approve",
        f"POST /runs/{run['run_id']}/refine",
        f"POST /runs/{run['run_id']}/reject",
    ]
    assert {r["category"] for r in run["requirements"]} >= {"location", "years", "skill"}
    results = api.get(f"/runs/{run['run_id']}/results").json()
    assert 1 <= len(results["results"]["members"]) <= 5
    assert all(m["evidence"] for m in results["results"]["members"])


def test_approving_saves_the_shortlist_through_the_profile_server(api: TestClient) -> None:
    run_id = _start(api, "B5")["run_id"]

    saved = api.post(f"/runs/{run_id}/approve")

    assert saved.status_code == 200, saved.text
    assert saved.json()["status"] == "saved"
    assert saved.json()["saved_shortlist_id"]
    actions = _actions(api, run_id)
    assert actions[-2:] == ["approve_shortlist", "save_shortlist"]
    assert api.post(f"/runs/{run_id}/approve").status_code == 409  # already saved


def test_the_approval_token_never_appears_in_the_trace(api: TestClient) -> None:
    run_id = _start(api, "B5")["run_id"]
    api.post(f"/runs/{run_id}/approve")

    (save,) = [
        s for s in api.get(f"/runs/{run_id}/trace").json() if s["action"] == "save_shortlist"
    ]

    assert save["input"]["approval_token"] == "[redacted]"


def test_rejecting_ends_the_run_with_the_reason(api: TestClient) -> None:
    run_id = _start(api, "B5")["run_id"]

    rejected = api.post(f"/runs/{run_id}/reject", json={"reason": "Need deeper on-call work"})

    assert rejected.json()["status"] == "rejected"
    assert rejected.json()["next_actions"] == []
    assert api.post(f"/runs/{run_id}/approve").status_code == 409


# --- pausing for the recruiter ---


def test_a_vague_brief_pauses_with_questions_before_any_search(api: TestClient) -> None:
    """Design test 6, over HTTP."""
    run = _start(api, "B2")

    assert run["status"] == "awaiting_clarification"
    assert run["clarifying_questions"]
    assert run["next_actions"] == [f"POST /runs/{run['run_id']}/clarify"]
    assert "search_profiles" not in _actions(api, run["run_id"])


def test_answering_resumes_the_run_from_its_saved_state(api: TestClient) -> None:
    """Design test 7."""
    run = _start(api, "B2")
    answers = [
        {"question": q, "answer": a}
        for q, a in zip(run["clarifying_questions"], B2_ANSWERS, strict=True)
    ]

    resumed = api.post(f"/runs/{run['run_id']}/clarify", json={"answers": answers})

    assert resumed.json()["status"] == "awaiting_approval"
    assert api.post(f"/runs/{run['run_id']}/clarify", json={"answers": answers}).status_code == 409


def test_a_paused_run_resumes_after_the_service_restarts(tmp_path: Path) -> None:
    database = tmp_path / "runs.db"
    first = build_container(database_path=database)
    with _client(first) as api:
        run = _start(api, "B2")
    first.database.close()

    second = build_container(database_path=database)
    with _client(second) as api:
        answers = [
            {"question": q, "answer": a}
            for q, a in zip(run["clarifying_questions"], B2_ANSWERS, strict=True)
        ]
        resumed = api.post(f"/runs/{run['run_id']}/clarify", json={"answers": answers})

    assert resumed.json()["status"] == "awaiting_approval"


def test_a_must_have_change_is_applied_only_after_approval(api: TestClient) -> None:
    """Design test 20, over HTTP."""
    run = _start(api, "B4")
    run_id = run["run_id"]
    assert run["status"] == "awaiting_requirement_approval"
    change = run["pending_change"]
    assert change["change"] == "make 'published research' a preference"
    assert change["proposed_by"] == "agent"
    research = [r for r in run["requirements"] if r["id"] == change["requirement_id"]]
    assert research[0]["kind"] == "must"
    assert api.get(f"/runs/{run_id}").json()["status"] == "awaiting_requirement_approval"

    decided = api.post(f"/runs/{run_id}/requirements/approve", json={"approve": True}).json()

    changed = [r for r in decided["requirements"] if r["id"] == change["requirement_id"]]
    assert (changed[0]["kind"], changed[0]["version"]) == ("preference", 2)
    assert decided["pending_change"] is None
    assert decided["status"] == "awaiting_approval"


# --- idempotency ---


def test_a_repeated_start_returns_the_same_run_without_running_again(
    api: TestClient, container: Container
) -> None:
    """Design test 21."""
    first = _start(api, "B5", **{"Idempotency-Key": "start-b5-1"})
    steps = first["usage"]["steps"]

    again = api.post(
        "/runs",
        json={"brief_text": BRIEFS["B5"], "brief_id": "B5"},
        headers={"Idempotency-Key": "start-b5-1"},
    )

    assert again.status_code == 201
    assert again.headers["Idempotent-Replayed"] == "true"
    assert again.json()["run_id"] == first["run_id"]
    assert len(container.database.query("SELECT run_id FROM runs")) == 1
    assert api.get(f"/runs/{first['run_id']}").json()["usage"]["steps"] == steps


def test_a_key_reused_for_another_request_is_refused(api: TestClient) -> None:
    _start(api, "B5", **{"Idempotency-Key": "k"})

    reused = api.post("/runs", json={"brief_text": BRIEFS["B1"]}, headers={"Idempotency-Key": "k"})

    assert reused.status_code == 422
    assert "different request" in reused.json()["detail"]


def test_a_duplicate_while_the_first_is_running_is_told_to_wait(
    api: TestClient, container: Container
) -> None:
    body = {"brief_text": BRIEFS["B5"]}
    from hiresense.storage import request_fingerprint

    fingerprint = request_fingerprint("POST", "/runs", json.dumps(body).encode())
    container.idempotency_repository.reserve("busy", "start_run", fingerprint)

    duplicate = api.post(
        "/runs",
        content=json.dumps(body),
        headers={"Idempotency-Key": "busy", "Content-Type": "application/json"},
    )

    assert duplicate.status_code == 409
    assert "still running" in duplicate.json()["detail"]


def test_a_failed_request_frees_its_key_for_a_retry(api: TestClient) -> None:
    run_id = _start(api, "B5")["run_id"]
    headers = {"Idempotency-Key": "approve-once"}
    api.post(f"/runs/{run_id}/reject", json={"reason": "no"})

    assert api.post(f"/runs/{run_id}/approve", headers=headers).status_code == 409
    assert api.post(f"/runs/{run_id}/approve", headers=headers).status_code == 409  # ran again


# --- errors and the trace ---


def test_unknown_runs_and_bad_input_are_reported(api: TestClient) -> None:
    assert api.get("/runs/run_nope").status_code == 404
    assert "no run with id" in api.get("/runs/run_nope/results").json()["detail"]
    assert api.post("/runs", json={"brief_text": ""}).status_code == 422
    assert api.post("/runs", json={"brief": "typo in the field name"}).status_code == 422


def test_the_trace_can_be_read_as_json_lines(api: TestClient) -> None:
    run_id = _start(api, "B5")["run_id"]

    response = api.get(f"/runs/{run_id}/trace", params={"format": "jsonl"})

    assert response.headers["content-type"].startswith("application/x-ndjson")
    lines = [json.loads(line) for line in response.text.splitlines()]
    assert [line["seq"] for line in lines] == list(range(1, len(lines) + 1))
    assert lines[0]["action"] == "parse_brief"


# --- feedback and scenarios (P10) ---


def test_feedback_over_http_re_ranks_and_is_returned_with_its_effect(api: TestClient) -> None:
    """Design test 24, over HTTP."""
    run_id = _start(api, "B1")["run_id"]
    first = api.get(f"/runs/{run_id}/results").json()["results"]["members"][0]["profile_id"]

    refined = api.post(
        f"/runs/{run_id}/refine",
        json={"feedback": f"Reject {first}, Kafka too shallow"},
        headers={"Idempotency-Key": "refine-1"},
    )

    assert refined.status_code == 200, refined.text
    assert refined.json()["status"] == "awaiting_approval"
    results = api.get(f"/runs/{run_id}/results").json()
    assert first not in [m["profile_id"] for m in results["results"]["members"]]
    (feedback,) = results["feedback"]
    assert feedback["effects"][0] == {
        "kind": "drop",
        "profile_id": first,
        "requirement_id": None,
        "term": None,
        "reason": f"Reject {first}, Kafka too shallow",
    }
    again = api.post(
        f"/runs/{run_id}/refine",
        json={"feedback": f"Reject {first}, Kafka too shallow"},
        headers={"Idempotency-Key": "refine-1"},
    )
    assert again.headers["Idempotent-Replayed"] == "true"
    assert len(api.get(f"/runs/{run_id}/results").json()["feedback"]) == 1


def test_feedback_is_refused_when_no_draft_is_waiting(api: TestClient) -> None:
    run_id = _start(api, "B2")["run_id"]  # waiting for answers

    refused = api.post(f"/runs/{run_id}/refine", json={"feedback": "Prefer fintech"})

    assert refused.status_code == 409


def test_the_results_compare_the_hard_brief_with_one_must_have_relaxed(api: TestClient) -> None:
    run_id = _start(api, "B4")["run_id"]

    pending = api.get(f"/runs/{run_id}/results").json()
    assert pending["results"] is None  # no draft while the change is waiting
    scenarios = pending["scenarios"]
    assert scenarios["decision"] == "awaiting the recruiter"
    assert len(scenarios["relaxed"]["qualified"]) > len(scenarios["strict"]["qualified"])

    api.post(f"/runs/{run_id}/requirements/approve", json={"approve": True})

    final = api.get(f"/runs/{run_id}/results").json()["scenarios"]
    assert final["decision"] == "approved"
    assert final["trade_offs"]
