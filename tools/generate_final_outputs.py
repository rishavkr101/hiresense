"""Runs the five briefs through the HTTP API and writes outputs/<brief>/ for the submission.

    uv run python -m tools.generate_final_outputs --live     # the submitted outputs
    uv run python -m tools.generate_final_outputs            # mock mode, for a dry run

Everything goes through the real interface: the FastAPI app, with the MCP profile server
started as its own process. Each brief shows off one required behaviour, as a recruiter
would drive it:

- B1: draft, then feedback that drops a candidate and states a preference, then approve;
- B2: the agent asks before searching; the recruiter answers; approve;
- B3: feedback asks for a new must-have: proposed, compared, approved, searched; approve;
- B4: the agent changes strategy twice, then proposes relaxing a must-have; the two
  scenarios are compared; the recruiter approves; approve the shortlist;
- B5: failure recovery: one profile-tool call fails (injected here, in this tool only) and
  is retried; the approval is sent twice and replayed, not saved twice.

Per brief: summary.md (the story, readable), results.json and trace.jsonl (as the API
returns them). The LLM replies are recorded in recordings/llm, so the runs can be replayed
with LLM_MODE=replay and no API key.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from mcp import Client

from hiresense.api import create_app
from hiresense.container import Container
from hiresense.evaluation.reference_requirements import ReferenceRequirements
from hiresense.mcp_client import ProfileToolsClient
from hiresense.settings import Settings

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
RECORDINGS = ROOT / "recordings" / "llm"
B1_FEEDBACK = (
    "Drop {first}, their Kafka work looks too shallow for this role. "
    "Prefer people from product companies."
)
B3_FEEDBACK = (
    "These look reasonable, but I'd really like people who have run payments services on "
    "Kubernetes. Make Kubernetes mandatory."
)


class _OneTimeToolFailure:
    """Wraps the MCP session: once armed, the next call to ``tool`` fails like a timeout.

    Only this output tool uses it, to show failure recovery on a real run: the client
    retries, the trace records both attempts, and the run carries on.
    """

    def __init__(self, session: Client, tool: str) -> None:
        self._session = session
        self._tool = tool
        self._armed = False
        self.fired = 0

    def arm(self) -> None:
        self._armed = True

    async def call_tool(self, name: str, arguments: dict[str, Any], **options: Any) -> Any:
        if self._armed and name == self._tool:
            self._armed = False
            self.fired += 1
            raise TimeoutError("injected: the profile server did not answer in time")
        return await self._session.call_tool(name, arguments, **options)


class OutputRunner:
    def __init__(self, client: TestClient, failure: _OneTimeToolFailure, output_dir: Path) -> None:
        self._output_dir = output_dir
        self._api = client
        self._failure = failure
        self._briefs = {
            b["id"]: b["text"] for b in json.loads((ROOT / "data/briefs.json").read_text())
        }
        self._reference = ReferenceRequirements.from_yaml_file(
            ROOT / "labels" / "reference_requirements.yaml"
        )

    # --- one scenario per brief ---

    def b1_feedback(self) -> None:
        story = _Story(
            "B1", "Recruiter feedback re-ranks the draft, then the shortlist is approved"
        )
        run = self._keep_brief_as_written(self._start("B1", story), story)
        first = self._results(run)["results"]["members"][0]["profile_id"]
        story.snapshot("Draft before feedback", self._results(run))
        run = self._refine(run, B1_FEEDBACK.format(first=first), story)
        run = self._keep_brief_as_written(run, story)
        self._approve(run, story)
        self._write(story, run)

    def b2_clarification(self) -> None:
        story = _Story("B2", "A vague brief: the agent asks before searching")
        run = self._start("B2", story)
        answers = [
            {"question": q, "answer": a}
            for q, a in self._reference.brief("B2").clarification_answers.items()
        ]
        story.event(
            "The recruiter answers (scripted):\n\n"
            + "\n".join(f"- *{a['question']}* {a['answer']}" for a in answers)
        )
        run = self._post(f"/runs/{run['run_id']}/clarify", {"answers": answers}, story)
        run = self._keep_brief_as_written(run, story)
        self._approve(run, story)
        self._write(story, run)

    def b3_new_must_have(self) -> None:
        story = _Story("B3", "Feedback asks for a new must-have: proposed, compared, approved")
        run = self._start("B3", story)
        story.snapshot("Draft before feedback", self._results(run))
        run = self._refine(run, B3_FEEDBACK, story)
        if run["status"] == "awaiting_requirement_approval":
            story.scenarios(self._results(run))
            run = self._decide(run, approve=True, story=story)
        self._approve(run, story)
        self._write(story, run)

    def b4_hard_to_fill(self) -> None:
        story = _Story("B4", "Hard to fill: the agent adapts, then proposes a trade-off")
        run = self._start("B4", story)
        if run["status"] == "awaiting_requirement_approval":
            results = self._results(run)
            story.snapshot("Draft with the brief as written (scenario A)", results)
            story.scenarios(results)
            run = self._decide(run, approve=True, story=story)
        self._approve(run, story)
        self._write(story, run)

    def b5_failure_recovery(self) -> None:
        story = _Story("B5", "Failure recovery: a tool failure is retried, a duplicate is replayed")
        self._failure.arm()
        story.event(
            "Injected for this demonstration: the next `read_profile` call to the MCP server "
            "fails as if it timed out."
        )
        run = self._keep_brief_as_written(self._start("B5", story), story)
        story.event(
            f"Injected failures that fired: {self._failure.fired}. See the retried "
            "`read_profile` step in the trace (`attempts: 2`)."
        )
        self._approve(run, story, send_twice=True)
        self._write(story, run)

    # --- API calls ---

    def _start(self, brief_id: str, story: _Story) -> dict[str, Any]:
        story.brief(self._briefs[brief_id])
        return self._post(
            "/runs", {"brief_text": self._briefs[brief_id], "brief_id": brief_id}, story, expect=201
        )

    def _refine(self, run: Mapping[str, Any], text: str, story: _Story) -> dict[str, Any]:
        story.event(f'The recruiter gives feedback: *"{text}"*')
        new = self._post(f"/runs/{run['run_id']}/refine", {"feedback": text}, story)
        latest = self._results(new)["feedback"][-1]
        effects = "; ".join(_effect(e) for e in latest["effects"])
        story.event(f"Read by the {latest['read_by']} as: {effects}.")
        return new

    def _keep_brief_as_written(self, run: dict[str, Any], story: _Story) -> dict[str, Any]:
        """A proposal this scenario isn't about: the recruiter keeps the brief as written."""
        if run["status"] != "awaiting_requirement_approval":
            return run
        story.scenarios(self._results(run))
        return self._decide(run, approve=False, story=story)

    def _decide(self, run: Mapping[str, Any], *, approve: bool, story: _Story) -> dict[str, Any]:
        story.event(f"The recruiter {'approves' if approve else 'declines'} the proposed change.")
        return self._post(
            f"/runs/{run['run_id']}/requirements/approve", {"approve": approve}, story
        )

    def _approve(self, run: Mapping[str, Any], story: _Story, *, send_twice: bool = False) -> None:
        if run["status"] != "awaiting_approval":
            story.event(f"Not approved: the run ended as `{run['status']}`.")
            return
        story.snapshot("Final draft, as approved", self._results(run))
        key = f"approve-{run['run_id']}"
        first = self._api.post(f"/runs/{run['run_id']}/approve", headers={"Idempotency-Key": key})
        assert first.status_code == 200, first.text
        saved = first.json()
        story.event(
            f"The recruiter approves. Saved through the MCP server as shortlist "
            f"`{saved['saved_shortlist_id']}` (status `{saved['status']}`)."
        )
        if send_twice:
            again = self._api.post(
                f"/runs/{run['run_id']}/approve", headers={"Idempotency-Key": key}
            )
            story.event(
                f"The same approval is sent again with the same Idempotency-Key: HTTP "
                f"{again.status_code}, `Idempotent-Replayed: "
                f"{again.headers.get('Idempotent-Replayed', 'false')}`, same shortlist "
                f"`{again.json()['saved_shortlist_id']}`. Nothing ran or was saved twice."
            )

    def _post(
        self, path: str, body: Mapping[str, Any], story: _Story, *, expect: int = 200
    ) -> dict[str, Any]:
        response = self._api.post(path, json=dict(body))
        assert response.status_code == expect, f"{path}: {response.status_code} {response.text}"
        run: dict[str, Any] = response.json()
        story.status(run)
        return run

    def _results(self, run: Mapping[str, Any]) -> dict[str, Any]:
        response = self._api.get(f"/runs/{run['run_id']}/results")
        assert response.status_code == 200, response.text
        data: dict[str, Any] = response.json()
        return data

    def _write(self, story: _Story, run: Mapping[str, Any]) -> None:
        folder = self._output_dir / story.brief_id
        folder.mkdir(parents=True, exist_ok=True)
        run_id = run["run_id"]
        final = self._api.get(f"/runs/{run_id}").json()
        trace = self._api.get(f"/runs/{run_id}/trace", params={"format": "jsonl"}).text
        steps = [json.loads(line) for line in trace.splitlines() if line.strip()]
        story.finish(final, steps, self._results(run))
        (folder / "results.json").write_text(json.dumps(self._results(run), indent=1) + "\n")
        (folder / "trace.jsonl").write_text(trace)
        (folder / "summary.md").write_text(story.render())
        print(
            f"  {story.brief_id}: {final['status']}, {len(steps)} steps, "
            f"${final['usage']['cost_usd']:.4f}"
        )


class _Story:
    """The readable account of one run, built as it happens."""

    def __init__(self, brief_id: str, title: str) -> None:
        self.brief_id = brief_id
        self._lines = [f"# {brief_id}: {title}", ""]
        self._events: list[str] = []
        self._statuses: list[str] = []

    def brief(self, text: str) -> None:
        self._lines += ["## The brief", "", f"> {text}", ""]

    def event(self, text: str) -> None:
        self._events.append(text)

    def status(self, run: Mapping[str, Any]) -> None:
        status = run["status"]
        line = f"Run is now `{status}`."
        if run.get("clarifying_questions") and status == "awaiting_clarification":
            questions = "\n".join(f"  - {q}" for q in run["clarifying_questions"])
            line = f"The agent pauses before searching and asks:\n\n{questions}"
        elif run.get("pending_change") and status == "awaiting_requirement_approval":
            change = run["pending_change"]
            line = (
                f"The agent pauses for the recruiter: **{change['change']}** (proposed by "
                f"{change['proposed_by']}, would qualify {change['candidates_it_would_qualify']} "
                f"more). Reason: {change['reason']}"
            )
        elif status == "awaiting_approval":
            line = "The draft is ready; the run waits for the recruiter's approval."
        self._events.append(line)

    def snapshot(self, heading: str, results: Mapping[str, Any]) -> None:
        draft = results.get("results")
        if not draft:
            return
        lines = [f"**{heading}:**", ""]
        lines += [
            f"- Shortlist: {', '.join(e['profile_id'] for e in draft['members']) or 'nobody'}"
        ]
        lines += [
            f"- Provisional: {', '.join(e['profile_id'] for e in draft['provisional']) or 'nobody'}"
        ]
        self._events.append("\n".join(lines))

    def scenarios(self, results: Mapping[str, Any]) -> None:
        comparison = results.get("scenarios")
        if not comparison:
            return
        strict, relaxed = comparison["strict"], comparison["relaxed"]
        lines = [
            f"**Scenario comparison for '{comparison['requirement']}':**",
            "",
            "| Scenario | Qualified | Provisional |",
            "|---|---|---|",
            f"| {strict['name']} | {len(strict['qualified'])}: {', '.join(strict['qualified'])} "
            f"| {len(strict['provisional'])} |",
            f"| {relaxed['name']} | {len(relaxed['qualified'])}: "
            f"{', '.join(relaxed['qualified'])} | {len(relaxed['provisional'])} |",
            "",
        ]
        lines += [
            f"- {t['profile_id']} gives up '{t['gives_up']}' ({t['verdict']}"
            + (f", {t['reason']}" if t.get("reason") else "")
            + ")"
            for t in comparison["trade_offs"]
        ]
        self._events.append("\n".join(lines))

    def finish(
        self,
        run: Mapping[str, Any],
        steps: Sequence[Mapping[str, Any]],
        results: Mapping[str, Any],
    ) -> None:
        self._lines += ["## What happened", ""]
        self._lines += [
            f"{n}. " + text.replace("\n", "\n   ") for n, text in enumerate(self._events, start=1)
        ]
        self._lines += [
            "",
            "## Requirements",
            "",
            "| Id | Kind | Category | Requirement |",
            "|---|---|---|---|",
        ]
        self._lines += [
            f"| {r['id']} | {r['kind']} | {r['category']} | {r['text']} |"
            for r in run["requirements"]
        ]
        changes = [s for s in steps if s["action"] == "revise_strategy"]
        if changes:
            self._lines += ["", "## Strategy changes", ""]
            self._lines += [f"- **{s['strategy']}**: {s['decision']}" for s in changes]
        self._lines += _final_lists(results)
        recoveries = _recoveries(steps)
        if recoveries:
            self._lines += ["", "## Recovered problems", ""] + [f"- {r}" for r in recoveries]
        self._lines += _usage(run, steps)

    def render(self) -> str:
        return "\n".join(self._lines) + "\n"


def _final_lists(results: Mapping[str, Any]) -> list[str]:
    draft = results.get("results")
    if not draft:
        return []
    lines = ["", "## Final shortlist", ""]
    for entry in draft["members"]:
        place = ", ".join(x for x in (entry.get("title"), entry.get("city")) if x)
        flags = f" (flags: {', '.join(entry['flags'])})" if entry.get("flags") else ""
        lines += [f"**{entry['rank']}. {entry['profile_id']}**, {place}{flags}", ""]
        lines += [
            f'- {line["requirement"]}: "{line["quote"]}" (`{line["source_field"]}`, '
            f"{line['decided_by']})"
            for line in entry["evidence"]
        ]
        if entry.get("preferences_met"):
            lines.append(f"- Preferences met: {', '.join(entry['preferences_met'])}")
        if entry.get("rationale"):
            lines += ["", f"*{entry['rationale']}*"]
        lines.append("")
    if not draft["members"]:
        lines += ["Nobody meets every must-have.", ""]
    if draft["provisional"]:
        lines += [
            "## Provisional (nothing failed; something unconfirmed)",
            "",
            "| Profile | Title | Unconfirmed |",
            "|---|---|---|",
        ]
        lines += [
            f"| {e['profile_id']} | {e.get('title') or '-'} | "
            f"{', '.join(e['unconfirmed']) or '-'} |"
            for e in draft["provisional"]
        ]
    if draft.get("unchecked_ids"):
        lines += [
            "",
            f"Not checked (the LLM check limit ran out; not excluded): "
            f"{', '.join(draft['unchecked_ids'])}",
        ]
    reasons = draft.get("exclusion_reasons") or {}
    lines += [
        "",
        f"Assessed {draft['assessed']}, excluded {draft['excluded']}"
        + (f" ({', '.join(f'{k}: {v}' for k, v in reasons.items())})" if reasons else "")
        + f". Stopped: {draft['stop_reason']}",
    ]
    return lines


def _effect(effect: Mapping[str, Any]) -> str:
    target = effect.get("profile_id") or effect.get("requirement_id") or effect.get("term") or ""
    return f"{effect['kind']} {target}".strip()


def _recoveries(steps: Sequence[Mapping[str, Any]]) -> list[str]:
    found = []
    for step in steps:
        output = step.get("output") or {}
        if not isinstance(output, dict):
            continue
        if isinstance(output.get("attempts"), int) and output["attempts"] > 1:
            found.append(f"step {step['seq']} `{step['action']}`: {step['decision']}")
        mock = "mock mode" in (step.get("decision") or "")
        if output.get("outcome") in ("repaired", "fallback") and not mock:
            found.append(f"step {step['seq']} `{step['action']}`: {step['decision']}")
    return found


def _usage(run: Mapping[str, Any], steps: Sequence[Mapping[str, Any]]) -> list[str]:
    calls = sum(
        s["output"].get("model_replies", 0)
        for s in steps
        if s.get("llm_call") and isinstance(s.get("output"), dict)
    )
    usage = run["usage"]
    return [
        "",
        "## Cost",
        "",
        f"{len(steps)} trace steps, {calls} LLM calls, {usage['tokens_in']:,} tokens in, "
        f"{usage['tokens_out']:,} out, ${usage['cost_usd']:.4f}.",
        "",
        "The full shortlist with every evidence quote and rationale is in `results.json`; every "
        "step, with its inputs, outputs, decision, tokens, cost and timing, is in `trace.jsonl`.",
    ]


def generate(container: Container, output_dir: Path) -> None:
    failure_holder: dict[str, _OneTimeToolFailure] = {}

    @asynccontextmanager
    async def connect() -> AsyncIterator[ProfileToolsClient]:
        settings = container.settings
        async with Client(container.mcp_server_parameters) as session:
            failure = _OneTimeToolFailure(session, "read_profile")
            failure_holder["failure"] = failure
            yield ProfileToolsClient(
                failure,  # type: ignore[arg-type]  # the same call_tool, with one failure
                container.trace_recorder,
                timeout_seconds=settings.mcp_call_timeout_seconds,
                attempts=settings.mcp_call_attempts,
            )

    with TestClient(create_app(container, connect_tools=connect)) as client:
        runner = OutputRunner(client, failure_holder["failure"], output_dir)
        runner.b1_feedback()
        runner.b2_clarification()
        runner.b3_new_must_have()
        runner.b4_hard_to_fill()
        runner.b5_failure_recovery()


def _recorded_model() -> tuple[str, str]:
    """The provider and model the recordings were made with: replay must ask for the same
    ones, since a recording is found by a hash that includes them."""
    pairs = {
        (record["provider"], record["model"])
        for path in RECORDINGS.glob("*/*.json")
        for record in [json.loads(path.read_text(encoding="utf-8"))]
    }
    if len(pairs) != 1:
        raise SystemExit(f"{RECORDINGS} must hold the replies of exactly one model; found {pairs}")
    return pairs.pop()


def _replay_misses(output_dir: Path) -> int:
    """LLM steps a replay could not answer from the recordings (they fell back to rules)."""
    return sum(
        trace.read_text(encoding="utf-8").count("replay mode: no recorded reply")
        for trace in output_dir.glob("*/trace.jsonl")
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write outputs/ for all five briefs.")
    parser.add_argument("--live", action="store_true", help="use the LLM settings in .env")
    parser.add_argument("--replay", action="store_true", help="replay recordings/llm, no key")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS)
    parser.add_argument(
        "--keep-recordings",
        action="store_true",
        help="add to recordings/llm instead of starting it afresh",
    )
    arguments = parser.parse_args(argv)
    # The run budget the evaluation used, in every mode, so a replay meets the same limits.
    os.environ.update({"MAX_TOKENS_PER_RUN": "400000", "MAX_COST_USD_PER_RUN": "2.0"})
    if arguments.live:
        os.environ["LLM_CACHE_DIR"] = str(RECORDINGS)
        os.environ["LLM_REUSE_RECORDINGS"] = "false"
        if not arguments.keep_recordings and RECORDINGS.exists():
            shutil.rmtree(RECORDINGS)
    elif arguments.replay:
        provider, model = _recorded_model()
        os.environ.update(
            {
                "LLM_MODE": "replay",
                "LLM_CACHE_DIR": str(RECORDINGS),
                "LLM_PROVIDER": provider,
                "LLM_MODEL": model,
            }
        )
        print(f"Replaying the recorded replies of {model} ({provider}); no key, no network.")
    else:
        os.environ["LLM_MODE"] = "mock"
    with tempfile.TemporaryDirectory() as folder:
        os.environ["DATABASE_PATH"] = str(Path(folder) / "outputs.db")
        generate(Container(Settings()), arguments.output_dir)
    if arguments.replay:
        misses = _replay_misses(arguments.output_dir)
        if misses:
            print(
                f"WARNING: {misses} LLM step(s) had no recording and used the rule-based fallback."
            )
        else:
            print("Every LLM step was answered from the recordings.")


if __name__ == "__main__":
    main()
