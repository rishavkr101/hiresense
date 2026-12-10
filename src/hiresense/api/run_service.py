"""What the API does for each recruiter action, independent of HTTP.

Every action on a run holds that run's lock, so two requests for the same run never
interleave (two approvals, an answer during an approval...). Actions that let the agent
continue run it until the run pauses for a person again or finishes, then return.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Sequence

from hiresense.api.api_models import (
    PendingChangeView,
    RequirementView,
    ResultsView,
    RunView,
    UsageView,
)
from hiresense.mcp_client import ProfileToolsClient
from hiresense.models import RunStatus, TraceStep
from hiresense.shortlist_agent import RunStateError, ShortlistAgent
from hiresense.storage import (
    ApprovalRepository,
    RequirementRepository,
    RunRepository,
    ShortlistRepository,
    TraceStepRepository,
)

_NEXT_ACTIONS = {
    RunStatus.AWAITING_CLARIFICATION: ["POST /runs/{id}/clarify"],
    RunStatus.AWAITING_REQUIREMENT_APPROVAL: ["POST /runs/{id}/requirements/approve"],
    RunStatus.AWAITING_APPROVAL: [
        "POST /runs/{id}/approve",
        "POST /runs/{id}/refine",
        "POST /runs/{id}/reject",
    ],
}


class RunService:
    def __init__(
        self,
        agent: ShortlistAgent,
        tools: ProfileToolsClient,
        *,
        runs: RunRepository,
        requirements: RequirementRepository,
        approvals: ApprovalRepository,
        shortlists: ShortlistRepository,
        trace: TraceStepRepository,
    ) -> None:
        self._agent = agent
        self._tools = tools
        self._runs = runs
        self._requirements = requirements
        self._approvals = approvals
        self._shortlists = shortlists
        self._trace = trace
        self._locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    # --- recruiter actions ---

    async def start(self, brief_text: str, brief_id: str | None) -> RunView:
        run = self._agent.start(brief_text, brief_id=brief_id)
        async with self._locks[run.run_id]:
            await self._agent.advance(run.run_id, self._tools)
        return self.view(run.run_id)

    async def clarify(self, run_id: str, answers: Sequence[tuple[str, str]]) -> RunView:
        async with self._locks[run_id]:
            self._agent.answer_clarification(run_id, answers)
            await self._agent.advance(run_id, self._tools)
        return self.view(run_id)

    async def decide_requirement_change(self, run_id: str, *, approve: bool) -> RunView:
        async with self._locks[run_id]:
            self._agent.decide_requirement_change(run_id, approve=approve)
            await self._agent.advance(run_id, self._tools)
        return self.view(run_id)

    async def refine(self, run_id: str, feedback: str) -> RunView:
        """Apply the recruiter's feedback, then re-rank (and search, if asked) until the run
        pauses again: usually with a new draft, or for a proposed must-have change."""
        async with self._locks[run_id]:
            await self._agent.refine(run_id, feedback)
            await self._agent.advance(run_id, self._tools)
        return self.view(run_id)

    async def approve(self, run_id: str) -> RunView:
        """Record the recruiter's approval of the draft as it stands and save it through MCP.

        The token is issued for exactly this draft and handed straight to the save; it
        never leaves the server. If the save fails, the run stays awaiting approval and the
        unused token simply expires.
        """
        async with self._locks[run_id]:
            run = self._runs.get(run_id)
            draft = self._agent.draft(run_id)
            if run.status is not RunStatus.AWAITING_APPROVAL or draft is None:
                raise RunStateError(f"run {run_id} is {run.status}, not waiting for approval")
            issued = self._approvals.approve_shortlist(run_id, draft.submission())
            await self._agent.save_approved(run_id, issued.token, self._tools)
        return self.view(run_id)

    async def reject(self, run_id: str, reason: str) -> RunView:
        async with self._locks[run_id]:
            self._agent.reject(run_id, reason)
        return self.view(run_id)

    # --- reading ---

    def view(self, run_id: str) -> RunView:
        run = self._runs.get(run_id)
        memory = self._agent.memory(run_id)
        change = memory.pending_change
        saved = self._shortlists.for_run(run_id)
        usage = run.usage
        return RunView(
            run_id=run.run_id,
            brief_id=run.brief_id,
            status=run.status,
            requirements=[
                RequirementView(
                    id=r.id,
                    kind=r.kind.value,
                    category=r.category.value,
                    text=r.text,
                    version=r.version,
                )
                for r in self._requirements.active(run_id)
            ],
            clarifying_questions=(
                list(memory.clarification_questions)
                if run.status is RunStatus.AWAITING_CLARIFICATION
                else []
            ),
            pending_change=(
                PendingChangeView(
                    requirement_id=change.requirement_id,
                    requirement=change.requirement,
                    change=change.describe(),
                    proposed_by=change.origin,
                    reason=change.reason,
                    candidates_it_would_qualify=change.gain,
                )
                if change is not None
                else None
            ),
            stop_reason=memory.stop_reason,
            partial=memory.partial,
            saved_shortlist_id=saved[-1].shortlist_id if saved else None,
            usage=UsageView(
                steps=usage.steps,
                tokens_in=usage.tokens_in,
                tokens_out=usage.tokens_out,
                cost_usd=usage.cost_usd,
            ),
            next_actions=[a.replace("{id}", run_id) for a in _NEXT_ACTIONS.get(run.status, [])],
        )

    def results(self, run_id: str) -> ResultsView:
        run = self._runs.get(run_id)
        memory = self._agent.memory(run_id)
        return ResultsView(
            run_id=run_id,
            status=run.status,
            results=memory.draft,
            scenarios=memory.scenarios,
            feedback=list(memory.feedback),
        )

    def trace(self, run_id: str) -> list[TraceStep]:
        self._runs.get(run_id)  # 404 for an unknown run, not an empty trace
        return self._trace.for_run(run_id)
