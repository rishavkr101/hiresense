"""The shortlist agent: a state machine over a run, saved after every step.

    parsing -> (awaiting_clarification) -> planning -> acting -> observing -> reflecting
    reflecting -> planning: search again, possibly with another strategy
    reflecting -> assessing -> awaiting_approval
    a limit reached while searching -> stopped_budget -> assessing (a partial result)

``advance`` runs a run until it pauses for a person or finishes. Each state change is
saved with the agent's memory, so a run paused or interrupted at any point continues
correctly, even in a new process. All candidate data comes through the MCP profile tools.
Verdicts come from the evidence scorer (code), never from the LLM; the one exception is a
second opinion, which can only raise a "not found".
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

from hiresense.brief_parsing import BriefParseTask, brief_with_answers
from hiresense.evidence_scoring import EvidenceScorer
from hiresense.llm import LLMGateway
from hiresense.mcp_client import ProfileToolsClient, ToolCallFailedError, ToolCallRejectedError
from hiresense.models import (
    AssessmentRecord,
    DecisionSource,
    Requirement,
    RequirementAssessment,
    RequirementKind,
    RunLimits,
    RunStatus,
    ShortlistRun,
    StepAction,
    Verdict,
)
from hiresense.profile_normalization import NormalizedProfile, ProfileNormalizer
from hiresense.ranking import EvidenceReranker
from hiresense.second_opinion import (
    SecondOpinionRequest,
    SecondOpinionTask,
    second_opinion_records,
)
from hiresense.shortlist_agent.agent_memory import (
    LADDER,
    AgentMemory,
    DraftShortlist,
    RequirementChange,
    RoundObservation,
    ShortlistEntry,
)
from hiresense.shortlist_agent.candidate_standing import (
    Standing,
    relaxation_gains,
    standings,
    verdicts_by_candidate,
)
from hiresense.shortlist_agent.planner_task import PlannerTask, PlanningRequest, needs_choice
from hiresense.shortlist_agent.rationale_task import RationaleRequest, RationaleTask
from hiresense.shortlist_agent.search_planning import (
    NextStep,
    NextStepKind,
    RuleBasedPlanner,
    StoppingRules,
)
from hiresense.shortlist_agent.search_strategies import SearchStrategies
from hiresense.shortlist_agent.shortlist_builder import ShortlistBuilder
from hiresense.storage import AssessmentRepository, RequirementRepository, RunRepository
from hiresense.tracing import TraceRecorder

logger = logging.getLogger(__name__)

# While searching, a reached limit ends the search early, with a partial result.
_SEARCHING: Final = frozenset(
    {RunStatus.PLANNING, RunStatus.ACTING, RunStatus.OBSERVING, RunStatus.REFLECTING}
)


class RunStateError(Exception):
    """The run isn't in a state that allows this action (e.g. answering when not asked)."""


@dataclass(frozen=True, slots=True)
class AgentStores:
    runs: RunRepository
    requirements: RequirementRepository
    assessments: AssessmentRepository
    recorder: TraceRecorder


@dataclass(frozen=True, slots=True)
class AgentSkills:
    gateway: LLMGateway
    brief_parser: BriefParseTask
    second_opinion: SecondOpinionTask
    planner_task: PlannerTask
    rationale_task: RationaleTask
    normalizer: ProfileNormalizer
    scorer: EvidenceScorer
    reranker: EvidenceReranker
    strategies: SearchStrategies
    planner: RuleBasedPlanner
    stopping: StoppingRules
    builder: ShortlistBuilder


class ShortlistAgent:
    def __init__(
        self,
        stores: AgentStores,
        skills: AgentSkills,
        *,
        limits: RunLimits,
        max_second_opinions: int = 10,
    ) -> None:
        self._stores = stores
        self._skills = skills
        self._limits = limits
        self._max_second_opinions = max_second_opinions
        self._profiles: dict[str, NormalizedProfile] = {}  # profiles never change: shared

    # --- public actions ---

    def start(self, brief_text: str, *, brief_id: str | None = None) -> ShortlistRun:
        run = self._stores.runs.create(brief_text, self._limits, brief_id=brief_id)
        self._save(run.run_id, AgentMemory())
        return run

    async def advance(self, run_id: str, tools: ProfileToolsClient) -> ShortlistRun:
        """Run until the run pauses for a person or finishes."""
        while True:
            run = self._stores.runs.get(run_id)
            if run.status.is_paused or run.status.is_finished:
                return run
            limit = run.exceeded_limit()
            if run.status in _SEARCHING and limit:
                self._stop_for_limit(run_id, limit)
                continue
            await self._step(run, tools)

    def answer_clarification(self, run_id: str, answers: Sequence[tuple[str, str]]) -> ShortlistRun:
        """Store the recruiter's answers; the next ``advance`` parses the brief again."""
        run = self._stores.runs.get(run_id)
        if run.status is not RunStatus.AWAITING_CLARIFICATION:
            raise RunStateError(f"run {run_id} is {run.status}, not waiting for answers")
        cleaned = tuple((q.strip(), a.strip()) for q, a in answers if a.strip())
        if not cleaned:
            raise RunStateError("at least one answer is needed")
        self._stores.recorder.record(
            run_id,
            StepAction.RECEIVE_CLARIFICATION,
            decision=f"recruiter answered {len(cleaned)} question(s); parsing the brief again",
            latency_ms=0,
            input={"answers": [{"question": q, "answer": a} for q, a in cleaned]},
        )
        memory = self.memory(run_id)
        self._save(run_id, memory.model_copy(update={"clarification_answers": cleaned}))
        return self._stores.runs.set_status(run_id, RunStatus.PARSING)

    def decide_requirement_change(self, run_id: str, *, approve: bool) -> ShortlistRun:
        """The recruiter's answer to a proposed must-have change.

        Approved: the change takes effect and the search starts a new pass with the new
        requirements (candidates already read keep their verdicts and are not read again).
        Rejected: the requirements stay as they were and the agent finishes the search.
        """
        run = self._stores.runs.get(run_id)
        memory = self.memory(run_id)
        change = memory.pending_change
        if run.status is not RunStatus.AWAITING_REQUIREMENT_APPROVAL or change is None:
            raise RunStateError(f"run {run_id} is {run.status}, not waiting for a decision")
        self._stores.requirements.decide_change(run_id, change.approval_id, approve=approve)
        verdict = "approved" if approve else "rejected"
        self._stores.recorder.record(
            run_id,
            StepAction.DECIDE_REQUIREMENT_CHANGE,
            decision=f"recruiter {verdict} making {change.requirement!r} a preference"
            + ("; searching again with the new requirements" if approve else ""),
            latency_ms=0,
            input={"requirement_id": change.requirement_id, "approval_id": change.approval_id},
            output={"approved": approve, "version": change.version},
        )
        update: dict[str, object] = {"pending_change": None}
        if approve:
            self._stores.runs.advance_strategy(run_id)
            update |= {"pass_start": len(memory.observations), "strategy_index": 0}
        self._save(run_id, memory.model_copy(update=update))
        return self._stores.runs.set_status(run_id, RunStatus.PLANNING)

    def memory(self, run_id: str) -> AgentMemory:
        stored = self._stores.runs.agent_memory(run_id)
        return AgentMemory() if stored is None else AgentMemory.model_validate(stored)

    def draft(self, run_id: str) -> DraftShortlist | None:
        return self.memory(run_id).draft

    # --- one state at a time ---

    async def _step(self, run: ShortlistRun, tools: ProfileToolsClient) -> None:
        status = run.status
        if status is RunStatus.PARSING:
            self._parse(run)
        elif status is RunStatus.PLANNING:
            self._plan(run.run_id)
        elif status is RunStatus.ACTING:
            await self._search(run.run_id, tools)
        elif status is RunStatus.OBSERVING:
            await self._observe(run.run_id, tools)
        elif status is RunStatus.REFLECTING:
            self._reflect(run.run_id)
        elif status in (RunStatus.STOPPED_BUDGET, RunStatus.ASSESSING):
            await self._assess(run.run_id, tools)
        else:
            raise RunStateError(f"the agent can't act on a run that is {status}")

    def _parse(self, run: ShortlistRun) -> None:
        run_id = run.run_id
        memory = self.memory(run_id)
        text = brief_with_answers(run.brief_text, memory.clarification_answers)
        parsed = self._skills.gateway.run(self._skills.brief_parser, text, run_id).value
        if parsed.blocking:
            if memory.clarification_answers:  # asked once already: don't loop on questions
                self._fail(run_id, "the brief is still too vague after the recruiter's answers")
                return
            self._stores.recorder.record(
                run_id,
                StepAction.ASK_CLARIFICATION,
                decision="no searchable must-have in the brief: asking before any search",
                latency_ms=0,
                output={"questions": list(parsed.clarifying_questions)},
            )
            update = {"clarification_questions": parsed.clarifying_questions}
            self._save(run_id, memory.model_copy(update=update))
            self._stores.runs.set_status(run_id, RunStatus.AWAITING_CLARIFICATION)
            return
        self._stores.requirements.add_active(run_id, parsed.requirements)
        self._stores.runs.set_status(run_id, RunStatus.PLANNING)

    def _plan(self, run_id: str) -> None:
        memory = self.memory(run_id)
        step = self._choose(run_id, memory)
        if step.kind is NextStepKind.PROPOSE_CHANGE:
            self._propose_change(run_id, memory, step)
            return
        if step.kind is NextStepKind.FINISH or step.strategy is None:
            self._save(run_id, memory.model_copy(update={"stop_reason": step.reason}))
            self._stores.runs.set_status(run_id, RunStatus.ASSESSING)
            return
        last = memory.pass_observations[-1] if memory.pass_observations else None
        plan = self._skills.strategies.plan(step.strategy, self._requirements(run_id))
        changed = last is not None and step.strategy is not last.strategy
        if changed:
            self._stores.runs.advance_strategy(run_id)
        self._stores.recorder.record(
            run_id,
            StepAction.REVISE_STRATEGY if changed else StepAction.PLAN,
            strategy=step.strategy.value,
            decision=step.reason,
            latency_ms=0,
            input=last.summary() if last else None,  # the observation behind the choice
            output={
                "strategy": plan.strategy.value,
                "query": plan.query,
                "mode": plan.mode.value,
                "added_terms": list(plan.added_terms),
            },
        )
        update = {"strategy_index": LADDER.index(step.strategy), "pending_search": plan}
        self._save(run_id, memory.model_copy(update=update))
        self._stores.runs.set_status(run_id, RunStatus.ACTING)

    def _choose(self, run_id: str, memory: AgentMemory) -> NextStep:
        """The rules list the valid moves; the LLM picks one when there is a real choice."""
        requirements = self._requirements(run_id)
        must_haves = [r for r in requirements if r.is_must_have]
        gains = relaxation_gains(must_haves, self._stores.assessments.current(run_id))
        menu = self._skills.planner.menu(memory, requirements, gains)
        if not needs_choice(menu.options):
            return menu.rule_choice
        request = PlanningRequest(menu, requirements, memory.pass_observations)
        return self._skills.gateway.run(self._skills.planner_task, request, run_id).value

    def _propose_change(self, run_id: str, memory: AgentMemory, step: NextStep) -> None:
        """Ask the recruiter to make one must-have a preference; nothing changes until then."""
        current = {r.id: r for r in self._requirements(run_id)}
        target = current[step.requirement_id or ""]
        changed = Requirement.model_validate(
            target.model_dump()
            | {"kind": RequirementKind.PREFERENCE, "version": target.version + 1}
        )
        approval_id = self._stores.requirements.propose_change(run_id, changed)
        self._stores.recorder.record(
            run_id,
            StepAction.PROPOSE_REQUIREMENT_CHANGE,
            decision=step.reason,
            latency_ms=0,
            output={
                "requirement_id": target.id,
                "requirement": target.text,
                "from": RequirementKind.MUST.value,
                "to": RequirementKind.PREFERENCE.value,
                "candidates_it_would_qualify": step.gain,
                "approval_id": approval_id,
            },
        )
        change = RequirementChange(
            requirement_id=target.id,
            requirement=target.text,
            version=changed.version,
            approval_id=approval_id,
            reason=step.reason,
            gain=step.gain,
        )
        update = {"change_proposed": True, "pending_change": change}
        self._save(run_id, memory.model_copy(update=update))
        self._stores.runs.set_status(run_id, RunStatus.AWAITING_REQUIREMENT_APPROVAL)

    async def _search(self, run_id: str, tools: ProfileToolsClient) -> None:
        memory = self.memory(run_id)
        plan = memory.pending_search
        if plan is None:
            self._stores.runs.set_status(run_id, RunStatus.PLANNING)
            return
        found: list[str] = []
        screened_out = 0
        try:
            result = await tools.search_profiles(
                run_id,
                plan.query,
                mode=plan.mode,
                top_k=self._skills.stopping.page_size,
                exclude_ids=memory.seen_ids,
                filters=plan.filters,
                expand_terms=plan.expand_terms,
                strategy=plan.strategy.value,
            )
            found = [hit.id for hit in result.hits]
            screened_out = result.screened_out
            if not memory.thin_ids_read:  # too little text for any search: read them once
                found += [pid for pid in result.thin_profile_ids if pid not in found]
        except (ToolCallFailedError, ToolCallRejectedError) as error:
            # Already in the trace with its attempts; the run carries on with what it has.
            logger.warning("search failed in run %s: %s", run_id, error)
        update = {
            "rounds": memory.rounds + 1,
            "thin_ids_read": True,
            "pending_search": None,
            "found_ids": tuple(pid for pid in found if pid not in memory.seen_ids),
            "found_screened_out": screened_out,
        }
        self._save(run_id, memory.model_copy(update=update))
        self._stores.runs.set_status(run_id, RunStatus.OBSERVING)

    async def _observe(self, run_id: str, tools: ProfileToolsClient) -> None:
        """Read and score every candidate the search found; sum up the round."""
        memory = self.memory(run_id)
        requirements = self._requirements(run_id)
        assessed: list[RequirementAssessment] = []
        for profile_id in memory.found_ids:
            candidate = await self._profile(run_id, profile_id, tools)
            if candidate is not None:
                assessed.extend(self._skills.scorer.assess_all(requirements, candidate))
        must_haves = [r for r in requirements if r.is_must_have]
        new_places = standings(must_haves, (_by_rules(a) for a in assessed))
        with self._stores.recorder.step(
            run_id, StepAction.ASSESS_CANDIDATES, input={"profile_ids": list(memory.found_ids)}
        ) as step:
            step.output = {"standings": _count(new_places.values())}
            step.decision = (
                f"assessed {len(new_places)} new candidate(s) against {len(must_haves)} must-haves"
            )
        seq = step.recorded.seq if step.recorded else None
        self._stores.assessments.append(run_id, [_by_rules(a, trace_seq=seq) for a in assessed])

        everyone = standings(must_haves, self._stores.assessments.current(run_id))
        totals = _count(everyone.values())
        observation = RoundObservation(
            round=memory.rounds,
            strategy=memory.strategy,
            hits=len(memory.found_ids),
            viable=sum(1 for place in new_places.values() if place is not Standing.EXCLUDED),
            screened_out=memory.found_screened_out,
            qualified=totals[Standing.QUALIFIED],
            provisional=totals[Standing.PROVISIONAL] + totals[Standing.SECOND_OPINION],
            excluded=totals[Standing.EXCLUDED],
        )
        update = {
            "seen_ids": (*memory.seen_ids, *memory.found_ids),
            "found_ids": (),
            "found_screened_out": 0,
            "observations": (*memory.observations, observation),
        }
        self._save(run_id, memory.model_copy(update=update))
        self._stores.runs.set_status(run_id, RunStatus.REFLECTING)

    def _reflect(self, run_id: str) -> None:
        memory = self.memory(run_id)
        decision = self._skills.stopping.check(memory)
        last = memory.last_observation
        self._stores.recorder.record(
            run_id,
            StepAction.REFLECT,
            decision=decision.reason,
            latency_ms=0,
            input=last.summary() if last else None,
            output={"state": decision.state.value, "stop": decision.stop},
        )
        if not decision.stop:
            self._stores.runs.set_status(run_id, RunStatus.PLANNING)
            return
        update = {"stop_reason": decision.reason, "partial": decision.partial}
        self._save(run_id, memory.model_copy(update=update))
        self._stores.runs.set_status(run_id, RunStatus.ASSESSING)

    async def _assess(self, run_id: str, tools: ProfileToolsClient) -> None:
        """Second opinions, then the draft shortlist; then wait for the recruiter."""
        memory = self.memory(run_id)
        requirements = self._requirements(run_id)
        must_haves = [r for r in requirements if r.is_must_have]
        await self._second_opinions(run_id, must_haves, tools)

        records = verdicts_by_candidate(self._stores.assessments.current(run_id))
        places = standings(must_haves, self._stores.assessments.current(run_id))
        profiles: dict[str, NormalizedProfile] = {}
        for profile_id in memory.seen_ids:
            if places.get(profile_id) is Standing.EXCLUDED:
                continue  # never listed: no need to read them again after a restart
            candidate = await self._profile(run_id, profile_id, tools)
            if candidate is not None:
                profiles[profile_id] = candidate
        # Everyone found, except listed candidates whose profile could not be read.
        found_order = [
            pid
            for pid in memory.seen_ids
            if pid in profiles or places.get(pid) is Standing.EXCLUDED
        ]
        with self._stores.recorder.step(run_id, StepAction.RERANK) as step:
            draft = self._skills.builder.build(
                requirements,
                records,
                profiles,
                found_order=found_order,
                stop_reason=memory.stop_reason or "search finished",
                partial=memory.partial,
            )
            step.output = {
                "shortlist": [e.profile_id for e in draft.members],
                "provisional": [e.profile_id for e in draft.provisional],
                "excluded": draft.excluded,
                "reranked_by": "cross-encoder"
                if self._skills.reranker.is_available
                else "retrieval order (no cross-encoder)",
            }
            step.decision = (
                f"{len(draft.members)} on the shortlist, {len(draft.provisional)} provisional, "
                f"{draft.excluded} excluded"
            )
        draft = self._with_rationales(run_id, draft)
        self._stores.recorder.record(
            run_id,
            StepAction.REQUEST_APPROVAL,
            decision="shortlist ready: waiting for the recruiter to approve, refine or reject",
            latency_ms=0,
            output={"stop_reason": draft.stop_reason, "partial": draft.partial},
        )
        self._save(run_id, memory.model_copy(update={"draft": draft}))
        self._stores.runs.set_status(run_id, RunStatus.AWAITING_APPROVAL)

    def _with_rationales(self, run_id: str, draft: DraftShortlist) -> DraftShortlist:
        """Rationales written by the LLM from the verified quotes; the templates otherwise."""
        entries = (*draft.members, *draft.provisional)
        if not entries:
            return draft
        texts = self._skills.gateway.run(
            self._skills.rationale_task, RationaleRequest(entries), run_id
        ).value

        def rewritten(group: tuple[ShortlistEntry, ...]) -> tuple[ShortlistEntry, ...]:
            return tuple(
                e.model_copy(update={"rationale": texts.get(e.profile_id, e.rationale)})
                for e in group
            )

        return draft.model_copy(
            update={
                "members": rewritten(draft.members),
                "provisional": rewritten(draft.provisional),
            }
        )

    async def _second_opinions(
        self, run_id: str, must_haves: Sequence[Requirement], tools: ProfileToolsClient
    ) -> None:
        """Ask the LLM about candidates kept out only by "not found", most promising first.

        Beyond the per-run limit, the cases are recorded as unchecked: unknown, so the
        candidate is provisional rather than silently excluded.
        """
        current = self._stores.assessments.current(run_id)
        places = standings(must_haves, current)
        records = verdicts_by_candidate(current)
        cases: list[tuple[NormalizedProfile, tuple[Requirement, ...], float]] = []
        for profile_id in self.memory(run_id).seen_ids:
            if places.get(profile_id) is not Standing.SECOND_OPINION:
                continue
            candidate = await self._profile(run_id, profile_id, tools)
            if candidate is None:
                continue
            open_ones = tuple(
                r
                for r in must_haves
                if (rec := records[profile_id].get(r.id)) is not None
                and rec.assessment.is_not_found
            )
            promise = max(
                (
                    self._skills.reranker.requirement_strength(r, candidate) or 0.0
                    for r in open_ones
                ),
                default=0.0,
            )
            cases.append((candidate, open_ones, promise))
        cases.sort(key=lambda case: -case[2])  # stable: ties keep the order found

        checked, unchecked = cases[: self._max_second_opinions], cases[self._max_second_opinions :]
        for candidate, open_ones, _ in checked:
            result = self._skills.gateway.run(
                self._skills.second_opinion, SecondOpinionRequest(candidate, open_ones), run_id
            )
            self._stores.assessments.append(run_id, second_opinion_records(result))
        if unchecked:
            step = self._stores.recorder.record(
                run_id,
                StepAction.SECOND_OPINION,
                decision=f"{len(unchecked)} candidate(s) not checked (limit of "
                f"{self._max_second_opinions} per run): left unknown, so provisional",
                latency_ms=0,
                output={"profile_ids": [c.id for c, _, _ in unchecked]},
            )
            self._stores.assessments.append(
                run_id,
                [
                    AssessmentRecord(
                        assessment=RequirementAssessment(
                            profile_id=candidate.id,
                            requirement_id=requirement.id,
                            verdict=Verdict.UNKNOWN,
                        ),
                        decided_by=DecisionSource.UNCHECKED,
                        trace_seq=step.seq,
                    )
                    for candidate, open_ones, _ in unchecked
                    for requirement in open_ones
                ],
            )

    def _stop_for_limit(self, run_id: str, limit: str) -> None:
        self._stores.recorder.record(
            run_id,
            StepAction.STOP,
            decision=f"{limit}: stopping the search; the result so far will be partial",
            latency_ms=0,
        )
        update = {"stop_reason": limit, "partial": True, "pending_search": None, "found_ids": ()}
        self._save(run_id, self.memory(run_id).model_copy(update=update))
        self._stores.runs.set_status(run_id, RunStatus.STOPPED_BUDGET)

    def _fail(self, run_id: str, reason: str) -> None:
        self._stores.recorder.record(run_id, StepAction.STOP, decision=reason, latency_ms=0)
        self._save(run_id, self.memory(run_id).model_copy(update={"stop_reason": reason}))
        self._stores.runs.set_status(run_id, RunStatus.FAILED)

    # --- helpers ---

    async def _profile(
        self, run_id: str, profile_id: str, tools: ProfileToolsClient
    ) -> NormalizedProfile | None:
        """A candidate's profile, read through MCP once and then kept."""
        if profile_id not in self._profiles:
            try:
                document = await tools.read_profile(run_id, profile_id)
            except (ToolCallFailedError, ToolCallRejectedError) as error:
                logger.warning("could not read %s in run %s: %s", profile_id, run_id, error)
                return None
            self._profiles[profile_id] = self._skills.normalizer.normalize(document.profile)
        return self._profiles[profile_id]

    def _requirements(self, run_id: str) -> tuple[Requirement, ...]:
        return self._stores.requirements.active(run_id)

    def _save(self, run_id: str, memory: AgentMemory) -> None:
        self._stores.runs.save_agent_memory(run_id, memory.model_dump(mode="json"))


def _by_rules(assessment: RequirementAssessment, trace_seq: int | None = None) -> AssessmentRecord:
    return AssessmentRecord(
        assessment=assessment, decided_by=DecisionSource.RULES, trace_seq=trace_seq
    )


def _count(places: Iterable[Standing]) -> dict[Standing, int]:
    counts = dict.fromkeys(Standing, 0)
    for place in places:
        counts[place] += 1
    return counts
