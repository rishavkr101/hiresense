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

import asyncio
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from hiresense.brief_parsing import BriefParseTask, brief_with_answers
from hiresense.evidence_scoring import EvidenceScorer
from hiresense.llm import LLMGateway, TaskResult
from hiresense.mcp_client import ProfileToolsClient, ToolCallFailedError, ToolCallRejectedError
from hiresense.models import (
    AssessmentRecord,
    DecisionSource,
    Requirement,
    RequirementAssessment,
    RequirementCategory,
    RequirementKind,
    RequirementSource,
    RunLimits,
    RunStatus,
    ShortlistRun,
    StepAction,
    Verdict,
)
from hiresense.profile_normalization import NormalizedProfile, ProfileNormalizer
from hiresense.profile_tools import SaveReceipt
from hiresense.ranking import EvidenceReranker
from hiresense.second_opinion import (
    SecondOpinionRequest,
    SecondOpinionResult,
    SecondOpinionTask,
    second_opinion_records,
)
from hiresense.shortlist_agent.agent_memory import (
    LADDER,
    AgentMemory,
    DraftShortlist,
    RankingAdjustments,
    RequirementChange,
    RoundObservation,
    ShortlistEntry,
)
from hiresense.shortlist_agent.candidate_standing import (
    Standing,
    relaxation_gains,
    shows_the_role,
    standings,
    verdicts_by_candidate,
)
from hiresense.shortlist_agent.feedback_task import FeedbackTask
from hiresense.shortlist_agent.planner_task import PlannerTask, PlanningRequest, needs_choice
from hiresense.shortlist_agent.rationale_task import RationaleRequest, RationaleTask
from hiresense.shortlist_agent.recruiter_feedback import (
    PREFERENCE_BOOST,
    FeedbackEffect,
    FeedbackEffectKind,
    FeedbackRequest,
    ListedCandidate,
    RecruiterFeedback,
)
from hiresense.shortlist_agent.scenario_comparison import ScenarioComparison, compare_scenarios
from hiresense.shortlist_agent.search_planning import (
    NextStep,
    NextStepKind,
    RuleBasedPlanner,
    StoppingRules,
)
from hiresense.shortlist_agent.search_strategies import SearchStrategies
from hiresense.shortlist_agent.shortlist_builder import ShortlistBuilder
from hiresense.storage import (
    AssessmentRepository,
    FeedbackRepository,
    RequirementRepository,
    RunRepository,
)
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
    feedback: FeedbackRepository
    recorder: TraceRecorder


@dataclass(frozen=True, slots=True)
class AgentSkills:
    gateway: LLMGateway
    brief_parser: BriefParseTask
    second_opinion: SecondOpinionTask
    planner_task: PlannerTask
    rationale_task: RationaleTask
    feedback_task: FeedbackTask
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
        parallel_llm_calls: int = 5,
    ) -> None:
        self._stores = stores
        self._skills = skills
        self._limits = limits
        self._max_second_opinions = max_second_opinions
        self._parallel_llm_calls = max(1, parallel_llm_calls)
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
        requirements (candidates already read keep their verdicts and are not read again;
        anyone not yet checked on a new requirement is checked first).
        Rejected: the requirements stay as they were. A change the agent proposed lets it
        finish the search; one asked for in feedback goes back to the draft (after the
        feedback's own search, if it asked for one).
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
            decision=f"recruiter {verdict} the change: {change.describe()}"
            + ("; searching again with the new requirements" if approve else ""),
            latency_ms=0,
            input={"requirement_id": change.requirement_id, "approval_id": change.approval_id},
            output={"approved": approve, "version": change.version},
        )
        update: dict[str, object] = {
            "pending_change": None,
            "scenario_decision": "approved" if approve else "declined",
            "settled_requirement_ids": (*memory.settled_requirement_ids, change.requirement_id),
        }
        next_status = RunStatus.PLANNING
        if approve:
            self._stores.runs.advance_strategy(run_id)
            update |= {
                "pass_start": len(memory.observations),
                "strategy_index": 0,
                "pending_search": None,
                "feedback_search": False,
            }
        elif change.origin == "feedback":
            next_status = RunStatus.ACTING if memory.pending_search else RunStatus.ASSESSING
        self._save(run_id, memory.model_copy(update=update))
        return self._stores.runs.set_status(run_id, next_status)

    async def refine(self, run_id: str, text: str) -> ShortlistRun:
        """Apply the recruiter's feedback on the draft; the next ``advance`` re-ranks.

        The feedback is read into effects (by the LLM, checked by code, or by rules), stored
        with them, and applied to this run only: dropped or demoted candidates, preference
        weights, at most one extra search, and at most one must-have change, which is only
        proposed. Feedback that changes nothing leaves the draft as it is.
        """
        run = self._stores.runs.get(run_id)
        memory = self.memory(run_id)
        draft = memory.draft
        if run.status is not RunStatus.AWAITING_APPROVAL or draft is None:
            raise RunStateError(f"run {run_id} is {run.status}, not waiting for feedback")
        text = " ".join(text.split())
        if not text:
            raise RunStateError("the feedback is empty")
        requirements = self._requirements(run_id)
        described = _listed_candidates(
            draft, requirements, verdicts_by_candidate(self._stores.assessments.current(run_id))
        )
        request = FeedbackRequest(
            text, requirements, tuple(c.profile_id for c in described), described
        )
        result = self._skills.gateway.run(self._skills.feedback_task, request, run_id)
        feedback = RecruiterFeedback(
            feedback_id="",
            text=text,
            effects=result.value,
            read_by="llm" if result.outcome.used_llm else "rules",
        )
        return self._apply_feedback(run_id, memory, feedback, requirements)

    async def save_approved(
        self, run_id: str, approval_token: str, tools: ProfileToolsClient
    ) -> SaveReceipt:
        """Save the draft the recruiter approved, through the profile server.

        The server checks the token against exactly this shortlist; if it refuses, or the
        call fails, the error reaches the caller and the run stays awaiting approval.
        """
        run = self._stores.runs.get(run_id)
        draft = self.draft(run_id)
        if run.status is not RunStatus.AWAITING_APPROVAL or draft is None:
            raise RunStateError(f"run {run_id} is {run.status}, not waiting for approval")
        self._stores.recorder.record(
            run_id,
            StepAction.APPROVE_SHORTLIST,
            decision="recruiter approved the shortlist; saving it through the profile server",
            latency_ms=0,
            output={"shortlist": [e.profile_id for e in draft.members]},
        )
        receipt = await tools.save_shortlist(run_id, approval_token, draft.submission())
        self._stores.runs.set_status(run_id, RunStatus.SAVED)
        return receipt

    def reject(self, run_id: str, reason: str) -> ShortlistRun:
        """The recruiter rejected the draft; the run ends with their reason in the trace."""
        run = self._stores.runs.get(run_id)
        if run.status is not RunStatus.AWAITING_APPROVAL:
            raise RunStateError(f"run {run_id} is {run.status}, not waiting for approval")
        self._stores.recorder.record(
            run_id,
            StepAction.REJECT_SHORTLIST,
            decision=f"recruiter rejected the shortlist: {reason.strip()}",
            latency_ms=0,
            input={"reason": reason.strip()},
        )
        return self._stores.runs.set_status(run_id, RunStatus.REJECTED)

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
            await self._plan(run.run_id, tools)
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

    async def _plan(self, run_id: str, tools: ProfileToolsClient) -> None:
        memory = self.memory(run_id)
        step = self._choose(run_id, memory)
        if step.kind is NextStepKind.PROPOSE_CHANGE and not memory.checked_before_proposing:
            # Before asking the recruiter to relax a must-have, check the "not found" cases:
            # people who do meet it in other words shouldn't count as a reason to relax it.
            memory = memory.model_copy(update={"checked_before_proposing": True})
            self._save(run_id, memory)
            must_haves = [r for r in self._requirements(run_id) if r.is_must_have]
            if await self._second_opinions(run_id, must_haves, tools):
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
        for settled in memory.settled_requirement_ids:  # the recruiter already decided these
            gains.pop(settled, None)
        menu = self._skills.planner.menu(memory, requirements, gains)
        if not needs_choice(menu.options):
            return menu.rule_choice
        request = PlanningRequest(menu, requirements, memory.pass_observations)
        return self._skills.gateway.run(self._skills.planner_task, request, run_id).value

    def _propose_change(self, run_id: str, memory: AgentMemory, step: NextStep) -> None:
        """Ask the recruiter to make one must-have a preference; nothing changes until then."""
        current = {r.id: r for r in self._requirements(run_id)}
        target = current[step.requirement_id or ""]
        changed = _with_kind(target, RequirementKind.PREFERENCE)
        memory = memory.model_copy(update={"change_proposed": True})
        self._submit_change(
            run_id, memory, changed, reason=step.reason, gain=step.gain, origin="agent"
        )

    def _submit_change(
        self,
        run_id: str,
        memory: AgentMemory,
        changed: Requirement,
        *,
        reason: str,
        gain: int,
        origin: str,
        new_requirement: bool = False,
    ) -> None:
        """Store a requirement change as a proposal and pause for the recruiter's decision.

        The run's requirements don't change until it is approved. The scenario comparison
        (with it as a must-have and as a preference) is ready for the recruiter meanwhile.
        """
        approval_id = self._stores.requirements.propose_change(run_id, changed)
        change = RequirementChange(
            requirement_id=changed.id,
            requirement=changed.text,
            version=changed.version,
            approval_id=approval_id,
            reason=reason,
            gain=gain,
            to_kind=changed.kind,
            origin="feedback" if origin == "feedback" else "agent",
            new_requirement=new_requirement,
        )
        self._stores.recorder.record(
            run_id,
            StepAction.PROPOSE_REQUIREMENT_CHANGE,
            decision=f"{reason} (proposed: {change.describe()}; waiting for the recruiter)",
            latency_ms=0,
            output={
                "requirement_id": changed.id,
                "requirement": changed.text,
                "to": changed.kind.value,
                "new_requirement": new_requirement,
                "origin": change.origin,
                "candidates_it_would_qualify": gain,
                "approval_id": approval_id,
            },
        )
        memory = memory.model_copy(
            update={
                "pending_change": change,
                "scenario_target": changed.id,
                "scenario_decision": "awaiting the recruiter",
            }
        )
        memory = memory.model_copy(update={"scenarios": self._scenarios(run_id, memory)})
        self._save(run_id, memory)
        self._stores.runs.set_status(run_id, RunStatus.AWAITING_REQUIREMENT_APPROVAL)

    def _apply_feedback(
        self,
        run_id: str,
        memory: AgentMemory,
        feedback: RecruiterFeedback,
        requirements: Sequence[Requirement],
    ) -> ShortlistRun:
        """Change the run's state as the feedback asks: information for this run only."""
        number = len(memory.feedback) + 1
        adjust = memory.adjustments
        dropped, demoted = list(adjust.dropped_ids), list(adjust.demoted_ids)
        weights = dict(adjust.preference_weights)
        added: list[Requirement] = []
        search_term: str | None = None
        proposal: FeedbackEffect | None = None
        for index, effect in enumerate(feedback.effects, start=1):
            if effect.kind is FeedbackEffectKind.DROP and effect.profile_id:
                dropped.append(effect.profile_id)
            elif effect.kind is FeedbackEffectKind.DEMOTE and effect.profile_id:
                demoted.append(effect.profile_id)
            elif effect.kind is FeedbackEffectKind.PREFER:
                if effect.requirement_id:
                    weights[effect.requirement_id] = (
                        weights.get(effect.requirement_id, 1.0) + PREFERENCE_BOOST
                    )
                elif effect.term:
                    preference = _from_feedback(
                        f"FB{number}_{index}", effect.term, RequirementKind.PREFERENCE
                    )
                    added.append(preference)
                    weights[preference.id] = 1.0 + PREFERENCE_BOOST
            elif effect.kind is FeedbackEffectKind.SEARCH_MORE and effect.term:
                search_term = effect.term
            elif effect.kind in (
                FeedbackEffectKind.PROPOSE_MUST,
                FeedbackEffectKind.PROPOSE_PREFERENCE,
            ):
                proposal = effect
        if added:
            self._stores.requirements.add_active(run_id, added)
        feedback_id = self._stores.feedback.add(
            run_id,
            feedback.text,
            {
                "read_by": feedback.read_by,
                "effects": [e.model_dump(mode="json") for e in feedback.effects],
            },
            profile_id=next((e.profile_id for e in feedback.effects if e.profile_id), None),
        )
        changes_ranking = bool(
            dropped != list(adjust.dropped_ids)
            or demoted != list(adjust.demoted_ids)
            or weights != adjust.preference_weights
        )
        update: dict[str, object] = {
            "feedback": (
                *memory.feedback,
                feedback.model_copy(update={"feedback_id": feedback_id}),
            ),
            "adjustments": RankingAdjustments(
                dropped_ids=tuple(dict.fromkeys(dropped)),
                demoted_ids=tuple(dict.fromkeys(demoted)),
                preference_weights=weights,
            ),
        }
        current = [*requirements, *added]
        if search_term:
            update |= {
                "pending_search": self._skills.strategies.feedback_search(search_term, current),
                "feedback_search": True,
            }
        if search_term:
            next_status = RunStatus.ACTING
        elif changes_ranking:
            next_status = RunStatus.ASSESSING
        else:
            next_status = RunStatus.AWAITING_APPROVAL
        self._stores.recorder.record(
            run_id,
            StepAction.APPLY_FEEDBACK,
            decision=_feedback_decision(feedback.effects, next_status, proposal is not None),
            latency_ms=0,
            input={"feedback": feedback.text, "read_by": feedback.read_by},
            output={
                "effects": [e.describe() for e in feedback.effects],
                "dropped": list(dict.fromkeys(dropped)),
                "demoted": list(dict.fromkeys(demoted)),
                "preference_weights": weights,
                "new_preferences": [r.text for r in added],
                "search": search_term,
            },
        )
        memory = memory.model_copy(update=update)
        if proposal is not None:
            changed, new = self._feedback_change(proposal, current, number)
            self._submit_change(
                run_id,
                memory,
                changed,
                reason=f"the recruiter asked: {proposal.reason or feedback.text}",
                gain=self._gain(run_id, changed),
                origin="feedback",
                new_requirement=new,
            )
            return self._stores.runs.get(run_id)
        self._save(run_id, memory)
        return self._stores.runs.set_status(run_id, next_status)

    def _feedback_change(
        self, effect: FeedbackEffect, requirements: Sequence[Requirement], number: int
    ) -> tuple[Requirement, bool]:
        """The changed requirement a feedback proposal asks for, and whether it is new."""
        to = (
            RequirementKind.MUST
            if effect.kind is FeedbackEffectKind.PROPOSE_MUST
            else RequirementKind.PREFERENCE
        )
        existing = next((r for r in requirements if r.id == effect.requirement_id), None)
        if existing is not None:
            return _with_kind(existing, to), False
        return _from_feedback(f"FB{number}_must", effect.term or "", to), True

    def _gain(self, run_id: str, changed: Requirement) -> int:
        """Candidates already read who would qualify if this became a preference."""
        if changed.kind is not RequirementKind.PREFERENCE:
            return 0
        must_haves = [r for r in self._requirements(run_id) if r.is_must_have]
        gains = relaxation_gains(must_haves, self._stores.assessments.current(run_id))
        return gains.get(changed.id, 0)

    def _scenarios(self, run_id: str, memory: AgentMemory) -> ScenarioComparison | None:
        if memory.scenario_target is None:
            return None
        return compare_scenarios(
            self._requirements(run_id),
            memory.scenario_target,
            self._stores.assessments.current(run_id),
            memory.seen_ids,
            decision=memory.scenario_decision,
            left_out=memory.adjustments.dropped_ids,
        )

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
        await self._score_new_requirements(run_id, memory, requirements, tools)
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
            provisional=totals[Standing.PROVISIONAL]
            + totals[Standing.SECOND_OPINION]
            + totals[Standing.UNCHECKED],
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
        last = memory.last_observation
        if memory.feedback_search:  # the one search the recruiter asked for: back to the draft
            self._stores.recorder.record(
                run_id,
                StepAction.REFLECT,
                decision="searched once as the recruiter asked; re-ranking with what was found",
                latency_ms=0,
                input=last.summary() if last else None,
                output={"state": "feedback_search_done", "stop": True},
            )
            self._save(run_id, memory.model_copy(update={"feedback_search": False}))
            self._stores.runs.set_status(run_id, RunStatus.ASSESSING)
            return
        decision = self._skills.stopping.check(memory)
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
        await self._score_new_requirements(run_id, memory, requirements, tools)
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
                adjustments=memory.adjustments,
            )
            step.output = {
                "shortlist": [e.profile_id for e in draft.members],
                "provisional": [e.profile_id for e in draft.provisional],
                "unchecked": list(draft.unchecked_ids),
                "excluded": draft.excluded,
                "reranked_by": "cross-encoder"
                if self._skills.reranker.is_available
                else "retrieval order (no cross-encoder)",
            }
            step.decision = (
                f"{len(draft.members)} on the shortlist, {len(draft.provisional)} provisional, "
                f"{draft.excluded} excluded"
                + (
                    f", {len(draft.unchecked_ids)} not checked (LLM check limit)"
                    if draft.unchecked_ids
                    else ""
                )
            )
        draft = self._with_rationales(run_id, draft)
        self._stores.recorder.record(
            run_id,
            StepAction.REQUEST_APPROVAL,
            decision="shortlist ready: waiting for the recruiter to approve, refine or reject",
            latency_ms=0,
            output={"stop_reason": draft.stop_reason, "partial": draft.partial},
        )
        update = {"draft": draft, "scenarios": self._scenarios(run_id, memory)}
        self._save(run_id, memory.model_copy(update=update))
        self._stores.runs.set_status(run_id, RunStatus.AWAITING_APPROVAL)

    async def _score_new_requirements(
        self,
        run_id: str,
        memory: AgentMemory,
        requirements: Sequence[Requirement],
        tools: ProfileToolsClient,
    ) -> None:
        """Check candidates already read against requirements added after they were read
        (a preference from feedback, an approved new must-have). Excluded candidates stay
        excluded whatever else they show, so they aren't read again."""
        current = self._stores.assessments.current(run_id)
        records = verdicts_by_candidate(current)
        places = standings([r for r in requirements if r.is_must_have], current)
        assessed: list[RequirementAssessment] = []
        checked: list[str] = []
        for profile_id in memory.seen_ids:
            if places.get(profile_id) is Standing.EXCLUDED:
                continue
            missing = [r for r in requirements if r.id not in records.get(profile_id, {})]
            if not missing:
                continue
            candidate = await self._profile(run_id, profile_id, tools)
            if candidate is not None:
                assessed.extend(self._skills.scorer.assess_all(missing, candidate))
                checked.append(profile_id)
        if not assessed:
            return
        new_ids = sorted({a.requirement_id for a in assessed})
        step = self._stores.recorder.record(
            run_id,
            StepAction.ASSESS_CANDIDATES,
            decision=f"checked {len(checked)} candidate(s) already read against "
            f"requirement(s) added since: {', '.join(new_ids)}",
            latency_ms=0,
            input={"profile_ids": checked, "requirement_ids": new_ids},
        )
        self._stores.assessments.append(
            run_id, [_by_rules(a, trace_seq=step.seq) for a in assessed]
        )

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
    ) -> int:
        """Ask the LLM about candidates kept out only by "not found", most promising first.
        Returns how many candidates were checked or marked unchecked.

        Beyond the per-run limit, the cases are recorded as unchecked: unknown, so the
        candidate is provisional rather than silently excluded.
        """
        current = self._stores.assessments.current(run_id)
        places = standings(must_haves, current)
        records = verdicts_by_candidate(current)
        cases: list[tuple[NormalizedProfile, tuple[Requirement, ...], bool, float]] = []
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
            shows = shows_the_role(must_haves, records[profile_id])
            cases.append((candidate, open_ones, shows, promise))
        # Those showing something of the role first, then the most promising; stable, so
        # ties keep the order found.
        cases.sort(key=lambda case: (not case[2], -case[3]))

        used = self.memory(run_id).second_opinions_used
        remaining = max(0, self._max_second_opinions - used)
        checked, unchecked = cases[:remaining], cases[remaining:]
        if checked:
            memory = self.memory(run_id)
            update = {"second_opinions_used": used + len(checked)}
            self._save(run_id, memory.model_copy(update=update))
        # Independent checks, so they run a few at a time; the gateway's budget check holds
        # for calls in flight together. Results are stored in the order the cases were ranked.
        limit = asyncio.Semaphore(self._parallel_llm_calls)

        async def check(
            candidate: NormalizedProfile, open_ones: tuple[Requirement, ...]
        ) -> TaskResult[SecondOpinionResult]:
            async with limit:
                return await asyncio.to_thread(
                    self._skills.gateway.run,
                    self._skills.second_opinion,
                    SecondOpinionRequest(candidate, open_ones),
                    run_id,
                )

        results = await asyncio.gather(*(check(c, o) for c, o, _, _ in checked))
        for result in results:
            self._stores.assessments.append(run_id, second_opinion_records(result))
        if unchecked:
            step = self._stores.recorder.record(
                run_id,
                StepAction.SECOND_OPINION,
                decision=f"{len(unchecked)} candidate(s) not checked (limit of "
                f"{self._max_second_opinions} per run): left unknown, so provisional",
                latency_ms=0,
                output={"profile_ids": [c.id for c, _, _, _ in unchecked]},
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
                    for candidate, open_ones, _, _ in unchecked
                    for requirement in open_ones
                ],
            )
        return len(cases)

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


def _listed_candidates(
    draft: DraftShortlist,
    requirements: Sequence[Requirement],
    records: Mapping[str, Mapping[str, AssessmentRecord]],
) -> tuple[ListedCandidate, ...]:
    """Everyone on the draft, described for the feedback reader (no names, nothing personal).
    Each flag names the requirement it is about ("stale: Rust"), so feedback like "rank
    people whose Rust is stale lower" can be matched to candidates."""
    texts = {r.id: r.text for r in requirements}

    def flags(profile_id: str) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                f"{flag.value}: {texts.get(requirement_id, requirement_id)}"
                for requirement_id, record in records.get(profile_id, {}).items()
                for flag in record.assessment.flags
            )
        )

    described = [
        ListedCandidate(
            profile_id=e.profile_id,
            place=f"{'shortlist' if e.standing == 'qualified' else 'provisional'} #{e.rank}",
            title=e.title,
            flags=flags(e.profile_id),
            unconfirmed=e.unconfirmed,
        )
        for e in (*draft.members, *draft.provisional)
    ]
    described += [
        ListedCandidate(
            profile_id=pid, place="qualified, beyond the five", title=None, flags=(), unconfirmed=()
        )
        for pid in draft.more_qualified_ids
    ]
    return tuple(described)


def _with_kind(requirement: Requirement, kind: RequirementKind) -> Requirement:
    """The next version of a requirement, as another kind."""
    return Requirement.model_validate(
        requirement.model_dump() | {"kind": kind, "version": requirement.version + 1}
    )


def _from_feedback(requirement_id: str, text: str, kind: RequirementKind) -> Requirement:
    """A requirement the recruiter named in feedback; checked like any skill or term."""
    return Requirement(
        id=requirement_id,
        kind=kind,
        text=text,
        category=RequirementCategory.OTHER,
        source=RequirementSource.FEEDBACK,
    )


def _feedback_decision(
    effects: Sequence[FeedbackEffect], next_status: RunStatus, proposing: bool
) -> str:
    if all(e.kind is FeedbackEffectKind.NONE for e in effects):
        return f"feedback recorded, nothing changed: {effects[0].reason}"
    what = "; ".join(e.describe() for e in effects)
    if proposing:
        then = "the requirement change waits for the recruiter's approval"
    elif next_status is RunStatus.ACTING:
        then = "searching once more, then re-ranking"
    else:
        then = "re-ranking the draft"
    return f"feedback applied for this run only ({what}); {then}"


def _count(places: Iterable[Standing]) -> dict[Standing, int]:
    counts = dict.fromkeys(Standing, 0)
    for place in places:
        counts[place] += 1
    return counts
