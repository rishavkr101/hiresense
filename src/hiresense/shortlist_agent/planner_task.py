"""The LLM planner: choose the next move from the menu the rules allow.

The rules list every valid move (another page, a rung not yet tried, finish, or proposing
that a must-have become a preference) and their own choice. The model reads what each
search found and picks one option by number, with a reason. Code accepts only an option
on the menu; anything else is repaired once, then the rules' choice stands. Asked nothing
when there is only one option.

What the model adds over the rules is judgement on the evidence: whether a thin round is
worth a broader search or the brief simply has few fits, and whether relaxing a must-have
is a reasonable thing to put to the recruiter. It can't apply a change itself: a proposal
pauses the run for the recruiter.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from pydantic import BaseModel, ConfigDict, Field

from hiresense.llm import InvalidDraftError, LLMTask
from hiresense.models import Requirement, StepAction
from hiresense.shortlist_agent.agent_memory import RoundObservation
from hiresense.shortlist_agent.search_planning import NextStep, PlanningMenu

MAX_REASON_LENGTH = 300


@dataclass(frozen=True, slots=True)
class PlanningRequest:
    menu: PlanningMenu
    requirements: tuple[Requirement, ...]
    rounds: tuple[RoundObservation, ...]  # this pass: the searches with these requirements


class PlanDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    option: int = Field(description="The number of the chosen option")
    reason: str = Field(description="One sentence: why this option, from what was observed")


SYSTEM_PROMPT = """\
You plan the candidate search of a recruiting agent. After each search you see what it
found and a numbered list of the moves allowed now. Choose exactly one, by its number, and
give a one-sentence reason based on what was observed.

How to choose:
- Broaden the search (synonyms, then search by meaning) when the strict search finds few
  qualified people; another page of the same search is only worth it while pages are full
  of usable candidates.
- Finish when more searching is unlikely to find qualified people.
- An option to "ask the recruiter" changes nothing by itself: it pauses the search and puts
  the question to the recruiter, who decides. When few people qualify and the search is
  exhausted, asking is usually better than finishing with a near-empty shortlist, because
  the recruiter, not you, decides whether the requirement can bend. Prefer the option that
  would qualify the most people. Finish instead only if that requirement is the core of
  the role (its main skill), which no recruiter would drop.
You can only choose from the options given.\
"""


class PlannerTask(LLMTask[PlanningRequest, PlanDraft, NextStep]):
    name = "plan_next_step"
    action = StepAction.PLAN
    draft_model = PlanDraft
    max_output_tokens = 1500
    system_prompt = SYSTEM_PROMPT

    def user_message(self, task_input: PlanningRequest) -> str:
        requirements = "\n".join(
            f"- {r.id} ({r.kind.value}, {r.category.value}): {r.text}"
            for r in task_input.requirements
        )
        rounds = "\n".join(_describe_round(o) for o in task_input.rounds) or "- none yet"
        options = "\n".join(
            f"{number}. {step.label()}: {step.reason}"
            for number, step in enumerate(task_input.menu.options, start=1)
        )
        return (
            f"Requirements:\n{requirements}\n\n"
            f"Searches so far (totals are over everyone assessed):\n{rounds}\n\n"
            f"Where the search stands: {task_input.menu.state.reason}\n\n"
            f"Options:\n{options}"
        )

    def interpret(self, draft: PlanDraft, task_input: PlanningRequest) -> NextStep:
        options = task_input.menu.options
        problems = []
        if not 1 <= draft.option <= len(options):
            problems.append(f"option must be a number from 1 to {len(options)}")
        reason = " ".join(draft.reason.split())
        if not reason:
            problems.append("give a reason")
        elif len(reason) > MAX_REASON_LENGTH:
            problems.append(f"keep the reason under {MAX_REASON_LENGTH} characters")
        if problems:
            raise InvalidDraftError(problems)
        return replace(options[draft.option - 1], reason=reason)

    def fallback(self, task_input: PlanningRequest) -> NextStep:
        return task_input.menu.rule_choice

    def describe_input(self, task_input: PlanningRequest) -> object:
        return {
            "state": task_input.menu.state.state.value,
            "options": [step.label() for step in task_input.menu.options],
            "rule_choice": task_input.menu.rule_choice.label(),
        }

    def describe_result(self, result: NextStep) -> object:
        return {"choice": result.label(), "reason": result.reason}


def needs_choice(options: Sequence[NextStep]) -> bool:
    """Only a real choice goes to the LLM: a single option is simply taken."""
    return len(options) > 1


def _describe_round(observation: RoundObservation) -> str:
    return (
        f"- round {observation.round}, {observation.strategy}: {observation.hits} new, "
        f"{observation.viable} usable, {observation.screened_out} screened out; totals "
        f"{observation.qualified} qualified, {observation.provisional} provisional, "
        f"{observation.excluded} excluded"
    )
