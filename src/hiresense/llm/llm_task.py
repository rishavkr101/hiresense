"""What one kind of LLM work needs: a prompt, a reply format, checks, and a fallback.

A task is the unit the gateway runs. Adding an LLM step to the agent means writing one
task class; budget, recording, repair and tracing come from the gateway.

Two types per task:
- the **draft**: the JSON shape the model fills in (a Pydantic model, sent as the schema);
- the **result**: what the rest of the system uses, built from a draft by ``interpret``
  (which applies every check code can do) or produced without any LLM by ``fallback``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel

from hiresense.models import StepAction


class InvalidDraftError(ValueError):
    """The model's answer was well-formed JSON but broke a rule code checks."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


class LLMTask[TaskInput, Draft: BaseModel, Result](ABC):
    name: str  # e.g. "parse_brief"; also the schema's name
    action: StepAction  # how the step appears in the trace
    draft_model: type[Draft]
    max_output_tokens: int  # the cap for one reply, hidden thinking included
    system_prompt: str

    @abstractmethod
    def user_message(self, task_input: TaskInput) -> str:
        """The request, with any untrusted text clearly marked as data."""

    @abstractmethod
    def interpret(self, draft: Draft, task_input: TaskInput) -> Result:
        """Check the draft against the input and build the result.

        Raises ``InvalidDraftError`` listing every problem found; the gateway sends those
        problems back to the model once, then falls back.
        """

    @abstractmethod
    def fallback(self, task_input: TaskInput) -> Result:
        """A result produced without the LLM: deterministic, and always safe to use."""

    @abstractmethod
    def describe_input(self, task_input: TaskInput) -> object:
        """What the trace records about the input: IDs and short text, never whole profiles."""

    def describe_result(self, result: Result) -> object:
        """What the trace records about the result."""
        return result
