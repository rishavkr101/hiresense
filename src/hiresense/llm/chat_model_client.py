"""The one interface the rest of the system uses to talk to a language model.

A provider (Anthropic, or any OpenAI-compatible API such as Groq) is an adapter behind
this interface. Requests and replies are plain data, so the gateway, the cache and the
tests never depend on a provider's SDK.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal, Protocol


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True, slots=True)
class ChatRequest:
    """One request for a JSON answer that matches ``json_schema``."""

    system: str
    messages: tuple[ChatMessage, ...]
    schema_name: str
    json_schema: dict[str, Any] = field(hash=False)
    max_output_tokens: int  # includes any hidden thinking the model does

    def with_repair(self, bad_reply: str, problems: list[str]) -> ChatRequest:
        """The same request, followed by the rejected reply and what was wrong with it."""
        listed = "\n".join(f"- {problem}" for problem in problems)
        follow_up = (
            "That answer could not be used:\n"
            f"{listed}\n"
            "Reply again with the complete corrected JSON only."
        )
        return ChatRequest(
            system=self.system,
            messages=(
                *self.messages,
                ChatMessage("assistant", bad_reply),
                ChatMessage("user", follow_up),
            ),
            schema_name=self.schema_name,
            json_schema=self.json_schema,
            max_output_tokens=self.max_output_tokens,
        )

    def fingerprint(self) -> str:
        """A stable hash of everything that shapes the reply (used to key recorded replies)."""
        payload = {
            "system": self.system,
            "messages": [[message.role, message.content] for message in self.messages],
            "schema_name": self.schema_name,
            "schema": self.json_schema,
            "max_output_tokens": self.max_output_tokens,
        }
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


class CompletionStop(StrEnum):
    COMPLETE = "complete"  # the model finished its answer
    TRUNCATED = "truncated"  # it hit max_output_tokens; the JSON is probably cut off
    REFUSED = "refused"  # the model declined; the text is not an answer


@dataclass(frozen=True, slots=True)
class ChatCompletion:
    text: str
    tokens_in: int
    tokens_out: int
    stop: CompletionStop


class LLMProviderError(RuntimeError):
    """The provider could not be reached or rejected the request, after the SDK's own
    retries. The gateway turns this into a fallback; it never stops a run."""


class ChatModelClient(Protocol):
    @property
    def provider(self) -> str:
        """e.g. 'anthropic'; part of every recording's key."""
        ...

    @property
    def model(self) -> str: ...

    def count_input_tokens(self, request: ChatRequest) -> int:
        """Input tokens the request will use: exact where the provider can count them,
        otherwise a cautious over-estimate. Used for the budget check before a call."""
        ...

    def complete(self, request: ChatRequest) -> ChatCompletion:
        """Send the request. Raises ``LLMProviderError`` if no reply could be obtained."""
        ...
