"""A model client that replays scripted replies, so LLM paths are tested with no network."""

from __future__ import annotations

from collections.abc import Iterable

from hiresense.llm import ChatCompletion, ChatRequest, CompletionStop, LLMProviderError


def reply(
    text: str,
    *,
    tokens_in: int = 100,
    tokens_out: int = 50,
    stop: CompletionStop = CompletionStop.COMPLETE,
) -> ChatCompletion:
    return ChatCompletion(text=text, tokens_in=tokens_in, tokens_out=tokens_out, stop=stop)


class ScriptedChatClient:
    """Returns the scripted replies in order; an exception in the script is raised instead."""

    def __init__(
        self,
        replies: Iterable[ChatCompletion | LLMProviderError] = (),
        *,
        input_tokens: int = 100,
        model: str = "claude-opus-5-5",
    ) -> None:
        self._replies = list(replies)
        self._input_tokens = input_tokens
        self._model = model
        self.requests: list[ChatRequest] = []

    @property
    def provider(self) -> str:
        return "scripted"

    @property
    def model(self) -> str:
        return self._model

    def count_input_tokens(self, request: ChatRequest) -> int:
        return self._input_tokens

    def complete(self, request: ChatRequest) -> ChatCompletion:
        self.requests.append(request)
        if not self._replies:
            raise AssertionError("the model was called more times than scripted")
        next_reply = self._replies.pop(0)
        if isinstance(next_reply, LLMProviderError):
            raise next_reply
        return next_reply
