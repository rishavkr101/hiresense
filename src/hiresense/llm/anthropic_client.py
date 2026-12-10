"""The Anthropic adapter: Claude through the official ``anthropic`` SDK.

JSON answers use structured outputs (``output_config.format``), so a complete reply always
matches the schema. ``effort`` controls how much the model thinks before answering; the
thinking is hidden but counts as output tokens, so the task's output cap covers it.
Sampling parameters (temperature, top_p) are never sent: current models reject them.
"""

from __future__ import annotations

from typing import Any

import anthropic

from hiresense.llm.chat_model_client import (
    ChatCompletion,
    ChatRequest,
    CompletionStop,
    LLMProviderError,
)

_STOPS = {
    "end_turn": CompletionStop.COMPLETE,
    "stop_sequence": CompletionStop.COMPLETE,
    "max_tokens": CompletionStop.TRUNCATED,
    "refusal": CompletionStop.REFUSED,
}


class AnthropicClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        timeout_seconds: float,
        network_retries: int,
        effort: str | None = None,
        sdk_client: anthropic.Anthropic | None = None,
    ) -> None:
        self._model = model
        self._effort = effort
        self._client = sdk_client or anthropic.Anthropic(
            api_key=api_key, timeout=timeout_seconds, max_retries=network_retries
        )

    @property
    def provider(self) -> str:
        return "anthropic"

    @property
    def model(self) -> str:
        return self._model

    def count_input_tokens(self, request: ChatRequest) -> int:
        try:
            counted = self._client.messages.count_tokens(
                model=self._model,
                system=request.system,
                messages=_messages(request),
                output_config=self._output_config(request),  # the format prompt counts too
            )
        except anthropic.APIError as error:
            raise LLMProviderError(f"token count failed: {_describe(error)}") from error
        return int(counted.input_tokens)

    def complete(self, request: ChatRequest) -> ChatCompletion:
        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=request.max_output_tokens,
                system=request.system,
                messages=_messages(request),
                output_config=self._output_config(request),
            )
        except anthropic.APIError as error:
            raise LLMProviderError(_describe(error)) from error
        text = "".join(block.text for block in response.content if block.type == "text")
        return ChatCompletion(
            text=text,
            tokens_in=response.usage.input_tokens,
            tokens_out=response.usage.output_tokens,
            stop=_STOPS.get(str(response.stop_reason), CompletionStop.COMPLETE),
        )

    def _output_config(self, request: ChatRequest) -> Any:
        config: dict[str, Any] = {"format": {"type": "json_schema", "schema": request.json_schema}}
        if self._effort:
            config["effort"] = self._effort
        return config


def _messages(request: ChatRequest) -> Any:
    return [{"role": message.role, "content": message.content} for message in request.messages]


def _describe(error: anthropic.APIError) -> str:
    status = getattr(error, "status_code", None)
    prefix = f"HTTP {status}: " if status else ""
    return f"{prefix}{type(error).__name__}: {error.message}"
