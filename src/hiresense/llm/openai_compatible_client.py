"""The adapter for OpenAI-compatible APIs: Groq, OpenAI, Cerebras and others.

Selected with ``LLM_PROVIDER=openai_compatible`` and ``LLM_BASE_URL``. Tested live through
OpenRouter (Qwen, and Groq-served models).

JSON answers use ``response_format`` with a strict JSON schema by default. For models whose
host offers only plain JSON mode (``LLM_JSON_MODE=json_object``), the schema is put in the
instructions instead; the gateway's validation and single repair attempt catch any reply
that doesn't fit, exactly as they do for strict schemas.

On OpenRouter, ``LLM_PROVIDER_ORDER`` (e.g. ``Groq``) pins the hosts that may serve the
model, with no fallback to others, so speed and price are the ones chosen.

These APIs have no token-counting endpoint, so input tokens are over-estimated from the
text length for the budget check; the real counts the provider reports are what gets
recorded and charged.
"""

from __future__ import annotations

import json
import math
from enum import StrEnum
from typing import Any

import openai

from hiresense.llm.chat_model_client import (
    ChatCompletion,
    ChatRequest,
    CompletionStop,
    LLMProviderError,
)

# Characters per token, set low on purpose: most tokenizers average about 4 characters per
# token on English, so dividing by 3 over-estimates, which is the safe side for a budget.
_CAUTIOUS_CHARS_PER_TOKEN = 3
_PER_MESSAGE_OVERHEAD_TOKENS = 8

_STOPS = {
    "stop": CompletionStop.COMPLETE,
    "length": CompletionStop.TRUNCATED,
    "content_filter": CompletionStop.REFUSED,
}


class JsonMode(StrEnum):
    JSON_SCHEMA = "json_schema"  # the host enforces the schema (strict structured outputs)
    JSON_OBJECT = "json_object"  # the host guarantees JSON only; the schema is in the prompt


class OpenAICompatibleClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str,
        *,
        timeout_seconds: float,
        network_retries: int,
        json_mode: JsonMode = JsonMode.JSON_SCHEMA,
        provider_order: tuple[str, ...] = (),
        sdk_client: openai.OpenAI | None = None,
    ) -> None:
        self._model = model
        self._json_mode = json_mode
        self._provider_order = provider_order
        self._client = sdk_client or openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=network_retries,
        )

    @property
    def provider(self) -> str:
        return "openai_compatible"

    @property
    def model(self) -> str:
        return self._model

    def count_input_tokens(self, request: ChatRequest) -> int:
        characters = len(request.system) + len(json.dumps(request.json_schema))
        characters += sum(len(message.content) for message in request.messages)
        overhead = _PER_MESSAGE_OVERHEAD_TOKENS * (len(request.messages) + 1)
        return math.ceil(characters / _CAUTIOUS_CHARS_PER_TOKEN) + overhead

    def complete(self, request: ChatRequest) -> ChatCompletion:
        system = request.system
        response_format: Any  # the SDK types each format separately
        if self._json_mode is JsonMode.JSON_OBJECT:
            system += (
                "\n\nAnswer with one JSON object only, matching this JSON schema exactly "
                "(every required field, no others):\n" + json.dumps(request.json_schema)
            )
            response_format = {"type": "json_object"}
        else:
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": request.schema_name,
                    "schema": request.json_schema,
                    "strict": True,
                },
            }
        messages: list[Any] = [{"role": "system", "content": system}]
        messages += [{"role": m.role, "content": m.content} for m in request.messages]
        extra_body = (
            {"provider": {"order": list(self._provider_order), "allow_fallbacks": False}}
            if self._provider_order
            else None
        )
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                max_completion_tokens=request.max_output_tokens,
                response_format=response_format,
                extra_body=extra_body,
            )
        except openai.APIError as error:
            raise LLMProviderError(f"{type(error).__name__}: {error.message}") from error
        choice = response.choices[0]
        usage = response.usage
        stop = _STOPS.get(str(choice.finish_reason), CompletionStop.COMPLETE)
        if getattr(choice.message, "refusal", None):
            stop = CompletionStop.REFUSED
        return ChatCompletion(
            text=choice.message.content or "",
            tokens_in=usage.prompt_tokens if usage else 0,
            tokens_out=usage.completion_tokens if usage else 0,
            stop=stop,
        )
