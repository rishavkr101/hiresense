"""The provider adapters, the strict schema and the price table, with fake SDK objects."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest
from pydantic import BaseModel, Field

from hiresense.llm import (
    AnthropicClient,
    ChatMessage,
    ChatRequest,
    CompletionStop,
    JsonMode,
    ModelPrice,
    OpenAICompatibleClient,
    PriceTable,
    UnknownModelPriceError,
    strict_json_schema,
)


class Inner(BaseModel):
    label: str = Field(min_length=1, max_length=40)


class Outer(BaseModel):
    count: int = Field(ge=0, le=10)
    kind: Literal["a", "b"]
    note: str | None = None
    items: list[Inner] = Field(min_length=2)


REQUEST = ChatRequest(
    system="Be exact.",
    messages=(ChatMessage("user", "Parse this."),),
    schema_name="outer",
    json_schema=strict_json_schema(Outer),
    max_output_tokens=800,
)


def _objects(node: object) -> list[dict[str, Any]]:
    if isinstance(node, dict):
        found = [node] if node.get("type") == "object" else []
        return found + [o for value in node.values() for o in _objects(value)]
    if isinstance(node, list):
        return [o for item in node for o in _objects(item)]
    return []


def test_the_strict_schema_closes_every_object_and_drops_unsupported_constraints() -> None:
    schema = strict_json_schema(Outer)
    text = str(schema)

    for obj in _objects(schema):
        assert obj["additionalProperties"] is False
        assert sorted(obj["required"]) == sorted(obj["properties"])
    for keyword in ("minLength", "maxLength", "minimum", "maximum", "default", "'title'"):
        assert keyword not in text


class FakeAnthropicMessages:
    def __init__(self, stop_reason: str = "end_turn") -> None:
        self.stop_reason = stop_reason
        self.create_kwargs: dict[str, Any] = {}
        self.count_kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> Any:
        self.create_kwargs = kwargs
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text='{"count": 1}'),
            ],
            usage=SimpleNamespace(input_tokens=321, output_tokens=45),
            stop_reason=self.stop_reason,
        )

    def count_tokens(self, **kwargs: Any) -> Any:
        self.count_kwargs = kwargs
        return SimpleNamespace(input_tokens=318)


def _anthropic(messages: FakeAnthropicMessages, effort: str | None = "low") -> AnthropicClient:
    sdk = SimpleNamespace(messages=messages)
    return AnthropicClient(
        "key",
        "claude-opus-5-5",
        timeout_seconds=5,
        network_retries=0,
        effort=effort,
        sdk_client=sdk,  # type: ignore[arg-type]
    )


def test_anthropic_requests_structured_json_and_never_sampling_parameters() -> None:
    messages = FakeAnthropicMessages()

    completion = _anthropic(messages).complete(REQUEST)

    sent = messages.create_kwargs
    assert sent["output_config"] == {
        "format": {"type": "json_schema", "schema": REQUEST.json_schema},
        "effort": "low",
    }
    assert sent["max_tokens"] == 800
    assert "temperature" not in sent
    assert "top_p" not in sent
    assert completion.text == '{"count": 1}'  # thinking blocks are not part of the answer
    assert (completion.tokens_in, completion.tokens_out) == (321, 45)
    assert completion.stop is CompletionStop.COMPLETE


def test_anthropic_counts_input_tokens_including_the_output_format() -> None:
    messages = FakeAnthropicMessages()

    assert _anthropic(messages).count_input_tokens(REQUEST) == 318
    assert "output_config" in messages.count_kwargs


@pytest.mark.parametrize(
    ("stop_reason", "stop"),
    [("max_tokens", CompletionStop.TRUNCATED), ("refusal", CompletionStop.REFUSED)],
)
def test_anthropic_stop_reasons(stop_reason: str, stop: CompletionStop) -> None:
    completion = _anthropic(FakeAnthropicMessages(stop_reason)).complete(REQUEST)

    assert completion.stop is stop


class FakeOpenAICompletions:
    def __init__(self, finish_reason: str = "stop") -> None:
        self.finish_reason = finish_reason
        self.kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason=self.finish_reason,
                    message=SimpleNamespace(content='{"count": 2}', refusal=None),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=200, completion_tokens=30),
        )


def _openai(completions: FakeOpenAICompletions, **options: Any) -> OpenAICompatibleClient:
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return OpenAICompatibleClient(
        "key",
        "openai/gpt-oss-120b",
        "https://api.groq.com/openai/v1",
        timeout_seconds=5,
        network_retries=0,
        sdk_client=sdk,  # type: ignore[arg-type]
        **options,
    )


def test_openai_compatible_requests_a_strict_json_schema() -> None:
    completions = FakeOpenAICompletions()

    completion = _openai(completions).complete(REQUEST)

    sent = completions.kwargs
    assert sent["response_format"]["json_schema"]["strict"] is True
    assert sent["max_completion_tokens"] == 800
    assert sent["messages"][0] == {"role": "system", "content": "Be exact."}
    assert "temperature" not in sent
    assert (completion.text, completion.tokens_in, completion.tokens_out) == (
        '{"count": 2}',
        200,
        30,
    )


def test_openai_compatible_plain_json_mode_puts_the_schema_in_the_instructions() -> None:
    completions = FakeOpenAICompletions()

    _openai(completions, json_mode=JsonMode.JSON_OBJECT).complete(REQUEST)

    sent = completions.kwargs
    assert sent["response_format"] == {"type": "json_object"}
    assert sent["messages"][0]["content"].startswith("Be exact.")
    assert '"count"' in sent["messages"][0]["content"]


def test_openai_compatible_pins_the_hosts_with_no_fallback() -> None:
    completions = FakeOpenAICompletions()

    _openai(completions, provider_order=("Groq",)).complete(REQUEST)
    pinned = completions.kwargs["extra_body"]
    _openai(completions).complete(REQUEST)

    assert pinned == {"provider": {"order": ["Groq"], "allow_fallbacks": False}}
    assert completions.kwargs["extra_body"] is None


def test_openai_compatible_marks_a_cut_off_reply() -> None:
    completion = _openai(FakeOpenAICompletions("length")).complete(REQUEST)

    assert completion.stop is CompletionStop.TRUNCATED


def test_openai_compatible_over_estimates_input_tokens() -> None:
    characters = len(REQUEST.system) + len(str(REQUEST.json_schema)) + len("Parse this.")

    assert _openai(FakeOpenAICompletions()).count_input_tokens(REQUEST) > characters / 4


def test_prices_come_from_the_table_and_unknown_models_are_refused() -> None:
    table = PriceTable.from_yaml_file(
        Path(__file__).resolve().parents[2] / "config" / "prices.yaml"
    )

    assert table.price_of("claude-opus-5-5") == ModelPrice(input=4.0, output=20.0)
    assert table.price_of("claude-opus-5-5").cost(1_000_000, 100_000) == pytest.approx(6.0)
    with pytest.raises(UnknownModelPriceError, match=r"prices\.yaml"):
        table.price_of("gpt-9")


def test_a_repair_request_carries_the_rejected_reply_and_the_problems() -> None:
    repaired = REQUEST.with_repair('{"count": 99}', ["count: must be at most 10"])

    assert repaired.messages[-2] == ChatMessage("assistant", '{"count": 99}')
    assert "count: must be at most 10" in repaired.messages[-1].content
    assert repaired.fingerprint() != REQUEST.fingerprint()
