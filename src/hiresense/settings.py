"""Typed application settings, read from environment variables and an optional ``.env``.

This is the only module that reads the environment. Everything else receives a
``Settings`` instance (or the specific values it needs) from the composition root, which
keeps components testable without patching globals.

Defaults are chosen so that the service runs with **no credentials**: ``LLM_MODE=mock``.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, PositiveFloat, PositiveInt, SecretStr, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from hiresense.models.year_month import YearMonth


class LLMMode(StrEnum):
    LIVE = "live"  # call the configured OpenAI-compatible endpoint
    MOCK = "mock"  # deterministic rule-based stand-ins, no network
    REPLAY = "replay"  # serve recorded responses from the cache, no network


class LLMProvider(StrEnum):
    ANTHROPIC = "anthropic"  # the Anthropic Messages API, through the official SDK
    OPENAI_COMPATIBLE = "openai_compatible"  # Groq, OpenAI, Cerebras...: needs LLM_BASE_URL


class VectorIndexKind(StrEnum):
    FLAT = "flat"  # exact search; the right choice at a few thousand vectors
    HNSW = "hnsw"  # approximate graph index; the scale story


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    # --- LLM ---
    llm_mode: LLMMode = LLMMode.MOCK
    llm_provider: LLMProvider = LLMProvider.ANTHROPIC
    llm_model: str = "claude-opus-5-5"
    llm_base_url: str | None = None  # required for openai_compatible; unused for anthropic
    # openai_compatible only: "json_schema" (strict, the default) or "json_object" for hosts
    # that offer only plain JSON mode.
    llm_json_mode: Literal["json_schema", "json_object"] = "json_schema"
    # OpenRouter only: hosts allowed to serve the model, comma-separated (e.g. "Groq").
    llm_provider_order: str = ""
    llm_api_key: SecretStr | None = None
    llm_cache_dir: Path = Path(".cache/llm")  # recorded responses: the cache, and replay mode
    # Live mode: answer a repeated request from its recording. Off for measurements, so every
    # run pays and waits for real calls (replies are still recorded, for replay mode).
    llm_reuse_recordings: bool = True
    llm_timeout_seconds: PositiveFloat = 90.0
    llm_network_retries: int = Field(default=3, ge=0, le=10)  # timeouts, 429s, 5xx
    llm_effort: str | None = "low"  # Anthropic only: how much the model thinks before answering

    # --- Per-run budget ---
    max_steps: PositiveInt = 150  # every trace step (each profile read is one): a runaway guard
    max_rounds: PositiveInt = 6  # search rounds; the agent's main loop limit
    max_second_opinions: int = Field(default=10, ge=0)  # LLM checks of "not found" per run
    parallel_llm_calls: int = Field(default=5, ge=1, le=20)  # second opinions at once
    max_tokens_per_run: PositiveInt = 400_000
    max_cost_usd_per_run: PositiveFloat = 0.50

    # --- Recency reference date ---
    # NoDecode: pass the raw "YYYY-MM" string to YearMonth's own parser instead of
    # letting pydantic-settings try to JSON-decode it as a complex type.
    as_of_date: Annotated[YearMonth, NoDecode] = Field(default_factory=lambda: YearMonth(2026, 12))

    # --- Retrieval and ranking (local models, downloaded once, no API key) ---
    vector_index: VectorIndexKind = VectorIndexKind.FLAT
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"  # ~90 MB
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"  # cross-encoder, ~80 MB
    model_cache_dir: Path = Path(".cache/models")

    # --- Storage and files ---
    database_path: Path = Path(".data/hiresense.db")
    approval_token_hours: PositiveFloat = 24.0  # a recruiter's approval token expires after this

    # --- MCP tool calls (the agent's client) ---
    mcp_call_timeout_seconds: PositiveFloat = 30.0
    mcp_call_attempts: int = Field(default=3, ge=1, le=10)  # a failed call is tried again
    data_dir: Path = Path("data")
    config_dir: Path = Path("config")

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.llm_mode is LLMMode.LIVE and not _has_value(self.llm_api_key):
            raise ValueError("LLM_MODE=live requires LLM_API_KEY")
        if (
            self.llm_mode is LLMMode.LIVE
            and self.llm_provider is LLMProvider.OPENAI_COMPATIBLE
            and not (self.llm_base_url or "").strip()
        ):
            raise ValueError("LLM_PROVIDER=openai_compatible requires LLM_BASE_URL")
        return self


def _has_value(secret: SecretStr | None) -> bool:
    # An empty line like "LLM_API_KEY=" in .env counts as unset.
    return secret is not None and secret.get_secret_value().strip() != ""
