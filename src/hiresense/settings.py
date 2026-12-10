"""Typed application settings, read from environment variables and an optional ``.env``.

This is the only module that reads the environment. Everything else receives a
``Settings`` instance (or the specific values it needs) from the composition root, which
keeps components testable without patching globals.

Defaults are chosen so that the service runs with **no credentials**: ``LLM_MODE=mock``.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Annotated, Self

from pydantic import Field, PositiveFloat, PositiveInt, SecretStr, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from hiresense.models.year_month import YearMonth


class LLMMode(StrEnum):
    LIVE = "live"  # call the configured OpenAI-compatible endpoint
    MOCK = "mock"  # deterministic rule-based stand-ins, no network
    REPLAY = "replay"  # serve recorded responses from the cache, no network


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
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "openai/gpt-oss-120b"
    llm_api_key: SecretStr | None = None
    llm_cache_dir: Path = Path(".cache/llm")

    # --- Per-run budget ---
    max_steps: PositiveInt = 12
    max_tokens_per_run: PositiveInt = 40_000
    max_cost_usd_per_run: PositiveFloat = 0.05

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
    data_dir: Path = Path("data")
    config_dir: Path = Path("config")

    # --- Optional tracing backend ---
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.llm_mode is LLMMode.LIVE and not _has_value(self.llm_api_key):
            raise ValueError("LLM_MODE=live requires LLM_API_KEY")
        if _has_value(self.langfuse_public_key) != _has_value(self.langfuse_secret_key):
            raise ValueError("set both LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY, or neither")
        return self

    @property
    def langfuse_enabled(self) -> bool:
        return _has_value(self.langfuse_public_key) and _has_value(self.langfuse_secret_key)


def _has_value(secret: SecretStr | None) -> bool:
    # An empty line like "LLM_API_KEY=" in .env counts as unset.
    return secret is not None and secret.get_secret_value().strip() != ""
