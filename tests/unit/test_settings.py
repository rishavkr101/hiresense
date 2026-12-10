from __future__ import annotations

import pytest
from pydantic import ValidationError

from hiresense.models.year_month import YearMonth
from hiresense.settings import LLMMode, Settings, VectorIndexKind


def test_defaults_need_no_credentials(clean_env: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None)

    assert settings.llm_mode is LLMMode.MOCK
    assert settings.llm_api_key is None
    assert settings.vector_index is VectorIndexKind.FLAT
    assert settings.as_of_date == YearMonth(2026, 12)


def test_environment_overrides_defaults(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("MAX_STEPS", "5")
    clean_env.setenv("AS_OF_DATE", "2025-06")
    clean_env.setenv("VECTOR_INDEX", "hnsw")

    settings = Settings(_env_file=None)

    assert settings.max_steps == 5
    assert settings.as_of_date == YearMonth(2025, 6)
    assert settings.vector_index is VectorIndexKind.HNSW


def test_live_mode_without_key_is_rejected(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("LLM_MODE", "live")
    clean_env.setenv("LLM_API_KEY", "")

    with pytest.raises(ValidationError, match="requires LLM_API_KEY"):
        Settings(_env_file=None)


def test_live_mode_with_key_is_accepted(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("LLM_MODE", "live")
    clean_env.setenv("LLM_API_KEY", "test-key")

    settings = Settings(_env_file=None)

    assert settings.llm_mode is LLMMode.LIVE
    assert "test-key" not in repr(settings)  # secrets never leak into logs


@pytest.mark.parametrize(("name", "value"), [("MAX_STEPS", "0"), ("AS_OF_DATE", "2026-13")])
def test_invalid_values_fail_at_startup(
    clean_env: pytest.MonkeyPatch, name: str, value: str
) -> None:
    clean_env.setenv(name, value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_an_openai_compatible_provider_needs_a_base_url(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("LLM_MODE", "live")
    clean_env.setenv("LLM_API_KEY", "test-key")
    clean_env.setenv("LLM_PROVIDER", "openai_compatible")

    with pytest.raises(ValidationError, match="LLM_BASE_URL"):
        Settings(_env_file=None)
