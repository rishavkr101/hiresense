"""Shared fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from hiresense.settings import Settings

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Remove every env var Settings reads, so tests don't depend on the developer's shell."""
    for field_name in Settings.model_fields:
        monkeypatch.delenv(field_name.upper(), raising=False)
    return monkeypatch


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT
