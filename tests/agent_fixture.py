"""The whole system on the real dataset, for agent tests: in-memory database, mock LLM,
hashing embedder, no cross-encoder. Nothing is downloaded and nothing leaves the machine.
The agent reaches the profiles through the real MCP server, connected in-process."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from hiresense.container import Container
from hiresense.mcp_client import ProfileToolsClient
from hiresense.mcp_server import build_profile_server
from hiresense.settings import Settings

ROOT = Path(__file__).resolve().parents[1]


def build_container(**overrides: Any) -> Container:
    values: dict[str, Any] = {
        "llm_mode": "mock",
        "embedding_model": "hashing",
        "reranker_model": "none",
        "database_path": Path(":memory:"),
        "data_dir": ROOT / "data",
        "config_dir": ROOT / "config",
        "llm_cache_dir": ROOT / ".cache" / "test-llm-unused",
    }
    values.update(overrides)
    return Container(Settings(_env_file=None, **values))


@asynccontextmanager
async def connected_tools(container: Container) -> AsyncIterator[ProfileToolsClient]:
    server = build_profile_server(container.profile_tools)
    async with ProfileToolsClient.connect(server, container.trace_recorder) as tools:
        yield tools
