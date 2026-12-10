"""Design test 28 for real: the server as its own process, reached over stdio by a plain
MCP SDK client that knows nothing of HireSense's client code."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters

from hiresense.mcp_server import TOOL_NAMES

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def test_a_separate_process_serves_the_tools_over_stdio(tmp_path: Path) -> None:
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "hiresense.mcp_server"],
        cwd=str(ROOT),
        env={
            "LLM_MODE": "mock",
            "EMBEDDING_MODEL": "hashing",  # no model download
            "DATABASE_PATH": str(tmp_path / "mcp.db"),
        },
    )
    async with Client(server) as client:
        listed = await client.list_tools()
        found = await client.call_tool("search_profiles", {"query": "Kafka", "top_k": 3})
        refused = await client.call_tool(
            "save_shortlist",
            {"run_id": "run_x", "approval_token": "", "shortlist": {"members": []}},
        )

    assert sorted(tool.name for tool in listed.tools) == sorted(TOOL_NAMES)
    assert len(found.structured_content["hits"]) == 3
    assert refused.is_error
