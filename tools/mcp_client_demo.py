"""An independent MCP client for the profile server: ``uv run python -m tools.mcp_client_demo``.

It starts the server as a separate process and talks to it only through the official MCP
SDK, with plain dictionaries: none of HireSense's client code. It lists the tools, searches,
reads a profile, then shows the approval gate: a save without a token, a save of a changed
shortlist, a valid save, and a second use of the same token.

The recruiter's side (creating a run, approving a shortlist) uses HireSense's storage
directly, standing in for the HTTP API that comes later. Everything is written to a
throwaway database. Pass ``--hashing`` to skip the embedding model (no download).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from datetime import timedelta
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters
from mcp_types import CallToolResult, TextContent

from hiresense.clock import SystemClock
from hiresense.models import RunLimits, ShortlistSubmission
from hiresense.storage import ApprovalRepository, Database, RunRepository

ROOT = Path(__file__).resolve().parents[1]


def _text(result: CallToolResult) -> str:
    return " ".join(b.text for b in result.content if isinstance(b, TextContent))


def _show(label: str, result: CallToolResult) -> None:
    outcome = "REFUSED" if result.is_error else "ok"
    detail = _text(result) if result.is_error else json.dumps(result.structured_content)[:160]
    print(f"  {label:<38} {outcome:<8} {detail}")


class Recruiter:
    """Stands in for the recruiter and the HTTP API: creates the run, approves a shortlist."""

    def __init__(self, database_path: Path) -> None:
        database = Database.open(database_path)
        clock = SystemClock()
        self._runs = RunRepository(database, clock)
        self._approvals = ApprovalRepository(database, clock, timedelta(hours=24))

    def start_run(self) -> str:
        limits = RunLimits(max_steps=12, max_tokens=40_000, max_cost_usd=0.5)
        return self._runs.create("Senior backend engineer, Java and Kafka", limits).run_id

    def approve(self, run_id: str, shortlist: dict[str, Any]) -> str:
        submission = ShortlistSubmission.model_validate(shortlist)
        return self._approvals.approve_shortlist(run_id, submission).token


async def demo(database_path: Path, embedding_model: str | None) -> None:
    environment = {"LLM_MODE": "mock", "DATABASE_PATH": str(database_path)}
    if embedding_model:
        environment["EMBEDDING_MODEL"] = embedding_model
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "hiresense.mcp_server"],
        cwd=str(ROOT),
        env=environment,
    )
    recruiter = Recruiter(database_path)
    run_id = recruiter.start_run()

    async with Client(server) as client:
        tools = await client.list_tools()
        print("Tools:", ", ".join(tool.name for tool in tools.tools))

        found = await client.call_tool(
            "search_profiles",
            {"query": "Java Kafka backend", "top_k": 5, "filters": {"cities": ["Bengaluru"]}},
        )
        hits = (found.structured_content or {}).get("hits", [])
        print("\nsearch_profiles('Java Kafka backend', Bengaluru):")
        for hit in hits:
            print(f"  {hit['id']}  {hit['title'] or '-':<32} {hit['snippet'] or ''}"[:110])

        profile = await client.call_tool("read_profile", {"profile_id": hits[0]["id"]})
        document = profile.structured_content or {}
        print(
            f"\nread_profile({hits[0]['id']}): {len(document['profile'].get('jobs', []))} jobs, "
            f"{len(document['flagged_lines'])} flagged line(s)"
        )

        shortlist = {
            "members": [{"profile_id": hit["id"], "rationale": "demo"} for hit in hits[:3]],
            "provisional": [],
        }
        print("\nsave_shortlist (the approval gate is inside the server):")
        _show(
            "no token",
            await client.call_tool(
                "save_shortlist", {"run_id": run_id, "approval_token": "", "shortlist": shortlist}
            ),
        )
        token = recruiter.approve(run_id, shortlist)
        changed = {**shortlist, "members": shortlist["members"][:2]}
        _show(
            "valid token, shortlist changed",
            await client.call_tool(
                "save_shortlist", {"run_id": run_id, "approval_token": token, "shortlist": changed}
            ),
        )
        _show(
            "valid token, approved shortlist",
            await client.call_tool(
                "save_shortlist",
                {"run_id": run_id, "approval_token": token, "shortlist": shortlist},
            ),
        )
        _show(
            "same token again",
            await client.call_tool(
                "save_shortlist",
                {"run_id": run_id, "approval_token": token, "shortlist": shortlist},
            ),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hashing", action="store_true", help="skip the embedding model")
    arguments = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        asyncio.run(demo(Path(folder) / "demo.db", "hashing" if arguments.hashing else None))


if __name__ == "__main__":
    main()
