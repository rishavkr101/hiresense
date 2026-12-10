"""The agent's way to the profile tools: over MCP, with timeouts, retries and a trace step.

Each call is recorded as one trace step, however many attempts it took. A failure that may
pass (a timeout, a crash in the server, a dropped connection) is tried again with growing
waits; a deliberate refusal (``[refused]``, ``[not_found]``, ``[invalid_input]``) is not,
because asking again gets the same answer. When every attempt fails the call raises
``ToolCallFailedError``, the step is in the trace with the error, and the agent decides how
to carry on: no tool failure ends a run by itself.
"""

from __future__ import annotations

import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping
from contextlib import asynccontextmanager
from typing import Any

import anyio
from mcp import Client, StdioServerParameters
from mcp.server.mcpserver import MCPServer
from mcp_types import CallToolResult, TextContent
from pydantic import BaseModel, ValidationError

from hiresense.models import ShortlistSubmission, StepAction
from hiresense.profile_tools import (
    ProfileDocument,
    SaveReceipt,
    SearchFilters,
    SearchResult,
    ToolErrorKind,
)
from hiresense.retrieval import SearchMode
from hiresense.tracing import StepOutcome, TraceRecorder

logger = logging.getLogger(__name__)

_ERROR_TAG = re.compile(r"\[(" + "|".join(kind.value for kind in ToolErrorKind) + r")\]")

type Sleep = Callable[[float], Awaitable[None]]


class ToolCallRejectedError(Exception):
    """The server turned the call down on purpose; trying again would not help."""

    def __init__(self, tool: str, kind: ToolErrorKind, message: str) -> None:
        super().__init__(f"{tool}: {message}")
        self.tool = tool
        self.kind = kind


class ToolCallFailedError(Exception):
    """Every attempt failed; the reasons are in ``errors`` and in the trace."""

    def __init__(self, tool: str, errors: list[str]) -> None:
        super().__init__(f"{tool} failed after {len(errors)} attempts: {errors[-1]}")
        self.tool = tool
        self.errors = errors


class ProfileToolsClient:
    def __init__(
        self,
        session: Client,
        recorder: TraceRecorder,
        *,
        timeout_seconds: float = 30.0,
        attempts: int = 3,
        first_wait_seconds: float = 0.5,
        sleep: Sleep = anyio.sleep,
    ) -> None:
        if attempts < 1:
            raise ValueError("attempts must be at least 1")
        self._session = session
        self._recorder = recorder
        self._timeout_seconds = timeout_seconds
        self._attempts = attempts
        self._first_wait_seconds = first_wait_seconds
        self._sleep = sleep

    @classmethod
    @asynccontextmanager
    async def connect(
        cls,
        server: StdioServerParameters | MCPServer,
        recorder: TraceRecorder,
        **options: Any,
    ) -> AsyncIterator[ProfileToolsClient]:
        """Start (stdio) or attach to (in-process, for tests) the server, and connect."""
        async with Client(server) as session:
            yield cls(session, recorder, **options)

    async def search_profiles(
        self,
        run_id: str,
        query: str,
        *,
        mode: SearchMode = SearchMode.HYBRID,
        top_k: int = 20,
        exclude_ids: Iterable[str] = (),
        filters: SearchFilters | None = None,
        expand_terms: bool = False,
        strategy: str | None = None,
    ) -> SearchResult:
        arguments: dict[str, Any] = {
            "query": query,
            "mode": mode.value,
            "top_k": top_k,
            "exclude_ids": list(exclude_ids),
            "expand_terms": expand_terms,
        }
        if filters is not None:
            arguments["filters"] = filters.model_dump(mode="json")

        def describe(result: SearchResult) -> tuple[object, str]:
            ids = [hit.id for hit in result.hits]
            return (
                {
                    "hit_ids": ids,
                    "screened_out": result.screened_out,
                    "thin_profile_ids": list(result.thin_profile_ids),
                },
                f"{len(ids)} candidates found for {query!r}",
            )

        return await self._call(
            run_id,
            StepAction.SEARCH_PROFILES,
            "search_profiles",
            arguments,
            SearchResult,
            describe,
            strategy,
        )

    async def read_profile(self, run_id: str, profile_id: str) -> ProfileDocument:
        def describe(document: ProfileDocument) -> tuple[object, str]:
            # Never the profile itself in the trace: only what was noticed about it.
            return (
                {
                    "profile_id": profile_id,
                    "flagged_lines": [line.source_field for line in document.flagged_lines],
                    "quality_notes": [note.issue for note in document.quality_notes],
                },
                f"read {profile_id}"
                + (
                    f"; {len(document.flagged_lines)} instruction-like line(s) flagged"
                    if document.flagged_lines
                    else ""
                ),
            )

        return await self._call(
            run_id,
            StepAction.READ_PROFILE,
            "read_profile",
            {"profile_id": profile_id},
            ProfileDocument,
            describe,
        )

    async def save_shortlist(
        self, run_id: str, approval_token: str, shortlist: ShortlistSubmission
    ) -> SaveReceipt:
        arguments = {
            "run_id": run_id,
            "approval_token": approval_token,  # the trace cleaner redacts *_token values
            "shortlist": shortlist.model_dump(mode="json"),
        }

        def describe(receipt: SaveReceipt) -> tuple[object, str]:
            return (
                receipt.model_dump(mode="json"),
                f"saved shortlist {receipt.shortlist_id} "
                f"({len(receipt.member_ids)} members, {len(receipt.provisional_ids)} provisional)",
            )

        return await self._call(
            run_id,
            StepAction.SAVE_SHORTLIST,
            "save_shortlist",
            arguments,
            SaveReceipt,
            describe,
        )

    async def _call[Result: BaseModel](
        self,
        run_id: str,
        action: StepAction,
        tool: str,
        arguments: Mapping[str, Any],
        result_model: type[Result],
        describe: Callable[[Result], tuple[object, str]],
        strategy: str | None = None,
    ) -> Result:
        with self._recorder.step(run_id, action, input=dict(arguments), strategy=strategy) as step:
            errors: list[str] = []
            for attempt in range(1, self._attempts + 1):
                try:
                    reply = await self._session.call_tool(
                        tool, dict(arguments), read_timeout_seconds=self._timeout_seconds
                    )
                    return self._accept(reply, tool, result_model, describe, step, attempt)
                except ToolCallRejectedError as rejected:
                    step.output = {"attempts": attempt, "rejected": rejected.kind.value}
                    step.decision = f"{tool} refused: {rejected}"
                    raise
                except Exception as error:  # timeouts, server crashes, lost connections
                    errors.append(f"{type(error).__name__}: {error}")
                    logger.warning(
                        "%s attempt %d/%d failed: %s", tool, attempt, self._attempts, errors[-1]
                    )
                if attempt < self._attempts:
                    await self._sleep(self._first_wait_seconds * 2 ** (attempt - 1))
            step.output = {"attempts": self._attempts, "errors": errors}
            step.decision = f"{tool} failed after {self._attempts} attempts; run continues"
            raise ToolCallFailedError(tool, errors)

    def _accept[Result: BaseModel](
        self,
        reply: CallToolResult,
        tool: str,
        result_model: type[Result],
        describe: Callable[[Result], tuple[object, str]],
        step: StepOutcome,
        attempt: int,
    ) -> Result:
        if reply.is_error:
            text = _reply_text(reply)
            tag = _ERROR_TAG.search(text)
            if tag:
                raise ToolCallRejectedError(tool, ToolErrorKind(tag.group(1)), text)
            raise RuntimeError(text)  # untagged: an unexpected failure, worth retrying
        try:
            value = result_model.model_validate(reply.structured_content)
        except ValidationError as error:
            raise RuntimeError(f"unexpected reply shape: {error}") from error
        output, decision = describe(value)
        step.output = {"attempts": attempt, "result": output}
        step.decision = decision + (f" (after {attempt} attempts)" if attempt > 1 else "")
        return value


def _reply_text(reply: CallToolResult) -> str:
    return " ".join(block.text for block in reply.content if isinstance(block, TextContent))
