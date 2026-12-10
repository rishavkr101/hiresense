"""The HTTP API: start a run, answer it when it pauses, read its results and trace.

Each write request runs the agent until the run pauses for the recruiter again (questions,
a proposed must-have change, a draft to approve) or finishes, then returns where the run
stands. Every write accepts an ``Idempotency-Key`` header: a repeated request returns the
first response instead of running again (see storage/idempotency_repository.py).

The agent reaches candidate data only through the MCP profile server. The app opens one
connection at startup (a separate process over stdio) and keeps it for its lifetime;
tests pass an in-process connection instead.

Errors: 404 unknown run; 409 the run isn't waiting for that action, or the same key is
still running; 422 invalid input, or a key reused for a different request; 502 the profile
server failed to save.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Annotated, Any, Literal

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response

from hiresense.api.api_models import (
    ClarifyRequest,
    ErrorView,
    RefineRequest,
    RejectRequest,
    RequirementDecisionRequest,
    ResultsView,
    RunView,
    StartRunRequest,
)
from hiresense.api.run_service import RunService
from hiresense.container import Container
from hiresense.mcp_client import ProfileToolsClient, ToolCallFailedError, ToolCallRejectedError
from hiresense.models import TraceStep
from hiresense.shortlist_agent import RunStateError
from hiresense.storage import (
    ApprovalRefusedError,
    IdempotencyRepository,
    InProgress,
    KeyReusedError,
    Replay,
    RequirementChangeError,
    RunNotFoundError,
    request_fingerprint,
)
from hiresense.tracing import step_to_json_line

type ToolsConnector = Callable[[], AbstractAsyncContextManager[ProfileToolsClient]]
type IdempotencyKey = Annotated[str | None, Header(alias="Idempotency-Key", max_length=200)]

_ERRORS: dict[int | str, dict[str, Any]] = {
    status: {"model": ErrorView} for status in (404, 409, 422)
}


def create_app(container: Container, connect_tools: ToolsConnector | None = None) -> FastAPI:
    def stdio_connection() -> AbstractAsyncContextManager[ProfileToolsClient]:
        settings = container.settings
        return ProfileToolsClient.connect(
            container.mcp_server_parameters,
            container.trace_recorder,
            timeout_seconds=settings.mcp_call_timeout_seconds,
            attempts=settings.mcp_call_attempts,
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with (connect_tools or stdio_connection)() as tools:
            app.state.service = RunService(
                container.shortlist_agent,
                tools,
                runs=container.run_repository,
                requirements=container.requirement_repository,
                approvals=container.approval_repository,
                shortlists=container.shortlist_repository,
                trace=container.trace_step_repository,
            )
            yield

    app = FastAPI(
        title="HireSense",
        summary="An agentic shortlist service: briefs in, evidence-backed shortlists out, "
        "a recruiter approving every decision that matters.",
        version="0.1.0",
        lifespan=lifespan,
    )
    _add_error_handlers(app)
    idempotency = container.idempotency_repository

    def service(request: Request) -> RunService:
        current: RunService = request.app.state.service
        return current

    @app.post("/runs", status_code=201, response_model=RunView, responses=_ERRORS)
    async def start_run(
        body: StartRunRequest, request: Request, idempotency_key: IdempotencyKey = None
    ) -> Response:
        """Start a run and work until it pauses for the recruiter."""
        return await _once(
            idempotency,
            request,
            idempotency_key,
            "start_run",
            201,
            lambda: service(request).start(body.brief_text, body.brief_id),
        )

    @app.get("/runs/{run_id}", response_model=RunView, responses=_ERRORS)
    async def get_run(run_id: str, request: Request) -> RunView:
        """Status, requirements, open questions or proposal, cost, and what can be done next."""
        return service(request).view(run_id)

    @app.post("/runs/{run_id}/clarify", response_model=RunView, responses=_ERRORS)
    async def clarify(
        run_id: str, body: ClarifyRequest, request: Request, idempotency_key: IdempotencyKey = None
    ) -> Response:
        """Answer the clarifying questions; the run continues from where it paused."""
        answers = [(a.question, a.answer) for a in body.answers]
        return await _once(
            idempotency,
            request,
            idempotency_key,
            "clarify",
            200,
            lambda: service(request).clarify(run_id, answers),
        )

    @app.post("/runs/{run_id}/requirements/approve", response_model=RunView, responses=_ERRORS)
    async def decide_requirement_change(
        run_id: str,
        body: RequirementDecisionRequest,
        request: Request,
        idempotency_key: IdempotencyKey = None,
    ) -> Response:
        """Approve or decline the proposed must-have change; the run continues either way."""
        return await _once(
            idempotency,
            request,
            idempotency_key,
            "decide_requirement_change",
            200,
            lambda: service(request).decide_requirement_change(run_id, approve=body.approve),
        )

    @app.post("/runs/{run_id}/refine", response_model=RunView, responses=_ERRORS)
    async def refine(
        run_id: str, body: RefineRequest, request: Request, idempotency_key: IdempotencyKey = None
    ) -> Response:
        """Feedback on the draft ("reject P0042, Kafka too shallow", "prefer fintech"): it
        changes this run only, and a must-have change it asks for still needs approval."""
        return await _once(
            idempotency,
            request,
            idempotency_key,
            "refine",
            200,
            lambda: service(request).refine(run_id, body.feedback),
        )

    @app.post("/runs/{run_id}/approve", response_model=RunView, responses=_ERRORS)
    async def approve(
        run_id: str, request: Request, idempotency_key: IdempotencyKey = None
    ) -> Response:
        """Approve the draft as it stands; it is saved through the profile server."""
        return await _once(
            idempotency,
            request,
            idempotency_key,
            "approve",
            200,
            lambda: service(request).approve(run_id),
        )

    @app.post("/runs/{run_id}/reject", response_model=RunView, responses=_ERRORS)
    async def reject(
        run_id: str, body: RejectRequest, request: Request, idempotency_key: IdempotencyKey = None
    ) -> Response:
        """Reject the draft, with a reason; the run ends."""
        return await _once(
            idempotency,
            request,
            idempotency_key,
            "reject",
            200,
            lambda: service(request).reject(run_id, body.reason),
        )

    @app.get("/runs/{run_id}/results", response_model=ResultsView, responses=_ERRORS)
    async def results(run_id: str, request: Request) -> ResultsView:
        """The shortlist and provisional list, with evidence and rationales."""
        return service(request).results(run_id)

    @app.get("/runs/{run_id}/trace", response_model=list[TraceStep], responses=_ERRORS)
    async def trace(
        run_id: str, request: Request, format: Literal["json", "jsonl"] = "json"
    ) -> Response:
        """Every step of the run: what was done, why, and what it cost."""
        steps = service(request).trace(run_id)
        if format == "jsonl":
            body = "".join(step_to_json_line(step) + "\n" for step in steps)
            return PlainTextResponse(body, media_type="application/x-ndjson")
        return JSONResponse([step.model_dump(mode="json") for step in steps])

    return app


async def _once(
    idempotency: IdempotencyRepository,
    request: Request,
    key: str | None,
    endpoint: str,
    status_code: int,
    action: Callable[[], Awaitable[RunView]],
) -> Response:
    """Run a write action, at most once per Idempotency-Key."""
    if key is None:
        view = await action()
        return JSONResponse(view.model_dump(mode="json"), status_code=status_code)
    fingerprint = request_fingerprint(request.method, request.url.path, await request.body())
    reservation = idempotency.reserve(key, endpoint, fingerprint)
    if isinstance(reservation, Replay):
        return JSONResponse(
            reservation.response,
            status_code=reservation.status_code,
            headers={"Idempotent-Replayed": "true"},
        )
    if isinstance(reservation, InProgress):
        return _error(409, "a request with this Idempotency-Key is still running")
    try:
        view = await action()
    except BaseException:
        idempotency.release(key)  # failed: a retry with the same key may run
        raise
    content = view.model_dump(mode="json")
    idempotency.complete(key, status_code, content, run_id=view.run_id)
    return JSONResponse(content, status_code=status_code)


def _add_error_handlers(app: FastAPI) -> None:
    statuses: dict[type[Exception], int] = {
        RunNotFoundError: 404,
        RunStateError: 409,
        RequirementChangeError: 409,
        ApprovalRefusedError: 409,
        KeyReusedError: 422,
        ToolCallFailedError: 502,
        ToolCallRejectedError: 502,
    }
    for error_type, status_code in statuses.items():

        async def handle(_: Request, error: Exception, status_code: int = status_code) -> Response:
            return _error(status_code, str(error))

        app.add_exception_handler(error_type, handle)


def _error(status_code: int, detail: str) -> JSONResponse:
    return JSONResponse(ErrorView(detail=detail).model_dump(), status_code=status_code)
