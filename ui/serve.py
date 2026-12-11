"""Run HireSense locally with the recruiter console: ``uv run python ui/serve.py``.

Starts the real HTTP API (the agent, with the MCP profile server as its own process) and
serves the console from ``ui/static`` on the same address, so the browser talks to the API
directly. Open http://127.0.0.1:8000 and act as the recruiter.

Two read-only helpers are added for the console only: the sample briefs, and which LLM
settings are active. The API itself is unchanged.
"""

from __future__ import annotations

import argparse
import json
import logging
import webbrowser
from pathlib import Path
from typing import Any

import uvicorn
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from hiresense.api.app import create_app
from hiresense.container import Container
from hiresense.settings import Settings

UI_DIR = Path(__file__).resolve().parent
REPO_ROOT = UI_DIR.parent
BRIEFS_FILE = REPO_ROOT / "data" / "briefs.json"


def build_app(settings: Settings) -> Any:
    app = create_app(Container(settings))

    @app.get("/console/config", include_in_schema=False)
    async def console_config() -> dict[str, object]:
        return {
            "mode": settings.llm_mode,
            "provider": settings.llm_provider,
            "model": settings.llm_model,
            "hosts": settings.llm_provider_order or None,
        }

    @app.get("/console/sample-briefs", include_in_schema=False)
    async def sample_briefs() -> list[dict[str, str]]:
        briefs: list[dict[str, str]] = json.loads(BRIEFS_FILE.read_text(encoding="utf-8"))
        return [{"id": b["id"], "type": b.get("type", ""), "text": b["text"]} for b in briefs]

    @app.get("/", include_in_schema=False)
    async def home() -> RedirectResponse:
        return RedirectResponse("/console/")

    app.mount("/console", StaticFiles(directory=UI_DIR / "static", html=True), name="console")
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="HireSense API + recruiter console.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--open", action="store_true", help="open the console in a browser")
    arguments = parser.parse_args()
    settings = Settings()
    if str(settings.database_path) == ":memory:":
        parser.error("DATABASE_PATH must be a file: the profile server process shares it")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    url = f"http://{arguments.host}:{arguments.port}/console/"
    print(
        f"\n  HireSense console: {url}\n  API docs:          http://{arguments.host}:{arguments.port}/docs\n"
    )
    if arguments.open:
        webbrowser.open(url)
    uvicorn.run(build_app(settings), host=arguments.host, port=arguments.port)


if __name__ == "__main__":
    main()
