"""Serve the HTTP API: ``uv run python -m hiresense.api [--host HOST] [--port PORT]``.

Settings come from the environment and .env, as everywhere else. The database must be a
file: the profile server runs as a separate process and reads the same one.
"""

from __future__ import annotations

import argparse
import logging

import uvicorn

from hiresense.api.app import create_app
from hiresense.container import Container
from hiresense.settings import Settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the HireSense HTTP API.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    arguments = parser.parse_args()
    settings = Settings()
    if str(settings.database_path) == ":memory:":
        parser.error("DATABASE_PATH must be a file: the profile server process shares it")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    uvicorn.run(create_app(Container(settings)), host=arguments.host, port=arguments.port)


if __name__ == "__main__":
    main()
