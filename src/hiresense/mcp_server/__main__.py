"""Run the profile server over stdio: ``python -m hiresense.mcp_server``.

stdout carries the MCP protocol, so every log line goes to stderr.
"""

from __future__ import annotations

import logging
import sys

from hiresense.container import Container
from hiresense.mcp_server.profile_server import build_profile_server
from hiresense.settings import Settings


def main() -> None:
    logging.basicConfig(
        stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(name)s %(message)s"
    )
    container = Container(Settings())
    tools = container.profile_tools  # load and index the profiles before serving
    build_profile_server(tools).run("stdio")


if __name__ == "__main__":
    main()
