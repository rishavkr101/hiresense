"""The MCP server: the only door to candidate data."""

from hiresense.mcp_server.profile_server import (
    SERVER_NAME,
    TOOL_NAMES,
    build_profile_server,
    tool_error_message,
)

__all__ = ["SERVER_NAME", "TOOL_NAMES", "build_profile_server", "tool_error_message"]
