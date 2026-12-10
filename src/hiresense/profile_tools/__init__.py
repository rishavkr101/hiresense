"""Search, read and save: the only operations on candidate data (served over MCP)."""

from hiresense.profile_tools.profile_catalog import ProfileCatalog
from hiresense.profile_tools.profile_tools import ProfileToolError, ProfileTools, ToolErrorKind
from hiresense.profile_tools.tool_results import (
    MAX_TOP_K,
    UNTRUSTED_NOTICE,
    FlaggedLine,
    ProfileDocument,
    ProfileSummary,
    QualityNote,
    SaveReceipt,
    SearchFilters,
    SearchResult,
)

__all__ = [
    "MAX_TOP_K",
    "UNTRUSTED_NOTICE",
    "FlaggedLine",
    "ProfileCatalog",
    "ProfileDocument",
    "ProfileSummary",
    "ProfileToolError",
    "ProfileTools",
    "QualityNote",
    "SaveReceipt",
    "SearchFilters",
    "SearchResult",
    "ToolErrorKind",
]
