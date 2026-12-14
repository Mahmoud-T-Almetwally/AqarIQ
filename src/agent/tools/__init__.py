"""Agent tools (§4 Layer 2) — import = registration.

Each tool module registers itself in :data:`~src.agent.tools.base.TOOL_REGISTRY`
at import; importing this package wires the full tool set. The graph
never imports tool modules directly — it resolves names through the
registry, so the import lives here, once.
"""

from __future__ import annotations

from src.agent.tools import chart_gen, data_query, db_search, report_gen
from src.agent.tools import semantic_search, stats_search, survey_gen
from src.agent.tools.base import (
    TOOL_REGISTRY,
    ToolContext,
    ToolError,
    register_tool,
    run_tool,
)

__all__ = [
    "TOOL_REGISTRY",
    "ToolContext",
    "ToolError",
    "chart_gen",
    "data_query",
    "db_search",
    "register_tool",
    "report_gen",
    "run_tool",
    "semantic_search",
    "stats_search",
    "survey_gen",
]
