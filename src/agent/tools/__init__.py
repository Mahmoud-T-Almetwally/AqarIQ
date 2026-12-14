"""Agent tools (§4 Layer 2) — import = registration.

Each tool module registers itself in :data:`~src.agent.tools.base.TOOL_REGISTRY`
at import; importing this package wires the full tool set. The graph
never imports tool modules directly — it resolves names through the
registry, so the import lives here, once.

There is deliberately **no data-query tool** (the rewrite's tool-call
contract): the chart, report and survey tools perform their queries
intrinsically through :mod:`src.agent.tools.queries`, with filters
parsed and corrected by :mod:`src.agent.tools.filters`.
"""

from __future__ import annotations

from src.agent.tools import chart_gen, db_search, report_gen, stats_search
from src.agent.tools import survey_gen, semantic_search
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
    "db_search",
    "register_tool",
    "report_gen",
    "run_tool",
    "semantic_search",
    "stats_search",
    "survey_gen",
]
