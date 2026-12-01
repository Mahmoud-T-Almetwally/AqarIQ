"""report_gen — the market report tool (§4 Layer 2, deep synthesis).

The expensive tool: long-form analysis on the ``deep_synthesis`` chain
(the 20-RPD-per-key flagship budgets exist exactly for this job,
Agent-LLM.md §4), which is why report *generation* carries the tightest
per-user daily cap (``rate_limit_reports_per_day``).

Pipeline per request:

1. Gather the data context — stats slice (stats_search) + price stats
   over the current filters (db_search's filter set) — all precomputed,
   Redis-cached reads (§4: stats-first, never ad-hoc GROUP BY).
2. One ``deep_synthesis`` call writes the Markdown report.
3. Persist to ``chat_reports`` (migration 0006) so the download is
   quota-checked, repeatable and survives restarts — a report is
   referenced by id, not regenerated per click.

The tool returns the report block payload (markdown + report id); the
API layer mints the download link after checking the download quota.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any
from collections.abc import Mapping

from src.agent.prompts import build_report_messages
from src.agent.state import AgentState
from src.agent.tools.base import ToolContext, register_tool
from src.core.exceptions import LLMError
from src.core.logging import get_logger

logger = get_logger(__name__)

TOOL_NAME = "report_gen"

# Report markdown bounds (chat_reports.content is Text; these keep one
# report inside the deep-synthesis output cap and the envelope bound).
MAX_REPORT_CHARS = 60_000
MIN_REPORT_CHARS = 200


def build_data_context(
    stats_result: Mapping[str, Any] | None,
    price_stats: Mapping[str, Any] | None,
    total_matches: int | None,
) -> str:
    """Compact JSON data context for the report prompt (bounded)."""
    context: dict[str, Any] = {}
    if stats_result:
        context["market_stats"] = {
            "title": stats_result.get("title"),
            "series": stats_result.get("summary") or [],
            "latest_snapshot": stats_result.get("summary_rows") or [],
        }
    if price_stats:
        context["price_statistics"] = {
            k: v for k, v in price_stats.items() if v is not None
        }
    if total_matches is not None:
        context["matching_properties"] = total_matches
    return json.dumps(context, ensure_ascii=False, default=str)[:8000]


async def gather_report_data(
    context: ToolContext, state: AgentState
) -> tuple[Mapping[str, Any] | None, Mapping[str, Any] | None, int | None]:
    """Stats-first data gathering for the report (no ad-hoc SQL)."""
    from src.agent.tools.db_search import build_filters
    from src.agent.tools.stats_search import stats_search
    from src.db.repositories.properties import PropertiesRepository

    stats_result: Mapping[str, Any] | None = context.shared.get("last_stats")
    if stats_result is None and context.session_factory is not None:
        stats_result = await stats_search(context, state, {})

    price_stats: Mapping[str, Any] | None = None
    total: int | None = context.shared.get("last_total")
    if context.session_factory is not None:
        filters = build_filters(state.criteria.model_dump())
        async with context.session_factory() as session:
            repo = PropertiesRepository(
                session,
                redis=context.redis,
                cache_version=context.cache_version,
            )
            price_stats = await repo.price_stats(filters)
            if total is None:
                total = await repo.count(filters)
    return stats_result, price_stats, total


async def generate_report_markdown(
    context: ToolContext, user_message: str, data_context: str
) -> tuple[str, str | None, str | None]:
    """One deep_synthesis call → (Markdown, model, provider) — the rare
    flagship spend; the model/provider ride along for usage attribution."""
    pool = context.pool
    if pool is None:
        raise LLMError(
            "Report generation requires an LLM (none configured).",
            details={"tool": TOOL_NAME},
        )
    response = await pool.chat(
        build_report_messages(user_message, data_context),
        task="deep_synthesis",
        temperature=0.3,
        max_tokens=3000,
        session_id=context.session_id,
        user_id=context.user_id,
        device_id=context.device_id,
    )
    markdown = (response.content or "").strip()
    if len(markdown) < MIN_REPORT_CHARS:
        raise _report_too_short_error(markdown)
    return markdown[:MAX_REPORT_CHARS], response.model, response.provider


def _report_too_short_error(markdown: str) -> Exception:
    """Build the too-short-report error (named for what it is)."""
    from src.core.exceptions import LLMResponseFormatError

    return LLMResponseFormatError(
        "Report generation returned suspiciously little content",
        details={"length": len(markdown)},
    )


def _report_title(markdown: str, fallback: str) -> str:
    """First H1, else the fallback."""
    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()[:120]
    return fallback


async def persist_report(
    context: ToolContext,
    *,
    session_id: str,
    user_key: str,
    title: str,
    markdown: str,
) -> int | None:
    """Insert into chat_reports; returns the report id (or None when
    the DB is unconfigured — the block still renders inline)."""
    from src.db.repositories.chat import ChatRepository

    if context.session_factory is None:
        return None
    async with context.session_factory() as session:
        repo = ChatRepository(session)
        return await repo.create_report(
            session_id=session_id,
            user_key=user_key,
            title=title,
            markdown=markdown,
        )


@register_tool(TOOL_NAME)
async def report_gen(
    context: ToolContext, state: AgentState, arguments: Mapping[str, Any]
) -> dict[str, Any]:
    """Generate + persist the market report for the session's criteria."""
    user_message = str(arguments.get("message", ""))
    stats_result, price_stats, total = await gather_report_data(
        context, state
    )
    data_context = build_data_context(stats_result, price_stats, total)
    markdown, model, provider = await generate_report_markdown(
        context, user_message, data_context
    )
    title = _report_title(
        markdown, f"Market report — {datetime.now(timezone.utc):%b %Y}"
    )

    user_key = context.user_id or "anonymous"
    report_id = await persist_report(
        context,
        session_id=state.session_id,
        user_key=user_key,
        title=title,
        markdown=markdown,
    )
    result = {
        "tool": TOOL_NAME,
        "report_id": report_id,
        "title": title,
        "md": markdown,
        "model": model,
        "provider": provider,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    context.shared["last_report"] = result
    return result


__all__ = [
    "TOOL_NAME",
    "build_data_context",
    "generate_report_markdown",
    "persist_report",
    "report_gen",
]
