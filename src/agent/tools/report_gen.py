"""report_gen — the market report tool (§4 Layer 2, deep synthesis).

The expensive tool: long-form analysis on the ``deep_synthesis`` chain
(the 20-RPD-per-key flagship budgets exist exactly for this job,
Agent-LLM.md §4), which is why report *generation* carries the tightest
per-user daily cap (``rate_limit_reports_per_day``).

The rewrite delivers the graph spec literally: the report is a
``.md`` **file** whose data queries and chart generation happen
*within the file*. Pipeline per request:

1. **Gather** — run the data queries for the session's criteria:
   the ``avg_price_per_m2`` market-stats series, price statistics over
   the filter set, the price distribution and the total match count
   (all precomputed, Redis-cached reads; stats-first, never ad-hoc
   ``GROUP BY``).
2. **Charts** — build the Chart.js configs from those datasets with the
   chart tool's registry (a trend line, a price-band bar; pure
   builders, no LLM).
3. **Write** — one ``deep_synthesis`` call writes the Markdown narrative
   with the real data as its only citable source. The prompt allows
   *markers* — ``{{chart:trend}}``, ``{{chart:bands}}``,
   ``{{table:price_stats}}``, ``{{table:summary}}`` — the writer places
   where a chart or table belongs.
4. **Assemble** — the tool replaces every marker with the real artifact:
   a fenced ```` ```chart ```` block carrying the Chart.js JSON (the
   file is self-contained: open it anywhere, the chart data rides
   inside), or a markdown table of the queried numbers. Markers the
   writer did not use land in a "Data appendix" section so the file
   always carries the full evidence.
5. **Persist** — store in ``chat_reports`` (migration 0006) so the
   download is quota-checked, repeatable and survives restarts; a
   report is referenced by id, not regenerated per click.

The tool returns the report block payload (markdown + report id) plus
the chart configs (``charts``) — the graph streams those as live chart
blocks ahead of the report block, so the browser renders interactive
charts while the downloaded ``.md`` keeps its embedded copies.
"""

from __future__ import annotations

import json
import re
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

# The marker vocabulary the writer may place (at most once each); the
# assembler replaces them with real artifacts.
CHART_MARKERS = ("trend", "bands")
TABLE_MARKERS = ("price_stats", "summary")
_ALL_MARKERS = tuple(
    f"{{{{{kind}}}}}" for kind in (*CHART_MARKERS, *TABLE_MARKERS)
)
_MARKER_RE = re.compile(r"\{\{\s*(chart|table):(\w+)\s*\}\}")


def build_data_context(
    stats_result: Mapping[str, Any] | None,
    price_stats: Mapping[str, Any] | None,
    total_matches: int | None,
    *,
    bands: Mapping[str, Any] | None = None,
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
    if bands:
        context["price_distribution"] = dict(bands)
    if total_matches is not None:
        context["matching_properties"] = total_matches
    return json.dumps(context, ensure_ascii=False, default=str)[:8000]


async def gather_report_data(
    context: ToolContext, state: AgentState
) -> dict[str, Any]:
    """Stats-first data gathering for the report (no ad-hoc SQL).

    Returns the pieces the report needs: the stats query result (title,
    series, summary), price statistics over the filter set, the price
    distribution and the total match count. Reuses a same-turn
    ``data_query``/``stats_search`` result when one exists.
    """
    from src.agent.tools.data_query import data_query
    from src.agent.tools.db_search import build_filters
    from src.db.repositories.properties import PropertiesRepository

    stats_result: Mapping[str, Any] | None = context.shared.get("last_stats")
    if stats_result is None:
        query = await data_query(context, state, {"query": {"metric": "avg_price_per_m2"}})
        stats_result = {
            "title": query.get("title"),
            "series": (
                [
                    {
                        "location": {"compound": s.get("label")},
                        "property_type": "all",
                        "points": [
                            {"stat_month": m, "avg_price_per_m2": v * 1000}
                            for m, v in zip(
                                query["dataset"].get("labels") or [],
                                (s.get("data") or []),
                            )
                        ],
                    }
                    for s in query["dataset"].get("series") or []
                ]
            ),
            "summary": query.get("summary"),
            "summary_rows": [],
        }
        if not stats_result.get("summary"):
            stats_result = None if not stats_result["series"] else stats_result

    price_stats: Mapping[str, Any] | None = None
    bands: Mapping[str, Any] | None = None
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
        bands_result = await data_query(
            context, state, {"query": {"metric": "price_bands"}}
        )
        bands = (bands_result.get("summary") or {}).get("bands")

    return {
        "stats": stats_result,
        "price_stats": price_stats,
        "bands": bands,
        "total": total,
    }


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


# ---------------------------------------------------------------------------
# Marker assembly: charts & tables within the .md file
# ---------------------------------------------------------------------------


def build_report_charts(
    data: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """The report's chart configs, keyed by marker name.

    Pure chart-tool builders over the gathered datasets: ``trend`` (the
    avg EGP/m² line) and ``bands`` (the price distribution bar). Charts
    the data cannot support are simply absent — the writer's marker then
    lands in the appendix only if the artifact exists.
    """
    from src.agent.tools.chart_gen import (
        line_chart_config,
    )

    charts: dict[str, dict[str, Any]] = {}
    stats_result = data.get("stats")
    if isinstance(stats_result, Mapping):
        series = stats_result.get("series") or []
        month_keys: list[str] = []
        for entry in series:
            for point in entry.get("points") or []:
                month = point.get("stat_month")
                if month and month not in month_keys:
                    month_keys.append(month)
        month_keys.sort()
        if month_keys:
            datasets: list[dict[str, Any]] = []
            for entry in series:
                location = entry.get("location") or {}
                name = (
                    location.get("compound")
                    or location.get("city")
                    or location.get("governorate")
                    or "Market"
                )
                ptype = entry.get("property_type")
                label = f"{name} · {ptype}" if ptype and ptype != "all" else name
                by_month = {
                    p.get("stat_month"): p.get("avg_price_per_m2")
                    for p in entry.get("points") or []
                }
                values: list[float | None] = []
                for month in month_keys:
                    raw = by_month.get(month)
                    try:
                        values.append(round(float(raw) / 1000, 2) if raw else None)
                    except (TypeError, ValueError):
                        values.append(None)
                datasets.append({"label": label, "data": values})
            title = str(stats_result.get("title") or "Avg EGP/m²")
            config = line_chart_config(title, month_keys, datasets)
            charts["trend"] = {"title": title, "config": config}

    bands = data.get("bands")
    if isinstance(bands, Mapping) and bands:
        from src.agent.tools.chart_gen import bar_chart_config

        labels = [str(k) for k in bands]
        band_values: list[float] = [
            float(v)
            for v in bands.values()
            if isinstance(v, (int, float))
        ]
        total = data.get("total")
        title = (
            f"Price distribution — {total} matching properties"
            if total is not None
            else "Price distribution"
        )
        config = bar_chart_config(title, labels, band_values)
        charts["bands"] = {"title": title, "config": config}
    return charts


def _md_table(rows: list[list[Any]], headers: list[str]) -> str:
    """A markdown table from rows (``|``-delimited, header + rule)."""
    def cell(value: Any) -> str:
        return str(value if value is not None else "—")

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(cell(v) for v in row) + " |")
    return "\n".join(lines)


def build_report_tables(
    data: Mapping[str, Any]
) -> dict[str, str]:
    """The report's data tables, keyed by marker name."""
    tables: dict[str, str] = {}
    price_stats = data.get("price_stats")
    if isinstance(price_stats, Mapping) and price_stats:
        rows = [
            [key, value]
            for key, value in price_stats.items()
            if value is not None
        ]
        if rows:
            tables["price_stats"] = _md_table(rows, ["Metric", "Value"])
    stats_result = data.get("stats")
    if isinstance(stats_result, Mapping):
        summary_rows = stats_result.get("summary_rows") or []
        if summary_rows:
            rows = [
                [
                    row.get("location"),
                    row.get("property_type"),
                    row.get("stat_month"),
                    row.get("avg_price_per_m2"),
                    row.get("listing_count"),
                ]
                for row in summary_rows
                if isinstance(row, Mapping)
            ]
            if rows:
                tables["summary"] = _md_table(
                    rows,
                    ["Area", "Type", "Month", "Avg EGP/m²", "Listings"],
                )
        elif isinstance(stats_result.get("summary"), list):
            # Fallback: the compact per-series summary.
            rows = []
            for entry in stats_result["summary"]:
                if not isinstance(entry, Mapping):
                    continue
                points = entry.get("points") or []
                if points:
                    latest = points[-1]
                    rows.append(
                        [
                            entry.get("location"),
                            entry.get("property_type"),
                            latest.get("month"),
                            latest.get("avg_price_per_m2"),
                            latest.get("listing_count"),
                        ]
                    )
            if rows:
                tables["summary"] = _md_table(
                    rows,
                    ["Area", "Type", "Month", "Avg EGP/m²", "Listings"],
                )
    return tables


def chart_fence(title: str, config: Mapping[str, Any]) -> str:
    """The self-contained chart artifact inside the .md file.

    A fenced ```` ```chart ```` block carrying the Chart.js config as
    JSON: the file renders its charts wherever markdown + the chart
    JSON are understood, and the download serves it verbatim.
    """
    payload = json.dumps(
        {"title": title, "config": config},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return f"```chart\n{payload}\n```"


def assemble_report_markdown(
    markdown: str,
    charts: Mapping[str, Mapping[str, Any]],
    tables: Mapping[str, str],
) -> str:
    """Replace the writer's markers with real artifacts; append the
    unused ones as a data appendix.

    The model proposes placement; the tool disposes — every number and
    chart in the final file comes from the data queries, never from the
    writer's imagination (§5's posture, made mechanical).
    """

    def _replace(match: re.Match[str]) -> str:
        kind, name = match.group(1), match.group(2)
        if kind == "chart" and name in charts:
            chart = charts[name]
            return chart_fence(
                str(chart.get("title") or name), chart.get("config") or {}
            )
        if kind == "table" and name in tables:
            return tables[name]
        return match.group(0)  # unknown marker: left verbatim, stripped below

    assembled = _MARKER_RE.sub(_replace, markdown)
    # Which artifacts the writer actually placed (checked against the
    # *original* markdown — the markers are gone from the assembled
    # text). Whitespace-tolerant: ``{{ chart:trend }}`` counts.
    placed = set(_MARKER_RE.findall(markdown))
    used_charts = {
        name for kind, name in placed if kind == "chart" and name in charts
    }
    used_tables = {
        name for kind, name in placed if kind == "table" and name in tables
    }
    # Markers still present but unknown (writer hallucinated a name)
    # are removed so no raw {{...}} ships in the file.
    assembled = _MARKER_RE.sub("", assembled)

    unused_charts = [
        (name, charts[name]) for name in charts if name not in used_charts
    ]
    unused_tables = [
        (name, tables[name]) for name in tables if name not in used_tables
    ]
    if unused_charts or unused_tables:
        appendix: list[str] = ["", "## Data appendix", ""]
        for name, chart in unused_charts:
            appendix.append(chart_fence(
                str(chart.get("title") or name), chart.get("config") or {}
            ))
        for _name, table in unused_tables:
            appendix.extend(["", table])
        assembled = assembled.rstrip() + "\n" + "\n".join(appendix)
    return assembled[:MAX_REPORT_CHARS]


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
    """Generate + persist the market report for the session's criteria.

    The returned payload carries the ``.md`` file's markdown (charts and
    tables embedded), the chart configs (the graph streams them as live
    chart blocks), and the persisted report id.
    """
    user_message = str(arguments.get("message", ""))
    data = await gather_report_data(context, state)
    data_context = build_data_context(
        data.get("stats"), data.get("price_stats"), data.get("total"),
        bands=data.get("bands"),
    )
    markdown, model, provider = await generate_report_markdown(
        context, user_message, data_context
    )
    charts = build_report_charts(data)
    tables = build_report_tables(data)
    assembled = assemble_report_markdown(markdown, charts, tables)

    title = _report_title(
        assembled, f"Market report — {datetime.now(timezone.utc):%b %Y}"
    )

    user_key = context.user_id or "anonymous"
    report_id = await persist_report(
        context,
        session_id=state.session_id,
        user_key=user_key,
        title=title,
        markdown=assembled,
    )
    result = {
        "tool": TOOL_NAME,
        "report_id": report_id,
        "title": title,
        "md": assembled,
        # Chart configs for the live block stream (the .md carries its
        # own embedded copies in ```chart fences).
        "charts": [
            {"title": str(chart.get("title")), "config": chart.get("config")}
            for chart in charts.values()
        ],
        "model": model,
        "provider": provider,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    context.shared["last_report"] = result
    context.shared["last_dataset_title"] = title
    return result


__all__ = [
    "TOOL_NAME",
    "assemble_report_markdown",
    "build_data_context",
    "build_report_charts",
    "build_report_tables",
    "chart_fence",
    "generate_report_markdown",
    "persist_report",
    "report_gen",
]
