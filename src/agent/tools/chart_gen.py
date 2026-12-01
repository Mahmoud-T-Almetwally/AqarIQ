"""chart_gen — the Chart.js configuration tool (§4 Layer 2, §6).

Charts are JSON UI data, never server-rendered images (§6 decision
table): the frontend's Chart.js renders interactive Arabic charts
natively. This tool builds the configuration from two sources, in
order:

1. **stats-first** (§4): the ``market_stats`` slice from a preceding
   ``stats_search`` run in the same turn (``context.shared``), or a
   fresh one when the chart request is the turn's first tool;
2. **price distribution** from the db_search result's filter set (the
   price-band histogram of matching properties).

The builder is pure and synchronous — no LLM, no database, no session:
given the stats slice it deterministically emits the Chart.js config.
That keeps it unit-testable and cheap (zero extra LLM calls for an
explicit "ارسم جراف" request).
"""

from __future__ import annotations

from typing import Any
from collections.abc import Mapping

from src.agent.state import AgentState
from src.agent.tools.base import ToolContext, register_tool
from src.core.logging import get_logger

logger = get_logger(__name__)

TOOL_NAME = "chart_gen"

# Chart.js palette — accessible, print-friendly, distinct in grayscale.
_COLORS = (
    "#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2",
)

# Y-axis label: EGP/m² values are large; divide for readability.
_PER_M2_DIVISOR = 1000
_PER_M2_AXIS_LABEL = "EGP/m² (thousands)"


def line_chart_config(
    title: str,
    labels: list[str],
    datasets: list[dict[str, Any]],
) -> dict[str, Any]:
    """A Chart.js v4 line configuration (frontend renders as-is)."""
    palette = list(_COLORS)
    styled: list[dict[str, Any]] = []
    for index, dataset in enumerate(datasets):
        color = palette[index % len(palette)]
        styled.append(
            {
                **dataset,
                "borderColor": color,
                "backgroundColor": f"{color}33",
                "tension": 0.25,
                "pointRadius": 2,
                "fill": dataset.get("fill", False),
            }
        )
    return {
        "type": "line",
        "data": {"labels": labels, "datasets": styled},
        "options": {
            "responsive": True,
            "maintainAspectRatio": False,
            "plugins": {
                "title": {"display": True, "text": title},
                "legend": {"position": "bottom"},
            },
            "scales": {
                "x": {"title": {"display": True, "text": "Month"}},
                "y": {
                    "title": {"display": True, "text": _PER_M2_AXIS_LABEL},
                    "beginAtZero": False,
                },
            },
        },
    }


def bar_chart_config(
    title: str,
    labels: list[str],
    values: list[float],
    *,
    axis_label: str = "Properties",
    horizontal: bool = False,
) -> dict[str, Any]:
    """A Chart.js v4 bar configuration (counts, comparisons, bands)."""
    return {
        "type": "bar",
        "data": {
            "labels": labels,
            "datasets": [
                {
                    "label": title,
                    "data": values,
                    "backgroundColor": list(_COLORS[: len(values)])
                    or list(_COLORS),
                    "borderRadius": 3,
                }
            ],
        },
        "options": {
            "responsive": True,
            "maintainAspectRatio": False,
            "indexAxis": "y" if horizontal else "x",
            "plugins": {
                "title": {"display": True, "text": title},
                "legend": {"display": False},
            },
            "scales": {
                "x": {
                    "title": {"display": not horizontal, "text": axis_label}
                },
                "y": {
                    "title": {"display": horizontal, "text": axis_label}
                },
            },
        },
    }


def _series_from_stats(stats_result: Mapping[str, Any]) -> tuple[str, list[str], list[dict[str, Any]]]:
    """Stats slice → (title, month labels, per-location datasets)."""
    title = stats_result.get("title") or "Avg EGP/m²"
    series = stats_result.get("series") or []
    if not series:
        return title, [], []

    # Union of months across series, chronological.
    month_keys: list[str] = []
    for entry in series:
        for point in entry.get("points") or []:
            month = point.get("stat_month")
            if month and month not in month_keys:
                month_keys.append(month)
    month_keys.sort()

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
                values.append(round(float(raw) / _PER_M2_DIVISOR, 2) if raw else None)
            except (TypeError, ValueError):
                values.append(None)
        datasets.append({"label": label, "data": values})
    return title, month_keys, datasets


@register_tool(TOOL_NAME)
async def chart_gen(
    context: ToolContext, state: AgentState, arguments: Mapping[str, Any]
) -> dict[str, Any]:
    """Build a Chart.js config from the turn's stats (or a fresh slice).

    ``arguments.kind`` selects the chart: ``price_per_m2`` (default,
    line over months) or ``price_bands`` (bar over the db_search filter
    set's price distribution, computed from the carousel items).
    """
    # Source data: this turn's stats_search, else fetch one now.
    stats_result: Mapping[str, Any] | None = context.shared.get("last_stats")
    if stats_result is None and context.session_factory is not None:
        from src.agent.tools.stats_search import stats_search

        stats_result = await stats_search(context, state, {})

    kind = arguments.get("kind", "price_per_m2")
    if kind == "price_bands":
        items = context.shared.get("last_carousel_items") or []
        if not items and context.session_factory is not None:
            # No carousel this turn (chart-only request): pull a page
            # over the session's filters so the histogram reflects the
            # same filter set the user is talking about.
            from src.agent.tools.db_search import db_search

            search_result = await db_search(context, state, {})
            items = search_result.get("items") or []
        # Price-band histogram from the matches' price fields.
        bands = [
            "0-1m", "1m-2.5m", "2.5m-5m", "5m-10m",
            "10m-20m", "20m-50m", "50m-100m", "100m+",
        ]
        counts = [0] * len(bands)
        for item in items:
            raw = item.get("price_egp")
            try:
                price = float(raw) if raw is not None else None
            except (TypeError, ValueError):
                price = None
            if price is None:
                continue
            for index, (low, high) in enumerate([
                (0, 1e6), (1e6, 2.5e6), (2.5e6, 5e6), (5e6, 10e6),
                (10e6, 20e6), (20e6, 50e6), (50e6, 100e6), (100e6, None),
            ]):
                if price >= low and (high is None or price < high):
                    counts[index] += 1
                    break
        title = f"Price distribution — {len(items)} shown matches"
        config = bar_chart_config(title, bands, [float(c) for c in counts])
    else:
        if stats_result is None:
            return {
                "tool": TOOL_NAME,
                "title": None,
                "config": None,
                "empty": True,
                "reason": "no_stats_available",
            }
        title, labels, datasets = _series_from_stats(stats_result)
        if not datasets:
            return {
                "tool": TOOL_NAME,
                "title": title,
                "config": None,
                "empty": True,
                "reason": "no_series_data",
            }
        config = line_chart_config(title, labels, datasets)

    result = {
        "tool": TOOL_NAME,
        "title": config["options"]["plugins"]["title"]["text"],
        "config": config,
        "empty": False,
    }
    context.shared["last_chart"] = result
    return result


__all__ = [
    "TOOL_NAME",
    "bar_chart_config",
    "chart_gen",
    "line_chart_config",
]
