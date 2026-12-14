"""chart_gen — the Chart.js configuration tool (§4 Layer 2, §6).

Charts are JSON UI data, never server-rendered images (§6 decision
table): the frontend's Chart.js renders interactive Arabic charts
natively. The rewrite turns the old two-hardcoded-kinds tool into a
**type registry** driven by the two things the agent supplies (graph
spec: "the agent uses [the] tool by providing a data query + a config
for the chart"):

* a **data query** — the metric the chart draws from
  (:mod:`src.agent.tools.data_query`): the turn's shared dataset when
  a sibling already ran one (``market_stats`` turns), or a fresh query
  otherwise (``chart:''``-only turns);
* a **chart config** — ``{"type": ..., "title": ..., "x_label": ...,
  "y_label": ...}``; the type comes from the decision model's
  ``chart_type`` pick (a choice question over the registry) or the
  caller's explicit config.

Supported types (each maps to the exact Chart.js v4 shape the
frontend's react-chartjs-2 mount renders — ``Bar``, ``Line``, ``Pie``,
``Doughnut``; scatter and area ride the Line controller):

* ``line`` — a trend over time (labels + series);
* ``area`` — a line with filled volume;
* ``scatter`` — numeric x/y points (price vs size), rendered as a
  Line controller with ``showLine: false``;
* ``bar`` / ``hbar`` — category comparisons, vertical or horizontal;
* ``pie`` / ``doughnut`` — shares of a whole (single series).

The builders are pure and synchronous — no LLM, no database, no
session: given a dataset they deterministically emit the Chart.js
config, which keeps them unit-testable and cheap (zero extra LLM calls
for an explicit "ارسم جراف" request).
"""

from __future__ import annotations

from typing import Any
from collections.abc import Mapping

from src.agent.state import AgentState
from src.agent.tools.base import ToolContext, ToolError, register_tool
from src.core.logging import get_logger

logger = get_logger(__name__)

TOOL_NAME = "chart_gen"

# The registry — the decision model's chart_type choice question is
# built from this vocabulary (prompts.CHART_TYPES must stay in sync).
CHART_TYPES: tuple[str, ...] = (
    "bar", "hbar", "line", "area", "scatter", "pie", "doughnut",
)

# Chart.js palette — accessible, print-friendly, distinct in grayscale.
_COLORS = (
    "#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2",
)

# Y-axis label: EGP/m² values are large; divide for readability.
_PER_M2_AXIS_LABEL = "EGP/m² (thousands)"
_PER_M2_DIVISOR = 1000


# ---------------------------------------------------------------------------
# Pure config builders (unit-tested; no I/O)
# ---------------------------------------------------------------------------


def line_chart_config(
    title: str,
    labels: list[str],
    datasets: list[dict[str, Any]],
    *,
    x_label: str = "Month",
    y_label: str = _PER_M2_AXIS_LABEL,
    fill: bool = False,
) -> dict[str, Any]:
    """A Chart.js v4 line configuration (area when ``fill=True``)."""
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
                "fill": fill or bool(dataset.get("fill", False)),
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
                "x": {"title": {"display": True, "text": x_label}},
                "y": {
                    "title": {"display": True, "text": y_label},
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
    x_label: str | None = None,
    y_label: str | None = None,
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
                    "title": {
                        "display": x_label is not None or not horizontal,
                        "text": x_label if x_label is not None else axis_label,
                    }
                },
                "y": {
                    "title": {
                        "display": y_label is not None or horizontal,
                        "text": y_label if y_label is not None else axis_label,
                    }
                },
            },
        },
    }


def scatter_chart_config(
    title: str,
    points: list[dict[str, float]],
    *,
    x_label: str = "Size (m²)",
    y_label: str = "Price (M EGP)",
) -> dict[str, Any]:
    """A scatter plot: the Line controller with ``showLine: false`` and
    parsed {x, y} data (Chart.js's scatter rendering — kept as type
    "line" so the frontend's Line mount renders it)."""
    return {
        "type": "line",
        "data": {
            "datasets": [
                {
                    "label": title,
                    "data": points,
                    "borderColor": _COLORS[0],
                    "backgroundColor": f"{_COLORS[0]}55",
                    "pointRadius": 3,
                    "showLine": False,
                }
            ]
        },
        "options": {
            "responsive": True,
            "maintainAspectRatio": False,
            "plugins": {
                "title": {"display": True, "text": title},
                "legend": {"display": False},
            },
            "scales": {
                "x": {
                    "type": "linear",
                    "title": {"display": True, "text": x_label},
                },
                "y": {
                    "type": "linear",
                    "title": {"display": True, "text": y_label},
                    "beginAtZero": True,
                },
            },
        },
    }


def pie_chart_config(
    title: str,
    labels: list[str],
    values: list[float],
    *,
    doughnut: bool = False,
) -> dict[str, Any]:
    """A pie / doughnut configuration (shares of a whole)."""
    return {
        "type": "doughnut" if doughnut else "pie",
        "data": {
            "labels": labels,
            "datasets": [
                {
                    "label": title,
                    "data": values,
                    "backgroundColor": [
                        _COLORS[i % len(_COLORS)] for i in range(len(values))
                    ],
                    "borderWidth": 1,
                }
            ],
        },
        "options": {
            "responsive": True,
            "maintainAspectRatio": False,
            "plugins": {
                "title": {"display": True, "text": title},
                "legend": {"position": "bottom"},
            },
        },
    }


def _empty_result(reason: str, title: str | None = None) -> dict[str, Any]:
    return {
        "tool": TOOL_NAME,
        "title": title,
        "config": None,
        "empty": True,
        "reason": reason,
    }


def _default_type_for_dataset(dataset: Mapping[str, Any]) -> str:
    kind = dataset.get("kind")
    if kind == "timeseries":
        return "line"
    if kind == "scatter":
        return "scatter"
    if kind in ("distribution", "categorical"):
        return "bar"
    return "bar"


def _dataset_from_legacy_stats(
    stats_result: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Bridge: a stats_search result (the pre-rewrite shared scratch)
    → the timeseries dataset shape."""
    series = stats_result.get("series") or []
    if not series:
        return None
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
                values.append(
                    round(float(raw) / _PER_M2_DIVISOR, 2) if raw else None
                )
            except (TypeError, ValueError):
                values.append(None)
        datasets.append({"label": label, "data": values})
    return {
        "kind": "timeseries",
        "labels": month_keys,
        "series": datasets,
        "unit": _PER_M2_AXIS_LABEL,
    }


def build_chart_config(
    dataset: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    fallback_title: str | None = None,
) -> dict[str, Any]:
    """Dataset + agent config → one Chart.js config.

    The dispatcher validates the requested type against the registry,
    picks sensible defaults per dataset kind, and lets the config's
    ``title`` / ``x_label`` / ``y_label`` override the axis labels.
    Raises :class:`ToolError` for an unknown type (a config typo, never
    a silent wildcard).
    """
    chart_type = str(config.get("type") or _default_type_for_dataset(dataset))
    if chart_type not in CHART_TYPES:
        raise ToolError(
            f"Unknown chart type {chart_type!r} "
            f"(valid: {', '.join(CHART_TYPES)})",
            details={"type": chart_type, "valid": list(CHART_TYPES)},
        )
    title = str(config.get("title") or fallback_title or "Chart")
    x_label = config.get("x_label")
    y_label = config.get("y_label")
    kind = dataset.get("kind")

    if chart_type in ("pie", "doughnut"):
        labels = [str(label) for label in dataset.get("labels") or []]
        first_series = (dataset.get("series") or [{}])[0]
        values = [
            float(v)
            for v in (first_series.get("data") or [])
            if v is not None
        ]
        if not labels or not values:
            return _pie_empty(chart_type, title)
        return pie_chart_config(
            title, labels, values, doughnut=(chart_type == "doughnut")
        )

    if chart_type == "scatter":
        points: list[dict[str, float]] = []
        for p in (dataset.get("points") or []):
            if not isinstance(p, dict):
                continue
            x, y = p.get("x"), p.get("y")
            if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
                continue
            points.append({"x": float(x), "y": float(y)})
        if not points:
            raise ToolError(
                "A scatter chart needs x/y points; run the price_vs_size "
                "data query first.",
                details={"dataset_kind": kind},
            )
        return scatter_chart_config(
            title,
            points,
            x_label=str(x_label or "Size (m²)"),
            y_label=str(y_label or "Price (M EGP)"),
        )

    labels = [str(label) for label in dataset.get("labels") or []]
    series: list[dict[str, Any]] = list(dataset.get("series") or [])
    if not labels or not series:
        raise ToolError(
            "The dataset has no plottable series.",
            details={"dataset_kind": kind},
        )

    if chart_type in ("line", "area"):
        return line_chart_config(
            title,
            labels,
            series,
            x_label=str(x_label or "Month"),
            y_label=str(y_label or str(dataset.get("unit") or _PER_M2_AXIS_LABEL)),
            fill=(chart_type == "area"),
        )

    # bar / hbar: the first series (counts/comparisons are single-series
    # datasets by construction).
    values = [
        float(v) if v is not None else 0.0
        for v in (series[0].get("data") or [])
    ]
    return bar_chart_config(
        title,
        labels,
        values,
        axis_label=str(y_label or str(dataset.get("unit") or "Properties")),
        horizontal=(chart_type == "hbar"),
        x_label=str(x_label) if x_label is not None else None,
        y_label=str(y_label) if y_label is not None else None,
    )


def _pie_empty(chart_type: str, title: str) -> dict[str, Any]:
    return _empty_result(f"no_data_for_{chart_type}", title)


# ---------------------------------------------------------------------------
# The tool
# ---------------------------------------------------------------------------


@register_tool(TOOL_NAME)
async def chart_gen(
    context: ToolContext, state: AgentState, arguments: Mapping[str, Any]
) -> dict[str, Any]:
    """Build a Chart.js config from a data query + the agent's config.

    Resolution order for the dataset:

    1. ``context.shared["last_dataset"]`` — a data_query (or report)
       run earlier in the same turn;
    2. the legacy ``last_stats`` bridge (a stats_search result);
    3. a fresh :mod:`~src.agent.tools.data_query` run with the
       ``data_query`` argument (or the default metric), when a database
       is configured.

    The chart type comes from ``arguments["config"]["type"]``, then
    ``arguments["chart_type"]`` (the decision model's pick), then the
    dataset's natural default.
    """
    dataset: Mapping[str, Any] | None = context.shared.get("last_dataset")
    if dataset is None:
        legacy_stats = context.shared.get("last_stats")
        if isinstance(legacy_stats, Mapping) and legacy_stats.get("series"):
            dataset = _dataset_from_legacy_stats(legacy_stats)
    if dataset is None and context.session_factory is not None:
        from src.agent.tools.data_query import data_query

        query = dict(arguments.get("data_query") or {})
        if not query.get("metric"):
            # Legacy ``kind`` argument and the default both mean the
            # stats trend; the scatter default rides the price/size
            # metric so an explicit "scatter" pick works standalone.
            requested_type = (
                (arguments.get("config") or {}).get("type")
                or arguments.get("chart_type")
            )
            legacy_kind = arguments.get("kind")
            if requested_type == "scatter":
                query["metric"] = "price_vs_size"
            elif legacy_kind == "price_bands":
                query["metric"] = "price_bands"
            else:
                query["metric"] = "avg_price_per_m2"
        query_result = await data_query(context, state, {"query": query})
        dataset = query_result.get("dataset")
        context.shared["last_dataset"] = dataset

    if not isinstance(dataset, Mapping) or not dataset.get("kind"):
        return _empty_result("no_data_available")

    config = dict(arguments.get("config") or {})
    if not config.get("type") and arguments.get("chart_type"):
        config["type"] = arguments.get("chart_type")
    if not config.get("title"):
        config["title"] = (
            context.shared.get("last_dataset_title")
            or (dataset.get("title"))
            or arguments.get("title")
        )

    built = build_chart_config(
        dataset,
        config,
        fallback_title=str(arguments.get("title") or "Chart"),
    )
    result = {
        "tool": TOOL_NAME,
        "title": built["options"]["plugins"]["title"]["text"],
        "config": built,
        "empty": False,
        "chart_type": config.get("type") or _default_type_for_dataset(dataset),
        "dataset_kind": dataset.get("kind"),
    }
    context.shared["last_chart"] = result
    return result


__all__ = [
    "CHART_TYPES",
    "TOOL_NAME",
    "bar_chart_config",
    "build_chart_config",
    "chart_gen",
    "line_chart_config",
    "pie_chart_config",
    "scatter_chart_config",
]
