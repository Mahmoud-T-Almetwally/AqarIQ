"""data_query — the agent's data-query & summarization tool (§4).

The rewrite's tool for "data queries & summarization": one tool turns a
small, validated *query spec* into a chart-ready dataset plus a compact
synthesis summary. It is the data source the chart tool (data query +
config, per the graph spec) and the report tool (queries and charts
*within the file*) build on — and it answers "market stats" turns on
its own, the summary feeding synthesis directly.

Query metrics (``arguments.query.metric``):

* ``avg_price_per_m2`` — the precomputed ``market_stats`` series over
  months, per location × property type (stats-first, §4: never ad-hoc
  ``GROUP BY`` against a cold database). Delegates to the
  ``stats_search`` tool so both share location resolution + caches.
* ``price_stats`` — min / max / avg / median price and avg EGP/m² over
  the session's filter set (the read API's cached aggregate).
* ``price_bands`` — the price distribution of the matching properties
  across fixed EGP bands (one bounded search page, never a scan).
* ``counts_by_type`` / ``counts_by_location`` — faceted counts over the
  filter set (the read API's facet builders, cached).

Every metric reuses the same validated filter projection
(:func:`~src.agent.tools.db_search.build_filters`) and the same
repository + Redis caches as the read API — the agent never bypasses
the filter contract (§5's guardrail posture).
"""

from __future__ import annotations

from typing import Any
from collections.abc import Mapping, Sequence

from src.agent.state import AgentState
from src.agent.tools.base import ToolContext, register_tool
from src.core.exceptions import DatabaseError
from src.core.logging import get_logger

logger = get_logger(__name__)

TOOL_NAME = "data_query"

# The query vocabulary (validated; unknown metrics are a ToolError, not
# a silent wildcard).
METRICS: tuple[str, ...] = (
    "avg_price_per_m2",
    "price_stats",
    "price_bands",
    "price_vs_size",
    "counts_by_type",
    "counts_by_location",
)

# Price bands for the distribution metric (EGP). Fixed, readable bins.
PRICE_BANDS: tuple[tuple[str, float, float | None], ...] = (
    ("0-1m", 0.0, 1e6),
    ("1m-2.5m", 1e6, 2.5e6),
    ("2.5m-5m", 2.5e6, 5e6),
    ("5m-10m", 5e6, 10e6),
    ("10m-20m", 10e6, 20e6),
    ("20m-50m", 20e6, 50e6),
    ("50m-100m", 50e6, 100e6),
    ("100m+", 100e6, None),
)

# How many properties feed the price-band distribution (one bounded,
# cached search page — the full count rides along as ``total``).
BANDS_PAGE_SIZE = 50

_PER_M2_DIVISOR = 1000  # EGP/m² → thousands, for readable charts


def _band_for(price: float) -> str | None:
    for label, low, high in PRICE_BANDS:
        if price >= low and (high is None or price < high):
            return label
    return None


async def data_query(
    context: ToolContext, state: AgentState, arguments: Mapping[str, Any]
) -> dict[str, Any]:
    """Run one validated data query for the session's criteria.

    ``arguments``: ``query`` (``{"metric": ...}``, optionally
    ``location_words`` / ``months`` for the stats metric), and the
    resulting dataset rides ``context.shared["last_dataset"]`` for the
    chart/report tools in the same turn.
    """
    query = arguments.get("query") or {}
    if isinstance(query, str):  # tolerant: a bare metric string
        query = {"metric": query}
    metric = str(query.get("metric") or "avg_price_per_m2")
    if metric not in METRICS:
        from src.agent.tools.base import ToolError

        raise ToolError(
            f"Unknown data-query metric {metric!r} "
            f"(valid: {', '.join(METRICS)})",
            details={"metric": metric, "valid": list(METRICS)},
        )

    if metric == "avg_price_per_m2":
        return await _query_stats(context, state, query)
    return await _query_over_filters(context, state, metric)


# ---------------------------------------------------------------------------
# avg_price_per_m2 — the market_stats series (stats-first)
# ---------------------------------------------------------------------------


async def _query_stats(
    context: ToolContext, state: AgentState, query: Mapping[str, Any]
) -> dict[str, Any]:
    from src.agent.tools.stats_search import stats_search

    stats = await stats_search(
        context,
        state,
        {
            "months": int(query.get("months") or 12),
            "location_words": list(query.get("location_words") or []),
        },
    )
    series = stats.get("series") or []

    # Chart-ready timeseries: union of months, one dataset per series.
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

    dataset = {
        "kind": "timeseries",
        "labels": month_keys,
        "series": datasets,
        "unit": "EGP/m² (thousands)",
    }
    result = {
        "tool": TOOL_NAME,
        "metric": "avg_price_per_m2",
        "title": stats.get("title") or "Avg EGP/m²",
        "query": {
            "metric": "avg_price_per_m2",
            "months": stats.get("months"),
        },
        "dataset": dataset,
        "summary": stats.get("summary") or [],
        "total": sum(
            len(entry.get("points") or []) for entry in series
        ),
    }
    context.shared["last_dataset"] = dataset
    context.shared["last_dataset_title"] = result["title"]
    return result


# ---------------------------------------------------------------------------
# Filter-set metrics (price_stats / price_bands / counts_*)
# ---------------------------------------------------------------------------


async def _query_over_filters(
    context: ToolContext, state: AgentState, metric: str
) -> dict[str, Any]:
    from src.agent.tools.db_search import build_filters
    from src.db.repositories.properties import PropertiesRepository

    if context.session_factory is None:
        raise DatabaseError(
            "Data queries are unavailable (database not configured).",
            details={"tool": TOOL_NAME, "metric": metric},
        )
    filters = build_filters(state.criteria.model_dump())
    async with context.session_factory() as session:
        repo = PropertiesRepository(
            session,
            redis=context.redis,
            cache_version=context.cache_version,
        )
        if metric == "price_stats":
            stats = await repo.price_stats(filters)
            total = await repo.count(filters)
            result = _stats_result(stats, total)
        elif metric == "price_bands":
            page_filters = filters.model_copy(
                update={"limit": BANDS_PAGE_SIZE, "offset": 0}
            )
            items, total = await repo.search(page_filters)
            result = _bands_result(items, total)
        elif metric == "price_vs_size":
            page_filters = filters.model_copy(
                update={"limit": BANDS_PAGE_SIZE, "offset": 0}
            )
            items, total = await repo.search(page_filters)
            result = _scatter_result(items, total)
        else:
            # counts_by_type / counts_by_location
            facets = await repo.facets(filters)
            total = await repo.count(filters)
            result = _counts_result(metric, facets, total)
    context.shared["last_dataset"] = result["dataset"]
    context.shared["last_dataset_title"] = result["title"]
    return result


def _stats_result(stats: Mapping[str, Any], total: int) -> dict[str, Any]:
    dataset = {
        "kind": "stats",
        "stats": dict(stats),
        "total": total,
    }
    return {
        "tool": TOOL_NAME,
        "metric": "price_stats",
        "title": "Price statistics (matching properties)",
        "query": {"metric": "price_stats"},
        "dataset": dataset,
        "summary": {"price_statistics": dict(stats), "matching": total},
        "total": total,
    }


def _bands_result(
    items: Sequence[Mapping[str, Any]], total: int
) -> dict[str, Any]:
    labels = [label for label, _, _ in PRICE_BANDS]
    counts = [0] * len(labels)
    for item in items:
        raw = item.get("price_egp")
        try:
            price = float(raw) if raw is not None else None
        except (TypeError, ValueError):
            price = None
        if price is None:
            continue
        band = _band_for(price)
        if band is not None:
            counts[labels.index(band)] += 1
    dataset = {
        "kind": "distribution",
        "labels": labels,
        "series": [
            {"label": "Properties", "data": [float(c) for c in counts]}
        ],
        "unit": "properties",
    }
    return {
        "tool": TOOL_NAME,
        "metric": "price_bands",
        "title": f"Price distribution — {total} matching properties",
        "query": {"metric": "price_bands"},
        "dataset": dataset,
        "summary": {
            "bands": dict(zip(labels, counts)),
            "sampled": len(items),
            "matching": total,
        },
        "total": total,
    }


def _scatter_result(
    items: Sequence[Mapping[str, Any]], total: int
) -> dict[str, Any]:
    """Price-vs-size points for scatter charts (a bounded search page)."""
    points: list[dict[str, float]] = []
    for item in items:
        raw_price = item.get("price_egp")
        raw_size = item.get("size_m2")
        try:
            price = float(raw_price) if raw_price is not None else None
            size = float(raw_size) if raw_size is not None else None
        except (TypeError, ValueError):
            continue
        if price is None or size is None or size <= 0:
            continue
        points.append({"x": size, "y": round(price / 1e6, 3)})
    dataset = {
        "kind": "scatter",
        "points": points,
        "unit": "price M EGP vs m²",
    }
    return {
        "tool": TOOL_NAME,
        "metric": "price_vs_size",
        "title": f"Price vs size — {total} matching properties",
        "query": {"metric": "price_vs_size"},
        "dataset": dataset,
        "summary": {
            "points": len(points),
            "sampled": len(items),
            "matching": total,
        },
        "total": total,
    }


def _counts_result(
    metric: str, facets: Mapping[str, list[tuple[Any, int]]], total: int
) -> dict[str, Any]:
    facet_name = (
        "property_type" if metric == "counts_by_type" else "city"
    )
    buckets = list(facets.get(facet_name) or [])[:10]
    labels = [str(value) for value, _ in buckets]
    counts = [float(count) for _, count in buckets]
    dataset = {
        "kind": "categorical",
        "labels": labels,
        "series": [{"label": "Properties", "data": counts}],
        "unit": "properties",
    }
    title = (
        "Matching properties by type"
        if metric == "counts_by_type"
        else "Matching properties by area"
    )
    return {
        "tool": TOOL_NAME,
        "metric": metric,
        "title": title,
        "query": {"metric": metric},
        "dataset": dataset,
        "summary": {"buckets": dict(zip(labels, counts)), "matching": total},
        "total": total,
    }


register_tool(TOOL_NAME)(data_query)


__all__ = [
    "BANDS_PAGE_SIZE",
    "METRICS",
    "PRICE_BANDS",
    "TOOL_NAME",
    "data_query",
]
