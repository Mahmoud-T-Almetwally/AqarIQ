"""queries — the intrinsic query engine behind chart/report/survey tools.

The rewrite's tool-call contract (the agent-loop spec) removed the
stand-alone data-query *tool*: chart, report and survey tools perform
their queries themselves. This module is the shared engine they call —
one place that turns a small, validated **column spec** into a
chart-ready dataset, so every tool reads the market through the same
stats-first, Redis-cached paths (§2 Tier 3) and the same filter
contract (§5's guardrail posture).

A spec is ``(x, y, filters)`` — the exact call shape the chart tool
accepts (``{"x": ..., "y": ..., "type": ..., "filters": {...}}``):

* ``x`` — a *dimension* column (``city``, ``compound``,
  ``governorate``, ``property_type``, ``price_band``,
  ``delivery_year``) or the numeric ``size_m2``;
* ``y`` — a *measure* column (``avg_price_per_m2``, ``count``,
  ``price_egp``);
* ``filters`` — the browsing/market-stats filter set, already parsed
  and corrected by :mod:`src.agent.tools.filters`.

Valid pairs and their data source (the pair *is* the query — there is
no separate metric vocabulary to misuse):

======================================= =====================================
(x, y)                                  Source
======================================= =====================================
``city|compound|governorate|             the stats leaderboard (the
property_type × avg_price_per_m2``      single snapshot month per slice,
                                        listing-count weighted)
``city|compound|governorate|            the read API's cached facet
property_type|price_band|delivery_year| counts
finishing × count``
``size_m2 × price_egp``                 one bounded search page (scatter
                                        points)
======================================= =====================================

There is **no time axis**: the database holds a single stats snapshot
(one ``stat_month``), so ``month × avg_price_per_m2`` is not a valid
pair — a one-point series is not a chart. ``stats_series`` stays
available for a future multi-snapshot database, but nothing routes to
it while the snapshot is singular.

Datasets are the same shapes the chart builders consume
(``timeseries`` / ``categorical`` / ``scatter``), carrying a compact
``summary`` so Layer-4 synthesis can talk about the data without the
full series riding the prompt.
"""

from __future__ import annotations

from typing import Any
from collections.abc import Mapping, Sequence

from src.agent.state import AgentState
from src.agent.tools.base import ToolContext
from src.core.logging import get_logger

logger = get_logger(__name__)

TOOL_NAME = "queries"

# ---------------------------------------------------------------------------
# The column vocabulary (what a call may ask for)
# ---------------------------------------------------------------------------

#: Dimension columns (valid ``x`` values that are not numeric points).
#: ``month`` is absent by design: the database holds a single stats
#: snapshot, so there is no time axis to chart (see VALID_PAIRS).
DIMENSIONS: tuple[str, ...] = (
    "city", "compound", "governorate", "property_type",
    "price_band", "delivery_year", "finishing",
)

#: Measure columns (valid ``y`` values).
MEASURES: tuple[str, ...] = ("avg_price_per_m2", "count", "price_egp")

#: Numeric point columns (``x`` for the scatter source).
NUMERIC_COLUMNS: tuple[str, ...] = ("size_m2",)

#: Every column name a call may mention.
ALL_COLUMNS: tuple[str, ...] = DIMENSIONS + MEASURES + NUMERIC_COLUMNS

# The (x, y) → data-source table. This *is* the query: the pair names
# the aggregation the engine runs; nothing else is expressible.
#
# NOTE: there is NO (month, avg_price_per_m2) entry. The database holds
# a single stats snapshot (one stat_month) — a "price per m² over
# time" series is one point, which is not a chart. Time-trend requests
# are redirected by the parser to the snapshot leaderboard (see
# parse_chart_call's error message), and prompts.py derives its pair
# table from here, so the model is never taught a pair that will be
# rejected.
_SOURCE_SERIES = "stats_series"
_SOURCE_SUMMARY = "stats_summary"
_SOURCE_FACETS = "facets"
_SOURCE_SCATTER = "scatter"

VALID_PAIRS: dict[tuple[str, str], str] = {
    ("city", "avg_price_per_m2"): _SOURCE_SUMMARY,
    ("compound", "avg_price_per_m2"): _SOURCE_SUMMARY,
    ("governorate", "avg_price_per_m2"): _SOURCE_SUMMARY,
    ("property_type", "avg_price_per_m2"): _SOURCE_SUMMARY,
    ("city", "count"): _SOURCE_FACETS,
    ("compound", "count"): _SOURCE_FACETS,
    ("governorate", "count"): _SOURCE_FACETS,
    ("property_type", "count"): _SOURCE_FACETS,
    ("price_band", "count"): _SOURCE_FACETS,
    ("delivery_year", "count"): _SOURCE_FACETS,
    ("finishing", "count"): _SOURCE_FACETS,
    ("size_m2", "price_egp"): _SOURCE_SCATTER,
}

# How many scatter points one bounded search page yields (matches the
# old data-query bound; a scatter is a sample, never a scan).
SCATTER_PAGE_SIZE = 50

# Months per timeseries (the repository caps at 24).
DEFAULT_MONTHS = 12
_MONTHS_MIN, _MONTHS_MAX = 3, 24

# EGP/m² renders in thousands on charts (readability).
_PER_M2_DIVISOR = 1000
_PER_M2_UNIT = "EGP/m² (thousands)"

# Which facet name serves which dimension.
_FACET_FOR_DIMENSION: dict[str, str] = {
    "city": "city",
    "compound": "compound",
    "governorate": "governorate",
    "property_type": "property_type",
    "price_band": "price_band",
    "delivery_year": "delivery_year",
    "finishing": "finishing",
}


def source_for(x: str, y: str) -> str | None:
    """The data source serving an (x, y) pair, or ``None``."""
    return VALID_PAIRS.get((x, y))


def default_measure_for(x: str) -> str | None:
    """The natural measure for a dimension (the repair floor)."""
    if x == "size_m2":
        return "price_egp"
    if x in ("city", "compound", "governorate", "property_type"):
        return "avg_price_per_m2"
    return "count"


def default_dimension_for(y: str) -> str:
    """The natural dimension for a measure (the repair floor)."""
    if y == "avg_price_per_m2":
        return "compound"
    if y == "price_egp":
        return "size_m2"
    return "property_type"


def clamp_months(value: Any) -> int:
    """``months`` argument → the 3..24 window."""
    try:
        months = int(value)
    except (TypeError, ValueError):
        return DEFAULT_MONTHS
    return max(_MONTHS_MIN, min(months, _MONTHS_MAX))


# ---------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------


async def run_query(
    context: ToolContext,
    state: AgentState,
    spec: Mapping[str, Any],
) -> dict[str, Any]:
    """Execute one column spec intrinsically (stats-first, cached).

    ``spec`` is a *validated* spec dict: ``x``, ``y``, ``filters`` (a
    :class:`~src.db.search.PropertySearchFilters`) and optionally
    ``months``. Returns a dataset dict — possibly ``empty`` — never
    raises for missing data; only infrastructure failures propagate.

    A stats-slice source (series/summary) that carries filters the
    precomputed slice cannot express (price bounds, rooms, finishing…)
    is *acknowledged*, not silently widened: the engine runs one
    bounded count through the properties repository with the full
    corrected filter set, and marks the dataset ``partial`` — the
    filtered-conversation contract stays honest, the corrected set
    provably reaches the query layer, and the count rides the dataset
    summary instead of vanishing (the original bug: the trend query
    dropped the price ceiling on the floor, and nothing recorded the
    filter the user stated).
    """
    x = str(spec.get("x") or "compound")
    y = str(spec.get("y") or "avg_price_per_m2")
    source = source_for(x, y) or _SOURCE_SUMMARY
    if context.session_factory is None:
        return _empty(x, y, "no_database")

    from src.db.search import PropertySearchFilters

    filters = spec.get("filters")
    if not isinstance(filters, PropertySearchFilters):
        filters = PropertySearchFilters()
    months = clamp_months(spec.get("months"))

    if source == _SOURCE_SERIES:
        return await _acknowledge_unexpressible(
            context,
            await _query_stats_series(context, filters, x, y, months),
            filters,
        )
    if source == _SOURCE_SUMMARY:
        return await _acknowledge_unexpressible(
            context,
            await _query_stats_summary(context, filters, x, y),
            filters,
        )
    if source == _SOURCE_FACETS:
        return await _query_facets(context, filters, x, y)
    return await _query_scatter(context, filters, x, y)


# The slice parameters the stats sources can actually narrow on (the
# repository's ``location_ids`` / ``property_types``); anything else in
# the corrected filter set is un-expressible there.
_SLICE_FIELDS = frozenset(
    ("location_ids", "property_types", "location_words")
)


def _unexpressible_filters(
    filters: Any,
) -> dict[str, Any]:
    """The corrected filter fields the stats slice cannot carry — the
    set whose silent drop made the filtered-conversation contract a
    lie (everything except locations and property types)."""
    payload = filters.model_dump(mode="json", exclude_defaults=True)
    for knob in ("limit", "offset", "sort", "q", "include_inactive"):
        payload.pop(knob, None)
    for word in ("compounds", "cities", "governorates"):
        payload.pop(word, None)
    payload.pop("property_type", None)
    return payload


async def _acknowledge_unexpressible(
    context: ToolContext,
    dataset: dict[str, Any],
    filters: Any,
) -> dict[str, Any]:
    """Fold the un-expressible filters into the dataset honestly.

    One bounded :meth:`PropertiesRepository.count` with the *full*
    corrected filter set (a cached read on the read path the browsing
    API already uses) records what the filters mean for the story, and
    the dataset is marked ``partial`` — the series numbers themselves
    are the precomputed slice and cannot be narrowed further, but the
    count of matching listings rides the summary for synthesis and the
    query layer has provably seen the corrected set.
    """
    extra = _unexpressible_filters(filters)
    if not extra or dataset.get("empty"):
        return dataset
    count = await _bounded_count(context, filters)
    if count is None:
        return dataset
    dataset["partial"] = True
    dataset["summary"] = dict(dataset.get("summary") or {})
    dataset["summary"]["matching_listings"] = count
    dataset["summary"]["partial_filters"] = list(extra)
    dataset["total"] = count
    logger.info(
        "queries.stats_slice_partial",
        x=dataset.get("x"),
        y=dataset.get("y"),
        unexpressible=sorted(extra),
        matching=count,
    )
    return dataset


async def _bounded_count(
    context: ToolContext, filters: Any
) -> int | None:
    """One bounded count over the corrected filter set (cached, cheap;
    ``None`` on infrastructure failure — the acknowledgment is
    best-effort, never fatal to the chart)."""
    from src.db.repositories.properties import PropertiesRepository

    factory = context.session_factory
    if factory is None:
        return None
    try:
        async with factory() as session:
            repo = PropertiesRepository(
                session, redis=context.redis,
                cache_version=context.cache_version,
            )
            return await repo.count(filters)
    except Exception as error:  # noqa: BLE001 - acknowledgment is optional
        logger.warning(
            "queries.filter_acknowledgment_failed", error=str(error)[:200]
        )
        return None


def _empty(x: str, y: str, reason: str) -> dict[str, Any]:
    return {
        "tool": TOOL_NAME,
        "source": None,
        "x": x,
        "y": y,
        "kind": "empty",
        "labels": [],
        "series": [],
        "points": [],
        "unit": None,
        "title": None,
        "summary": {"reason": reason},
        "total": 0,
        "empty": True,
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# month × avg_price_per_m2 — the market_stats series (stats-first)
# ---------------------------------------------------------------------------


async def _location_ids(
    context: ToolContext, filters: Any
) -> tuple[list[int], list[dict[str, Any]]]:
    """Filter location names → ids via the typo-tolerant autocomplete
    (the same resolver the stats tool uses — one resolution rule)."""
    from src.agent.tools.stats_search import resolve_location_ids

    words: list[str] = []
    for slot in ("compounds", "cities", "governorates"):
        values = getattr(filters, slot, None) if not isinstance(
            filters, Mapping
        ) else filters.get(slot)
        words.extend(w for w in (values or []) if w)
    words = list(dict.fromkeys(words))
    return await resolve_location_ids(context, words)


async def _query_stats_series(
    context: ToolContext,
    filters: Any,
    x: str,
    y: str,
    months: int,
) -> dict[str, Any]:
    from src.db.repositories.market_stats import MarketStatsRepository

    factory = context.session_factory
    if factory is None:
        return _empty(x, y, "no_database")
    location_ids, matched = await _location_ids(context, filters)
    types = list(filters.property_type or [])[:3] or None

    async with factory() as session:
        repo = MarketStatsRepository(
            session, redis=context.redis, cache_version=context.cache_version
        )
        series = await repo.series(
            location_ids=location_ids or None,
            property_types=types,
            limit=months,
        )

    # Chart-ready timeseries: union of months, one dataset per series.
    month_keys: list[str] = []
    for entry in series:
        for point in entry.get("points") or []:
            month = point.get("stat_month")
            if month and month not in month_keys:
                month_keys.append(month)
    month_keys.sort()
    if not month_keys:
        return _empty(x, y, "no_stats_data")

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

    where = _where_label(matched, types)
    return {
        "tool": TOOL_NAME,
        "source": _SOURCE_SERIES,
        "x": x,
        "y": y,
        "kind": "timeseries",
        "labels": month_keys,
        "series": datasets,
        "unit": _PER_M2_UNIT,
        "title": f"Avg EGP/m² — {where}",
        "summary": {
            "series": [
                {"label": d["label"], "latest": _last_value(d["data"])}
                for d in datasets
            ],
            "months": len(month_keys),
        },
        "total": sum(len(e.get("points") or []) for e in series),
        "empty": False,
    }


# ---------------------------------------------------------------------------
# dimension × avg_price_per_m2 — the stats leaderboard, grouped
# ---------------------------------------------------------------------------


async def _query_stats_summary(
    context: ToolContext,
    filters: Any,
    x: str,
    y: str,
) -> dict[str, Any]:
    from src.db.repositories.market_stats import MarketStatsRepository

    factory = context.session_factory
    if factory is None:
        return _empty(x, y, "no_database")
    location_ids, matched = await _location_ids(context, filters)
    types = list(filters.property_type or [])[:3] or None

    async with factory() as session:
        repo = MarketStatsRepository(
            session, redis=context.redis, cache_version=context.cache_version
        )
        rows = await repo.summary(
            location_ids=location_ids or None,
            property_types=types,
            limit=30,
        )

    # Group the leaderboard rows by the requested dimension, keeping a
    # listing-count-weighted average so a busy compound outweighs a
    # one-listing outlier.
    buckets: dict[str, list[float]] = {}
    weights: dict[str, int] = {}
    for row in rows:
        location = row.get("location") or {}
        key = _dimension_value(x, location, row)
        if key is None:
            continue
        raw_value = row.get("avg_price_per_m2")
        if raw_value is None:
            continue
        try:
            value = float(raw_value)
            count = int(row.get("listing_count") or 0)
        except (TypeError, ValueError):
            continue
        buckets.setdefault(key, []).append(value)
        weights[key] = weights.get(key, 0) + max(count, 0)
    if not buckets:
        return _empty(x, y, "no_stats_data")

    labels = sorted(buckets, key=lambda k: -_weighted(buckets[k], weights, k))
    values = [
        round(_weighted(buckets[k], weights, k) / _PER_M2_DIVISOR, 2)
        for k in labels
    ][:12]
    labels = labels[:12]
    where = _where_label(matched, types)
    return {
        "tool": TOOL_NAME,
        "source": _SOURCE_SUMMARY,
        "x": x,
        "y": y,
        "kind": "categorical",
        "labels": labels,
        "series": [{"label": f"Avg EGP/m² — {where}", "data": values}],
        "unit": _PER_M2_UNIT,
        "title": f"Avg EGP/m² by {x.replace('_', ' ')} — {where}",
        "summary": {"by_" + x: dict(zip(labels, values))},
        "total": sum(weights.values()),
        "empty": False,
    }


# ---------------------------------------------------------------------------
# dimension × count — the read API's facet counts
# ---------------------------------------------------------------------------


async def _query_facets(
    context: ToolContext,
    filters: Any,
    x: str,
    y: str,
) -> dict[str, Any]:
    from src.db.repositories.properties import PropertiesRepository

    factory = context.session_factory
    if factory is None:
        return _empty(x, y, "no_database")
    facet_name = _FACET_FOR_DIMENSION[x]
    async with factory() as session:
        repo = PropertiesRepository(
            session, redis=context.redis, cache_version=context.cache_version
        )
        facets = await repo.facets(filters)
        total = await repo.count(filters)

    buckets = list((facets.get(facet_name) or []))[:12]
    if not buckets:
        return _empty(x, y, "no_data_for_facet")
    labels = [str(value) for value, _ in buckets]
    counts = [float(count) for _, count in buckets]
    return {
        "tool": TOOL_NAME,
        "source": _SOURCE_FACETS,
        "x": x,
        "y": y,
        "kind": "categorical",
        "labels": labels,
        "series": [{"label": "Properties", "data": counts}],
        "unit": "properties",
        "title": f"Matching properties by {x.replace('_', ' ')}",
        "summary": {"by_" + x: dict(zip(labels, counts)), "matching": total},
        "total": total,
        "empty": False,
    }


# ---------------------------------------------------------------------------
# size_m2 × price_egp — scatter points (one bounded page)
# ---------------------------------------------------------------------------


async def _query_scatter(
    context: ToolContext,
    filters: Any,
    x: str,
    y: str,
) -> dict[str, Any]:
    from src.db.repositories.properties import PropertiesRepository

    factory = context.session_factory
    if factory is None:
        return _empty(x, y, "no_database")
    page_filters = filters.model_copy(
        update={"limit": SCATTER_PAGE_SIZE, "offset": 0}
    )
    async with factory() as session:
        repo = PropertiesRepository(
            session, redis=context.redis, cache_version=context.cache_version
        )
        items, total = await repo.search(page_filters)

    points: list[dict[str, float]] = []
    for item in items:
        raw_price = item.get("price_egp")
        raw_size = item.get("size_m2")
        if raw_price is None or raw_size is None:
            continue
        try:
            price = float(raw_price)
            size = float(raw_size)
        except (TypeError, ValueError):
            continue
        if size <= 0:
            continue
        points.append({"x": size, "y": round(price / 1e6, 3)})

    if not points:
        return _empty(x, y, "no_data")
    return {
        "tool": TOOL_NAME,
        "source": _SOURCE_SCATTER,
        "x": x,
        "y": y,
        "kind": "scatter",
        "labels": [],
        "series": [],
        "points": points,
        "unit": "price M EGP vs m²",
        "title": f"Price vs size — {total} matching properties",
        "summary": {"points": len(points), "sampled": len(items),
                    "matching": total},
        "total": total,
        "empty": False,
    }


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _dimension_value(
    dimension: str, location: Mapping[str, Any], row: Mapping[str, Any]
) -> str | None:
    if dimension == "property_type":
        value = row.get("property_type")
        return str(value) if value and value != "all" else None
    value = location.get(dimension)
    return str(value) if value else None


def _weighted(values: list[float], weights: dict[str, int], key: str) -> float:
    weight_list = [max(weights.get(key, 0), 0) for _ in values] or [1] * len(values)
    total_weight = sum(weight_list) or len(values)
    return sum(v * w for v, w in zip(values, weight_list)) / total_weight


def _last_value(data: list[float | None]) -> float | None:
    for value in reversed(data):
        if value is not None:
            return value
    return None


def _where_label(
    matched: Sequence[Mapping[str, Any]], types: list[str] | None
) -> str:
    if matched:
        names = [
            m.get("compound") or m.get("city") or m.get("governorate")
            for m in matched
        ]
        where = " & ".join(n for n in names if n)
    else:
        where = "Egypt"
    kind = "/".join(types) if types else "all types"
    return f"{where} ({kind})"


__all__ = [
    "ALL_COLUMNS",
    "DEFAULT_MONTHS",
    "DIMENSIONS",
    "MEASURES",
    "NUMERIC_COLUMNS",
    "SCATTER_PAGE_SIZE",
    "TOOL_NAME",
    "VALID_PAIRS",
    "clamp_months",
    "default_dimension_for",
    "default_measure_for",
    "run_query",
    "source_for",
]
