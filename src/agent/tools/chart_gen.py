"""chart_gen — the Chart.js configuration tool (§4 Layer 2, §6).

Charts are JSON UI data, never server-rendered images (§6 decision
table): the frontend's Chart.js renders interactive Arabic charts
natively. The agent calls this tool with one JSON object per chart —
the tool-call contract of the rewrite:

    .. code-block:: json

        {
          "x": "compound",            // dimension or size_m2
          "y": "avg_price_per_m2",     // measure; cannot equal x
          "type": "hbar",              // from the type registry
          "filters": {"budget": "5M"}  // the browsing/market-stats set
        }

The tool performs its **query intrinsically** (there is no separate
data-query tool anymore): the (x, y) pair names the aggregation and
``filters`` narrows it — parsed and corrected by
:mod:`src.agent.tools.filters`, executed by
:mod:`src.agent.tools.queries` over the same stats-first, Redis-cached
paths the read API uses.

**Validation & correction, in one place** (:func:`parse_chart_call`):

* unknown columns are fuzzy-resolved (aliases, plurals, prefixes);
* ``x == y`` is an error (retry-worthy) — the best-effort floor
  substitutes the default measure for the axis that stays;
* swapped axes (a measure in ``x``, a dimension in ``y``) are swapped;
* invalid pairs are errors whose message lists the valid pairs — the
  error-feedback loop sends them back to the model to fix, and only
  after the retry budget is spent does the floor pick the default
  measure for ``x``;
* unknown or shape-mismatched types are corrected to the source's
  natural type (a pie of a timeseries is not a chart, it is a mistake).

The tool is **callable many times in one turn** (the multi-chart
request): the graph plans up to ``agent_max_charts_per_message`` calls
and executes each through this path; every successful call emits its
own chart block. Call failures after the repair budget are skipped
silently — the client sees the charts that worked, never a raw error
(the graph's error-feedback loop owns that policy).

The config builders stay pure and synchronous — no LLM, no database,
no session: given a dataset they deterministically emit the Chart.js
v4 config the frontend's react-chartjs-2 mount renders (``Bar``,
``Line``, ``Pie``, ``Doughnut``; scatter rides the Line controller).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from collections.abc import Mapping

from src.agent.state import AgentState
from src.agent.tools.base import ToolContext, ToolError, register_tool
from src.agent.tools.filters import parse_filters
from src.agent.tools.queries import (
    ALL_COLUMNS,
    DEFAULT_MONTHS,
    DIMENSIONS,
    MEASURES,
    VALID_PAIRS,
    clamp_months,
    default_measure_for,
    run_query,
    source_for,
)
from src.core.logging import get_logger
from src.db.search import PropertySearchFilters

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

# Column aliases the fuzzy resolver knows (beyond exact/plural forms).
# NOTE: no "month" aliases — the database holds a single stats
# snapshot, so a time axis is not a valid x (see queries.VALID_PAIRS).
_COLUMN_ALIASES: dict[str, str] = {
    # dimensions
    "city": "city", "cities": "city", "city_name": "city",
    "compound": "compound", "compounds": "compound",
    "compound_name": "compound",
    "governorate": "governorate", "governorates": "governorate",
    "gov": "governorate",
    "property_type": "property_type", "property_types": "property_type",
    "type": "property_type", "types": "property_type",
    "unit_type": "property_type", "kind": "property_type",
    "price_band": "price_band", "bands": "price_band",
    "band": "price_band", "price_range": "price_band",
    "price_bucket": "price_band", "budget_band": "price_band",
    "delivery_year": "delivery_year", "year": "delivery_year",
    "delivery": "delivery_year", "handover": "delivery_year",
    "finishing": "finishing", "finish": "finishing",
    # measures
    "avg_price_per_m2": "avg_price_per_m2", "price_per_m2": "avg_price_per_m2",
    "avg_price": "avg_price_per_m2", "ppsm": "avg_price_per_m2",
    "price_per_sqm": "avg_price_per_m2", "meter_price": "avg_price_per_m2",
    "sqm_price": "avg_price_per_m2", "average_price_per_m2": "avg_price_per_m2",
    "count": "count", "counts": "count", "total": "count",
    "listings": "count", "listing_count": "count",
    "num_properties": "count", "number": "count", "quantity": "count",
    "supply": "count",
    "price_egp": "price_egp", "price": "price_egp",
    "total_price": "price_egp", "ask_price": "price_egp",
    "prices": "price_egp",
    # numeric
    "size_m2": "size_m2", "size": "size_m2", "sqm": "size_m2",
    "m2": "size_m2", "meters": "size_m2", "space": "size_m2",
    "area_in_m2": "size_m2",
}


# ---------------------------------------------------------------------------
# The call spec (validated) and its parse result
# ---------------------------------------------------------------------------


@dataclass
class ChartCallSpec:
    """One validated chart call — what the tool executes."""

    x: str
    y: str
    chart_type: str
    filters: PropertySearchFilters
    months: int = DEFAULT_MONTHS
    title: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "x": self.x,
            "y": self.y,
            "type": self.chart_type,
            "filters": self.filters.model_dump(
                mode="json", exclude_defaults=True
            ),
            "months": self.months,
            "title": self.title,
        }


@dataclass
class ChartCallParseResult:
    """parse_chart_call's answer: the spec (always constructed, from
    whatever parsed), the errors to feed back to the model, and the
    corrections already applied.

    ``spec`` carries the *salvageable* parse — defaults substituted
    for whatever failed — so :meth:`best_effort` can work from it.
    Callers gate execution on :attr:`ok` (no errors), not on ``spec``
    being present."""

    spec: ChartCallSpec
    corrections: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def best_effort(self) -> ChartCallSpec:
        """The final fallback after the repair budget is spent: keep
        what is salvageable and substitute the defaults for what is
        not, so the user gets *a* chart rather than an error message.
        Every substitution is recorded on ``corrections`` (the caller
        surfaces the fixes in telemetry, never to the client)."""
        x, y = _salvage_pair(self.spec)
        source = source_for(x, y) or "stats_summary"
        chart_type = self.spec.chart_type
        if chart_type not in CHART_TYPES or not _type_fits(chart_type, source):
            fixed = default_type_for_source(source)
            self.corrections.append(
                f"type: {chart_type!r} does not fit the {source} data; "
                f"using {fixed!r}"
            )
            chart_type = fixed
        if self.errors:
            self.corrections.append(
                f"resolved {len(self.errors)} validation error(s) with "
                "defaults (x/y/type/substituted as noted)"
            )
            logger.info(
                "chart.call_best_effort",
                x=x,
                y=y,
                type=chart_type,
                resolved=len(self.errors),
            )
            self.errors = []  # the floor resolved them
        return ChartCallSpec(
            x=x,
            y=y,
            chart_type=chart_type,
            filters=self.spec.filters,
            months=self.spec.months,
            title=self.spec.title,
        )


def resolve_column(name: Any) -> str | None:
    """One column mention → a canonical column name (fuzzy, tolerant)."""
    if not isinstance(name, str) or not name.strip():
        return None
    token = name.strip().lower().replace("-", "_").replace(" ", "_")
    if token in _COLUMN_ALIASES:
        return _COLUMN_ALIASES[token]
    if token in ALL_COLUMNS:
        return token
    # plural of a canonical column ("months" already aliased; covers
    # future columns): strip a trailing s and retry.
    if token.endswith("s") and token[:-1] in ALL_COLUMNS:
        return token[:-1]
    # prefix match — "avg_p" → avg_price_per_m2; ambiguous prefixes
    # resolve only when exactly one column starts with them.
    starts = [c for c in ALL_COLUMNS if c.startswith(token)]
    if len(starts) == 1:
        return starts[0]
    return None


def _is_time_axis_mention(raw: Any) -> bool:
    """Whether an unresolvable x names the (removed) time axis — the
    single-snapshot database has no month/time dimension, so those
    mentions get the redirecting error message instead of the generic
    unknown-column one."""
    if not isinstance(raw, str):
        return False
    token = raw.strip().lower().replace("-", "_").replace(" ", "_")
    return token in (
        "month", "months", "time", "date", "period", "timeline",
        "quarter", "quarters", "year_month", "stat_month",
    )


def default_type_for_source(source: str) -> str:
    """The natural chart type for a data source (the shape's default)."""
    if source == "stats_series":
        return "line"
    if source == "scatter":
        return "scatter"
    if source == "stats_summary":
        return "hbar"
    return "bar"


def _type_fits(chart_type: str, source: str) -> bool:
    """Whether a chart type can represent the source's shape."""
    if source == "scatter":
        return chart_type == "scatter"
    if source == "stats_series":
        return chart_type in ("line", "area", "bar", "hbar")
    return chart_type in ("bar", "hbar", "pie", "doughnut", "line", "area")


def parse_chart_call(
    raw: Any,
    *,
    base_criteria: Any = None,
) -> ChartCallParseResult:
    """Validate + correct one model-authored chart call.

    Errors are messages the error-feedback loop sends back to the
    model (retry-worthy problems: unknown columns, x == y, invalid
    pairs, unknown types). Corrections are fixes already applied —
    they ride along for logging/telemetry, never to the client.
    """
    if not isinstance(raw, Mapping):
        return ChartCallParseResult(
            spec=_default_spec(),
            errors=[
                "the chart call must be a JSON object with x, y, type "
                "and filters"
            ],
        )
    corrections: list[str] = []
    errors: list[str] = []

    # -- columns -----------------------------------------------------------
    raw_x = raw.get("x")
    raw_y = raw.get("y")
    x = resolve_column(raw_x)
    y = resolve_column(raw_y)
    if x is None:
        if _is_time_axis_mention(raw_x):
            errors.append(
                "there is no time axis to chart (the database holds a "
                "single stats snapshot); use a snapshot dimension "
                "instead — e.g. x=compound, y=avg_price_per_m2"
            )
        elif raw_x is not None:
            errors.append(
                f"unknown x column {raw_x!r}; valid: "
                f"{', '.join(DIMENSIONS + ('size_m2',))}"
            )
    if y is None:
        if raw_y is not None:
            errors.append(
                f"unknown y column {raw_y!r}; valid: {', '.join(MEASURES)}"
            )
    if x is not None and raw_x != x:
        corrections.append(f"x: {raw_x!r} → {x!r}")
    if y is not None and raw_y != y:
        corrections.append(f"y: {raw_y!r} → {y!r}")

    # swapped axes: a measure in x and a dimension in y is the classic
    # transposition — swap it, note it.
    if (
        x is not None and y is not None
        and x in MEASURES and y not in MEASURES
    ):
        x, y = y, x
        corrections.append(f"axes swapped (measures belong in y): x={x}, y={y}")

    # x == y — never a chart; retry-worthy, floor substitutes y. The
    # error states its own fix (the default measure for this x), so a
    # model reading only the errors can repair the call without any
    # other vocabulary.
    if x is not None and x == y:
        fallback_measure = default_measure_for(x)
        errors.append(
            f"y cannot be the same as x (both {x!r}); pick a measure for y "
            f"(e.g. {fallback_measure!r})"
        )
        y = None

    # the pair must name a real query
    if x is not None and y is not None and (x, y) not in VALID_PAIRS:
        if x == "month":
            # The single-snapshot database has no time axis: redirect the
            # classic trend call to the snapshot leaderboard so the error
            # itself teaches the fix (a month axis has no valid pair).
            errors.append(
                "there is no time axis to chart (the database holds a "
                "single stats snapshot); use a snapshot dimension "
                "instead — e.g. (compound, avg_price_per_m2)"
            )
        else:
            errors.append(
                f"the (x={x!r}, y={y!r}) pair has no data source; valid pairs: "
                + ", ".join(f"({a}, {b})" for a, b in VALID_PAIRS)
            )
        y = None  # the floor picks the default measure for x

    # -- type ---------------------------------------------------------------
    raw_type = raw.get("type")
    chart_type: str | None = None
    if raw_type is not None:
        token = str(raw_type).strip().lower()
        if token in CHART_TYPES:
            chart_type = token
        else:
            errors.append(
                f"unknown chart type {raw_type!r}; valid: "
                f"{', '.join(CHART_TYPES)}"
            )
    if chart_type is not None and x is not None and y is not None:
        source = source_for(x, y)
        if source and not _type_fits(chart_type, source):
            fixed = default_type_for_source(source)
            corrections.append(
                f"type: {chart_type!r} cannot show {source} data; "
                f"using {fixed!r}"
            )
            chart_type = fixed

    # -- filters ------------------------------------------------------------
    filters_result = parse_filters(raw.get("filters"), base=base_criteria)
    corrections.extend(filters_result.corrections)
    errors.extend(filters_result.errors)

    months = clamp_months(raw.get("months"))
    title = str(raw.get("title")) if raw.get("title") else None

    # The spec always exists — defaults stand in for whatever failed —
    # so best_effort() has the salvageable parts. Callers gate on
    # ``.ok`` (no errors) before executing.
    x_floor = x if x is not None else "compound"
    if x_floor == "month":
        # A time axis has no valid pair (single-snapshot database) —
        # the floor lands on the snapshot leaderboard.
        x_floor = "compound"
    y_floor = y
    if y_floor is None or (x_floor, y_floor) not in VALID_PAIRS:
        y_floor = default_measure_for(x_floor) or "avg_price_per_m2"
    source = source_for(x_floor, y_floor) or "stats_summary"
    if chart_type is None:
        chart_type = default_type_for_source(source)
    return ChartCallParseResult(
        spec=ChartCallSpec(
            x=x_floor,
            y=y_floor,
            chart_type=chart_type,
            filters=filters_result.filters or PropertySearchFilters(),
            months=months,
            title=title,
        ),
        corrections=corrections,
        errors=errors,
    )


def _default_spec() -> ChartCallSpec:
    """The canonical snapshot leaderboard — the floor every unparseable
    call falls to (a time axis is not available: single snapshot)."""
    return ChartCallSpec(
        x="compound",
        y="avg_price_per_m2",
        chart_type="hbar",
        filters=PropertySearchFilters(),
    )


def _salvage_pair(spec: ChartCallSpec) -> tuple[str, str]:
    """Pick the (x, y) the best-effort floor falls back to."""
    x = spec.x if spec.x in DIMENSIONS + ("size_m2",) else "compound"
    y = spec.y
    if (x, y) not in VALID_PAIRS or x == y:
        y = default_measure_for(x) or "avg_price_per_m2"
    return x, y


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
            return _empty_result(f"no_data_for_{chart_type}", title)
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
                "A scatter chart needs x/y points; use the "
                "(size_m2, price_egp) pair.",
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


# ---------------------------------------------------------------------------
# The tool
# ---------------------------------------------------------------------------


@register_tool(TOOL_NAME)
async def chart_gen(
    context: ToolContext, state: AgentState, arguments: Mapping[str, Any]
) -> dict[str, Any]:
    """Build one Chart.js config from an (x, y, type, filters) call,
    performing the data query intrinsically.

    ``arguments`` is the call object — either the graph's repaired spec
    or a raw model-authored call (the same shape); both go through the
    same parse/correct floor here, so direct registry use is as safe as
    the planned path.
    """
    parsed_result = parse_chart_call(arguments, base_criteria=state.criteria)
    if parsed_result.ok:
        spec = parsed_result.spec
    else:
        # The graph's repair loop already ran; this is the last floor.
        spec = parsed_result.best_effort()

    dataset = await run_query(context, state, {
        "x": spec.x,
        "y": spec.y,
        "filters": spec.filters,
        "months": spec.months,
    })
    if dataset.get("empty"):
        return _empty_result(
            dataset.get("reason") or "no_data_available",
            title=spec.title,
        )

    config = build_chart_config(
        dataset,
        {
            "type": spec.chart_type,
            "title": spec.title or dataset.get("title"),
            "x_label": _axis_label(spec.x),
            "y_label": _axis_label(spec.y),
        },
        fallback_title=str(dataset.get("title") or "Chart"),
    )
    result = {
        "tool": TOOL_NAME,
        "title": config["options"]["plugins"]["title"]["text"],
        "config": config,
        "empty": False,
        "chart_type": spec.chart_type,
        "x": spec.x,
        "y": spec.y,
        "dataset_kind": dataset.get("kind"),
        "source": dataset.get("source"),
        "summary": dataset.get("summary") or {},
        "corrections": parsed_result.corrections,
    }
    context.shared["last_chart"] = result
    context.shared["last_dataset"] = {
        "kind": dataset.get("kind"),
        "labels": dataset.get("labels") or [],
        "series": dataset.get("series") or [],
        "points": dataset.get("points") or [],
        "unit": dataset.get("unit"),
    }
    context.shared["last_dataset_title"] = result["title"]
    return result


def _axis_label(column: str) -> str | None:
    """Human axis label for a column (Chart.js axis titles)."""
    labels = {
        "avg_price_per_m2": _PER_M2_AXIS_LABEL,
        "count": "Properties",
        "price_egp": "Price (M EGP)",
        "size_m2": "Size (m²)",
    }
    return labels.get(column, column.replace("_", " ").title())


__all__ = [
    "CHART_TYPES",
    "TOOL_NAME",
    "ChartCallParseResult",
    "ChartCallSpec",
    "bar_chart_config",
    "build_chart_config",
    "chart_gen",
    "default_type_for_source",
    "line_chart_config",
    "parse_chart_call",
    "pie_chart_config",
    "resolve_column",
    "scatter_chart_config",
]
