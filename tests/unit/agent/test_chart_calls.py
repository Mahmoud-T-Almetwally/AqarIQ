"""Tests for the chart tool's call contract (the rewrite's
``{x, y, type, filters}`` call): the pure Chart.js builders, the
parse/correction matrix, and the tool executing its query
intrinsically."""

from __future__ import annotations

import pytest

from src.agent.state import AgentState, Criteria
from src.agent.tools.base import ToolContext, ToolError
from src.agent.tools.chart_gen import (
    CHART_TYPES,
    build_chart_config,
    chart_gen,
    parse_chart_call,
    resolve_column,
)
def _settings():
    from src.core.config import Settings

    return Settings(_env_file=None, environment="test")


TIMESERIES = {
    "kind": "timeseries",
    "labels": ["2026-01", "2026-02", "2026-03"],
    "series": [
        {"label": "New Cairo", "data": [50.0, 52.0, 51.0]},
        {"label": "Zayed", "data": [44.0, 45.5, 46.0]},
    ],
    "unit": "EGP/m² (thousands)",
}

CATEGORICAL = {
    "kind": "categorical",
    "labels": ["apartment", "villa", "townhouse"],
    "series": [{"label": "Properties", "data": [120.0, 60.0, 30.0]}],
    "unit": "properties",
}

SCATTER = {
    "kind": "scatter",
    "points": [
        {"x": 120.0, "y": 2.4},
        {"x": 300.0, "y": 12.0},
    ],
}


# ---------------------------------------------------------------------------
# Pure builders (unchanged contract, kept from the pre-rewrite suite)
# ---------------------------------------------------------------------------


class TestBuilders:
    def test_line_config_shape(self):
        from src.agent.tools.chart_gen import line_chart_config

        config = line_chart_config(
            "Avg EGP/m²", ["2026-01", "2026-02"],
            [{"label": "New Cairo", "data": [50.0, 52.0]}],
        )
        assert config["type"] == "line"
        assert config["data"]["labels"] == ["2026-01", "2026-02"]
        assert config["data"]["datasets"][0]["label"] == "New Cairo"

    def test_scatter_without_points_is_tool_error(self):
        with pytest.raises(ToolError):
            build_chart_config(
                {"kind": "scatter", "points": []}, {"type": "scatter"}
            )

    def test_unknown_type_is_tool_error(self):
        with pytest.raises(ToolError):
            build_chart_config(TIMESERIES, {"type": "histogram"})

    def test_build_config_from_all_types(self):
        for chart_type in CHART_TYPES:
            dataset = SCATTER if chart_type == "scatter" else TIMESERIES
            config = build_chart_config(dataset, {"type": chart_type})
            assert config["type"] in ("line", "bar", "pie", "doughnut")


# ---------------------------------------------------------------------------
# Column resolution (the fuzzy vocabulary)
# ---------------------------------------------------------------------------


class TestResolveColumn:
    def test_exact_and_alias(self):
        assert resolve_column("compound") == "compound"
        assert resolve_column("city") == "city"
        assert resolve_column("price_per_sqm") == "avg_price_per_m2"
        assert resolve_column("listings") == "count"

    def test_month_time_do_not_resolve(self):
        # Single-snapshot database: no time axis exists.
        assert resolve_column("month") is None
        assert resolve_column("time") is None

    def test_plural_and_case_tolerant(self):
        assert resolve_column("City") == "city"
        assert resolve_column("property types") == "property_type"

    def test_unknown_is_none(self):
        assert resolve_column("vibes") is None
        assert resolve_column(None) is None


# ---------------------------------------------------------------------------
# The parse/correction matrix
# ---------------------------------------------------------------------------


class TestParseChartCall:
    def test_valid_call_passes_untouched(self):
        parsed = parse_chart_call(
            {"x": "compound", "y": "avg_price_per_m2", "type": "hbar",
             "filters": {}}
        )
        assert parsed.ok
        assert parsed.spec.x == "compound"
        assert parsed.spec.y == "avg_price_per_m2"
        assert parsed.spec.chart_type == "hbar"
        assert parsed.corrections == []

    def test_month_trend_call_is_rejected_with_redirect(self):
        parsed = parse_chart_call(
            {"x": "month", "y": "avg_price_per_m2", "type": "line",
             "filters": {}}
        )
        assert not parsed.ok
        assert any("no time axis" in e for e in parsed.errors)

    def test_x_equals_y_is_an_error(self):
        parsed = parse_chart_call(
            {"x": "compound", "y": "compound", "type": "bar", "filters": {}}
        )
        assert not parsed.ok
        assert any("cannot be the same" in e for e in parsed.errors)

    def test_x_equals_y_best_effort_substitutes_default_measure(self):
        spec = parse_chart_call(
            {"x": "city", "y": "city", "type": "bar", "filters": {}}
        ).best_effort()
        assert spec.x == "city"
        # The default measure for a location dimension is the
        # snapshot leaderboard's avg EGP/m².
        assert spec.y == "avg_price_per_m2"

    def test_unknown_columns_are_errors_with_the_vocabulary(self):
        parsed = parse_chart_call(
            {"x": "vibes", "y": "count", "type": "bar", "filters": {}}
        )
        assert not parsed.ok
        assert any("unknown x column" in e for e in parsed.errors)

    def test_unknown_column_best_effort_falls_to_default_pair(self):
        spec = parse_chart_call(
            {"x": "vibes", "y": "feelings", "type": "bar", "filters": {}}
        ).best_effort()
        assert (spec.x, spec.y) == ("compound", "avg_price_per_m2")

    def test_month_call_best_effort_falls_to_snapshot_leaderboard(self):
        spec = parse_chart_call(
            {"x": "month", "y": "avg_price_per_m2", "type": "line",
             "filters": {}}
        ).best_effort()
        assert (spec.x, spec.y) == ("compound", "avg_price_per_m2")

    def test_column_aliases_are_corrected_not_errored(self):
        parsed = parse_chart_call(
            {"x": "compounds", "y": "price_per_sqm", "type": "bar",
             "filters": {}}
        )
        assert parsed.ok
        assert parsed.spec.x == "compound"
        assert parsed.spec.y == "avg_price_per_m2"
        assert any("x:" in c for c in parsed.corrections)

    def test_swapped_axes_are_corrected(self):
        parsed = parse_chart_call(
            {"x": "price_egp", "y": "size_m2", "type": "scatter",
             "filters": {}}
        )
        assert parsed.ok
        assert (parsed.spec.x, parsed.spec.y) == ("size_m2", "price_egp")
        assert any("axes swapped" in c for c in parsed.corrections)

    def test_invalid_pair_is_an_error_listing_valid_pairs(self):
        parsed = parse_chart_call(
            {"x": "finishing", "y": "avg_price_per_m2", "type": "bar",
             "filters": {}}
        )
        assert not parsed.ok
        assert any("no data source" in e for e in parsed.errors)

    def test_invalid_pair_best_effort_keeps_x_defaults_y(self):
        spec = parse_chart_call(
            {"x": "finishing", "y": "avg_price_per_m2", "type": "bar",
             "filters": {}}
        ).best_effort()
        assert spec.x == "finishing"
        assert spec.y == "count"

    def test_unknown_type_is_an_error(self):
        parsed = parse_chart_call(
            {"x": "compound", "y": "avg_price_per_m2", "type": "histogram",
             "filters": {}}
        )
        assert not parsed.ok
        assert any("unknown chart type" in e for e in parsed.errors)

    def test_unknown_type_best_effort_uses_source_default(self):
        spec = parse_chart_call(
            {"x": "compound", "y": "avg_price_per_m2", "type": "histogram",
             "filters": {}}
        ).best_effort()
        assert spec.chart_type == "hbar"

    def test_shape_mismatch_is_corrected_not_errored(self):
        # A pie of a scatter cannot exist: the type is corrected.
        parsed = parse_chart_call(
            {"x": "size_m2", "y": "price_egp", "type": "pie", "filters": {}}
        )
        assert parsed.ok
        assert parsed.spec.chart_type == "scatter"
        assert any("cannot show" in c for c in parsed.corrections)

    def test_scatter_type_over_categorical_is_corrected(self):
        parsed = parse_chart_call(
            {"x": "city", "y": "count", "type": "scatter", "filters": {}}
        )
        assert parsed.ok
        assert parsed.spec.chart_type == "bar"

    def test_filters_errors_ride_along(self):
        parsed = parse_chart_call(
            {"x": "compound", "y": "avg_price_per_m2", "type": "hbar",
             "filters": {"budget": "banana"}}
        )
        assert not parsed.ok
        assert any("EGP amount" in e for e in parsed.errors)

    def test_filters_corrections_ride_along(self):
        parsed = parse_chart_call(
            {"x": "compound", "y": "avg_price_per_m2", "type": "hbar",
             "filters": {"budget": "5M"}}
        )
        assert parsed.ok
        assert parsed.spec.filters.price_max == 5_000_000

    def test_session_criteria_ride_as_the_filter_base(self):
        criteria = Criteria(budget_max_egp=7_000_000, property_types=["villa"])
        parsed = parse_chart_call(
            {"x": "compound", "y": "avg_price_per_m2", "type": "hbar",
             "filters": {}},
            base_criteria=criteria,
        )
        assert parsed.ok
        assert parsed.spec.filters.price_max == 7_000_000
        assert parsed.spec.filters.property_type == ["villa"]

    def test_call_filters_narrow_the_session_base(self):
        criteria = Criteria(budget_max_egp=7_000_000)
        parsed = parse_chart_call(
            {"x": "compound", "y": "avg_price_per_m2", "type": "hbar",
             "filters": {"budget": "3M"}},
            base_criteria=criteria,
        )
        assert parsed.ok
        assert parsed.spec.filters.price_max == 3_000_000  # call overrides

    def test_non_object_call_is_an_error(self):
        parsed = parse_chart_call("draw me a chart")
        assert not parsed.ok
        assert parsed.spec.x == "compound"  # salvageable default exists


# ---------------------------------------------------------------------------
# The tool (query performed intrinsically)
# ---------------------------------------------------------------------------


class _FakeMarketStatsRepo:
    def __init__(self, *args, **kwargs):
        pass

    async def series(self, **kwargs):
        return []

    async def summary(self, **kwargs):
        # The snapshot leaderboard: one row per (location, type).
        return [
            {
                "location": {"governorate": "Cairo", "city": "New Cairo",
                             "compound": "Palm Hills"},
                "property_type": "apartment",
                "avg_price_per_m2": 32000,
                "listing_count": 40,
            },
            {
                "location": {"governorate": "Cairo", "city": "New Cairo",
                             "compound": "Katameya Dunes"},
                "property_type": "villa",
                "avg_price_per_m2": 64000,
                "listing_count": 12,
            },
        ]


class _FakeLocationsRepo:
    def __init__(self, _session=None):
        pass

    async def autocomplete(self, query, *, limit=10):
        return []


class _FakePropsRepo:
    def __init__(self, *args, **kwargs):
        pass

    async def search(self, filters):
        return ([], 0)

    async def count(self, filters):
        return 0

    async def facets(self, filters):
        return {"property_type": [("apartment", 10)]}

    async def price_stats(self, filters):
        return {}


class _FakeSessionFactory:
    def __call__(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


@pytest.fixture
def chart_env(monkeypatch):
    import src.db.repositories.market_stats as ms_module
    import src.db.repositories.properties as props_module
    import src.db.repositories.locations as loc_module

    monkeypatch.setattr(ms_module, "MarketStatsRepository", _FakeMarketStatsRepo)
    monkeypatch.setattr(props_module, "PropertiesRepository", _FakePropsRepo)
    monkeypatch.setattr(loc_module, "LocationsRepository", _FakeLocationsRepo)
    return _FakeSessionFactory()


class TestChartGenTool:
    async def test_call_executes_the_query_intrinsically(self, chart_env):
        context = ToolContext(
            session_factory=chart_env, settings=_settings()
        )
        result = await chart_gen(
            context,
            AgentState(session_id="s"),
            {"x": "compound", "y": "avg_price_per_m2", "type": "hbar",
             "filters": {}},
        )
        assert result["empty"] is False
        assert result["config"]["type"] == "bar"
        assert result["config"]["data"]["labels"] == [
            "Katameya Dunes", "Palm Hills"
        ]
        assert result["x"] == "compound"
        # Weighted avg over the two rows (EGP/m² in thousands).
        assert result["summary"]["by_compound"]["Palm Hills"] == 32.0
        # The leaderboard sorts by weighted avg (Katameya first).
        # The dataset rides the shared scratch for sibling tools.
        assert context.shared["last_dataset"]["kind"] == "categorical"

    async def test_invalid_call_goes_through_the_floor(self, chart_env):
        """Direct registry use: an invalid call still produces a valid
        chart (the best-effort floor), never an error to the client."""
        context = ToolContext(
            session_factory=chart_env, settings=_settings()
        )
        result = await chart_gen(
            context,
            AgentState(session_id="s"),
            {"x": "month", "y": "month", "type": "scatter", "filters": {}},
        )
        assert result["empty"] is False
        # The month call fell to the snapshot leaderboard; a scatter
        # over categorical data was corrected to hbar by the floor.
        assert result["chart_type"] == "hbar"
        assert result["corrections"]  # the fix is on the record

    async def test_no_database_is_empty_not_error(self):
        context = ToolContext(session_factory=None, settings=_settings())
        result = await chart_gen(
            context,
            AgentState(session_id="s"),
            {"x": "compound", "y": "avg_price_per_m2", "type": "hbar",
             "filters": {}},
        )
        assert result["empty"] is True
        assert result["config"] is None
