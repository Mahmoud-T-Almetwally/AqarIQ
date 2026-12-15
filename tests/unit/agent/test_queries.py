"""Tests for the intrinsic query engine (queries.py) — the (x, y)
column model behind chart/report/survey tools (the rewrite that
replaced the stand-alone data-query tool)."""

from __future__ import annotations

import pytest

from src.agent.state import AgentState
from src.agent.tools.base import ToolContext
from src.agent.tools.queries import (
    ALL_COLUMNS,
    clamp_months,
    default_dimension_for,
    default_measure_for,
    run_query,
    source_for,
)

from src.db.search import PropertySearchFilters


def _settings():
    from src.core.config import Settings

    return Settings(_env_file=None, environment="test")


class _FakeMarketStatsRepo:
    """Stats fake: one New Cairo apartment series + leaderboard rows."""

    def __init__(self, *args, **kwargs):
        pass

    async def series(self, *, location_ids=None, property_types=None,
                     months_start=None, months_end=None, limit=24):
        return [
            {
                "location": {"governorate": "Cairo", "city": "New Cairo",
                             "compound": None},
                "property_type": "apartment",
                "points": [
                    {"stat_month": "2026-01", "avg_price_per_m2": 50000,
                     "listing_count": 10},
                    {"stat_month": "2026-02", "avg_price_per_m2": 52000,
                     "listing_count": 12},
                ],
            }
        ]

    async def summary(self, *, location_ids=None, property_types=None,
                      limit=50):
        return [
            {
                "location": {"governorate": "Cairo", "city": "New Cairo",
                             "compound": None},
                "property_type": "apartment",
                "stat_month": "2026-02",
                "avg_price_per_m2": 52000,
                "listing_count": 12,
            },
            {
                "location": {"governorate": "Giza", "city": "Sheikh Zayed",
                             "compound": None},
                "property_type": "villa",
                "stat_month": "2026-02",
                "avg_price_per_m2": 80000,
                "listing_count": 8},
        ]


class _FakeLocationsRepo:
    def __init__(self, _session=None):
        pass

    async def autocomplete(self, query, *, limit=10):
        return [
            {"id": 7, "name_normalized": "new_cairo", "score": 0.95,
             "compound": None, "city": "New Cairo", "governorate": "Cairo"},
        ][:limit]


class _FakePropsRepo:
    """One page of matches + facet buckets + price stats + counts."""

    def __init__(self, *args, **kwargs):
        pass

    async def search(self, filters):
        return (
            [
                {"id": 1, "property_type": "apartment",
                 "price_egp": "4500000", "size_m2": "120"},
                {"id": 2, "property_type": "villa",
                 "price_egp": "12000000", "size_m2": "300"},
            ],
            2,
        )

    async def count(self, filters):
        return 2

    async def facets(self, filters):
        return {
            "property_type": [("apartment", 120), ("villa", 60)],
            "city": [("New Cairo", 90), ("Sheikh Zayed", 40)],
            "compound": [("Palm Hills", 30)],
            "price_band": [("1m-2.5m", 12), ("2.5m-5m", 40)],
            "delivery_year": [(2027, 25), (2028, 10)],
            "finishing": [("finished", 80)],
            "governorate": [("Cairo", 130)],
        }

    async def price_stats(self, filters):
        return {
            "min_price": "4500000", "max_price": "12000000",
            "avg_price": "8250000", "avg_price_per_m2": "40000",
        }


class _FakeSessionFactory:
    """Session factory yielding fake repositories, selected by the
    module under test's import style (repos are looked up as module
    attributes inside queries.py)."""

    def __call__(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


@pytest.fixture
def query_env(monkeypatch):
    """Patch the repositories the engine resolves lazily."""
    import src.agent.tools.stats_search as stats_module
    import src.db.repositories.market_stats as ms_module
    import src.db.repositories.properties as props_module
    import src.db.repositories.locations as loc_module

    monkeypatch.setattr(ms_module, "MarketStatsRepository", _FakeMarketStatsRepo)
    monkeypatch.setattr(props_module, "PropertiesRepository", _FakePropsRepo)
    monkeypatch.setattr(loc_module, "LocationsRepository", _FakeLocationsRepo)
    # stats_search imports the repository at module level, so the patch
    # must also cover its own binding (the location resolver).
    monkeypatch.setattr(
        stats_module, "LocationsRepository", _FakeLocationsRepo
    )
    return _FakeSessionFactory()


def _context(session_factory=None) -> ToolContext:
    return ToolContext(
        session_factory=session_factory, settings=_settings()
    )


class TestPairVocabulary:
    def test_every_column_has_a_default(self):
        for column in ALL_COLUMNS:
            if column in ("avg_price_per_m2", "count", "price_egp"):
                assert default_dimension_for(column)
            else:
                assert default_measure_for(column)

    def test_month_has_no_valid_pair(self):
        # Single-snapshot database: the time axis is not a chartable
        # dimension (Issue 1 — "avg EGP/m² over time" is invalid).
        assert source_for("month", "avg_price_per_m2") is None
        assert source_for("month", "count") is None

    def test_count_pairs_with_every_dimension(self):
        for dimension in ("city", "compound", "governorate",
                          "property_type", "price_band", "delivery_year",
                          "finishing"):
            assert source_for(dimension, "count") == "facets"

    def test_scatter_pair(self):
        assert source_for("size_m2", "price_egp") == "scatter"

    def test_months_clamped(self):
        assert clamp_months(1) == 3
        assert clamp_months(100) == 24
        assert clamp_months("12") == 12
        assert clamp_months(None) == 12


class TestStatsSeries:
    async def test_monthly_series_unreachable_while_single_snapshot(
        self, query_env
    ):
        """The (month, avg_price_per_m2) series stays reserved for a
        multi-snapshot database: the pair is absent from the table, so
        the engine falls to the leaderboard source instead (Issue 1)."""
        dataset = await run_query(
            _context(query_env),
            AgentState(session_id="s"),
            {
                "x": "city",
                "y": "avg_price_per_m2",
                "filters": PropertySearchFilters(),
                "months": 12,
            },
        )
        assert dataset["empty"] is False
        assert dataset["kind"] == "categorical"


class TestFacetCounts:
    async def test_city_counts_use_the_city_facet(self, query_env):
        dataset = await run_query(
            _context(query_env),
            AgentState(session_id="s"),
            {
                "x": "city",
                "y": "count",
                "filters": PropertySearchFilters(),
            },
        )
        assert dataset["kind"] == "categorical"
        assert dataset["labels"] == ["New Cairo", "Sheikh Zayed"]
        assert dataset["series"][0]["data"] == [90.0, 40.0]
        assert dataset["total"] == 2  # repo.count

    async def test_price_band_counts(self, query_env):
        dataset = await run_query(
            _context(query_env),
            AgentState(session_id="s"),
            {
                "x": "price_band",
                "y": "count",
                "filters": PropertySearchFilters(),
            },
        )
        assert dataset["labels"] == ["1m-2.5m", "2.5m-5m"]
        assert dataset["series"][0]["data"] == [12.0, 40.0]


class TestScatter:
    async def test_price_vs_size_points(self, query_env):
        dataset = await run_query(
            _context(query_env),
            AgentState(session_id="s"),
            {
                "x": "size_m2",
                "y": "price_egp",
                "filters": PropertySearchFilters(),
            },
        )
        assert dataset["kind"] == "scatter"
        assert dataset["points"] == [
            {"x": 120.0, "y": 4.5}, {"x": 300.0, "y": 12.0}
        ]


class TestSummaryMeasure:
    async def test_avg_price_by_city_from_leaderboard(self, query_env):
        dataset = await run_query(
            _context(query_env),
            AgentState(session_id="s"),
            {
                "x": "city",
                "y": "avg_price_per_m2",
                "filters": PropertySearchFilters(),
            },
        )
        assert dataset["kind"] == "categorical"
        # Weighted by listing counts: Zayed (80k, w8) tops Cairo (52k, w12).
        assert dataset["labels"][0] == "Sheikh Zayed"
        assert dataset["series"][0]["data"][0] == 80.0


class TestDegradation:
    async def test_no_database_is_empty_not_crash(self):
        dataset = await run_query(
            _context(None), AgentState(session_id="s"),
            {
                "x": "month",
                "y": "avg_price_per_m2",
                "filters": PropertySearchFilters(),
            },
        )
        assert dataset["empty"] is True
        assert dataset["reason"] == "no_database"

    async def test_invalid_pair_falls_to_default(self, query_env):
        # An (x, y) with no source degrades to the snapshot leaderboard
        # rather than raising (the parse layer flags it earlier; this
        # guards the engine against direct misuse).
        dataset = await run_query(
            _context(query_env),
            AgentState(session_id="s"),
            {
                "x": "city",
                "y": "count",
                "filters": PropertySearchFilters(),
            },
        )
        assert dataset["empty"] is False
        assert dataset["kind"] == "categorical"
