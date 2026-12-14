"""Tests for the data-query tool (the rewrite's data queries &
summarization engine feeding charts, reports and synthesis)."""

from __future__ import annotations

import pytest

from src.agent.state import AgentState
from src.agent.tools.base import ToolContext, ToolError
from src.agent.tools.data_query import METRICS, data_query


def _settings():
    from src.core.config import Settings

    return Settings(_env_file=None, environment="test")


class _FakeRepo:
    """Repository fake: one page of matches + stats + facets + counts."""

    def __init__(self, *args, **kwargs):
        pass

    async def search(self, filters):
        return (
            [
                {
                    "id": 1,
                    "property_type": "apartment",
                    "price_egp": "4500000",
                    "size_m2": "120",
                },
                {
                    "id": 2,
                    "property_type": "villa",
                    "price_egp": "12000000",
                    "size_m2": "300",
                },
                {
                    "id": 3,
                    "property_type": "apartment",
                    "price_egp": "900000",
                    "size_m2": "90",
                },
            ],
            3,
        )

    async def count(self, filters):
        return 3

    async def price_stats(self, filters):
        return {
            "min_price": "900000",
            "max_price": "12000000",
            "avg_price": "5800000",
            "avg_price_per_m2": "22500",
        }

    async def facets(self, filters):
        return {
            "property_type": [("apartment", 2), ("villa", 1)],
            "city": [("New Cairo", 2), ("Zayed", 1)],
        }


class _FakeSessionFactory:
    def __call__(self):
        return self

    async def __aenter__(self):
        return _session()

    async def __aexit__(self, *args):
        return False


class _session:
    def __init__(self):
        pass


@pytest.fixture
def repo_env(monkeypatch):
    import src.db.repositories.properties as repo_module

    monkeypatch.setattr(repo_module, "PropertiesRepository", _FakeRepo)


class _FakeStatsTool:
    async def __call__(self, context, state, arguments):
        return {
            "tool": "stats_search",
            "title": "Avg EGP/m² — New Cairo (all types)",
            "months": 12,
            "series": [
                {
                    "location": {"compound": "Madinty"},
                    "property_type": "all",
                    "points": [
                        {"stat_month": "2026-01", "avg_price_per_m2": 50000},
                        {"stat_month": "2026-02", "avg_price_per_m2": 52000},
                    ],
                }
            ],
            "summary": [
                {"location": "Madinty", "points": [
                    {"month": "2026-02", "avg_price_per_m2": 52000}
                ]}
            ],
            "summary_rows": [
                {
                    "location": "Madinty",
                    "property_type": "all",
                    "stat_month": "2026-02",
                    "avg_price_per_m2": 52000,
                    "listing_count": 9,
                }
            ],
        }


@pytest.fixture
def stats_env(monkeypatch):
    import src.agent.tools.stats_search as stats_module

    monkeypatch.setattr(stats_module, "stats_search", _FakeStatsTool())


def _context(session_factory=None) -> ToolContext:
    return ToolContext(
        session_factory=session_factory, settings=_settings()
    )


class TestMetricsVocabulary:
    def test_metrics_registry(self):
        assert "avg_price_per_m2" in METRICS
        assert "price_vs_size" in METRICS

    async def test_unknown_metric_is_tool_error(self, repo_env):
        with pytest.raises(ToolError, match="Unknown data-query metric"):
            await data_query(
                _context(_FakeSessionFactory()),
                AgentState(session_id="s"),
                {"query": {"metric": "vibes"}},
            )

    async def test_string_metric_shorthand(self, stats_env):
        result = await data_query(
            _context(None), AgentState(session_id="s"), {"query": "avg_price_per_m2"}
        )
        assert result["metric"] == "avg_price_per_m2"


class TestStatsMetric:
    async def test_timeseries_dataset_shape(self, stats_env):
        result = await data_query(
            _context(None), AgentState(session_id="s"), {}
        )
        dataset = result["dataset"]
        assert dataset["kind"] == "timeseries"
        assert dataset["labels"] == ["2026-01", "2026-02"]
        assert dataset["series"][0]["label"] == "Madinty"
        assert dataset["series"][0]["data"] == [50.0, 52.0]
        assert result["dataset"] is not None
        # The shared scratch: the chart/report tools read this.
        assert result["summary"]


class TestFilterMetrics:
    async def test_price_stats(self, repo_env):
        result = await data_query(
            _context(_FakeSessionFactory()),
            AgentState(session_id="s"),
            {"query": {"metric": "price_stats"}},
        )
        assert result["metric"] == "price_stats"
        assert result["dataset"]["kind"] == "stats"
        assert result["dataset"]["stats"]["avg_price"] == "5800000"
        assert result["total"] == 3

    async def test_price_bands(self, repo_env):
        result = await data_query(
            _context(_FakeSessionFactory()),
            AgentState(session_id="s"),
            {"query": {"metric": "price_bands"}},
        )
        dataset = result["dataset"]
        assert dataset["kind"] == "distribution"
        bands = dict(zip(dataset["labels"], dataset["series"][0]["data"]))
        assert bands["0-1m"] == 1.0  # 900k
        assert bands["2.5m-5m"] == 1.0  # 4.5m
        assert bands["10m-20m"] == 1.0  # 12m

    async def test_price_vs_size_points(self, repo_env):
        result = await data_query(
            _context(_FakeSessionFactory()),
            AgentState(session_id="s"),
            {"query": {"metric": "price_vs_size"}},
        )
        dataset = result["dataset"]
        assert dataset["kind"] == "scatter"
        assert {"x": 120.0, "y": 4.5} in dataset["points"]
        assert {"x": 300.0, "y": 12.0} in dataset["points"]

    async def test_counts_by_type(self, repo_env):
        result = await data_query(
            _context(_FakeSessionFactory()),
            AgentState(session_id="s"),
            {"query": {"metric": "counts_by_type"}},
        )
        dataset = result["dataset"]
        assert dataset["kind"] == "categorical"
        assert dataset["labels"] == ["apartment", "villa"]
        assert dataset["series"][0]["data"] == [2.0, 1.0]

    async def test_counts_by_location(self, repo_env):
        result = await data_query(
            _context(_FakeSessionFactory()),
            AgentState(session_id="s"),
            {"query": {"metric": "counts_by_location"}},
        )
        assert result["dataset"]["labels"] == ["New Cairo", "Zayed"]


class TestSharedScratch:
    async def test_result_lands_in_shared_last_dataset(self, stats_env):
        context = _context(None)
        await data_query(context, AgentState(session_id="s"), {})
        assert context.shared["last_dataset"]["kind"] == "timeseries"
