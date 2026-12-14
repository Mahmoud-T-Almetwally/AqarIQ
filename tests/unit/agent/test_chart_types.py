"""Tests for the chart tool's type registry and data-query-driven configs
(the rewrite's "multiple chart types, data query + config" contract)."""

from __future__ import annotations

import pytest

from src.agent.state import AgentState
from src.agent.tools.base import ToolContext, ToolError
from src.agent.tools.chart_gen import (
    CHART_TYPES,
    build_chart_config,
    chart_gen,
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

DISTRIBUTION = {
    "kind": "distribution",
    "labels": ["0-1m", "1m-2.5m", "2.5m-5m"],
    "series": [{"label": "Properties", "data": [12.0, 40.0, 18.0]}],
    "unit": "properties",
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
        {"x": 180.0, "y": 3.1},
        {"x": 250.0, "y": 4.8},
    ],
    "unit": "price M EGP vs m²",
}


class TestChartRegistry:
    def test_registry_matches_prompt_vocabulary(self):
        from src.agent.prompts import CHART_TYPES as PROMPT_TYPES

        assert set(CHART_TYPES) == set(PROMPT_TYPES)

    @pytest.mark.parametrize("chart_type", CHART_TYPES)
    def test_every_type_builds(self, chart_type):
        if chart_type == "scatter":
            dataset = SCATTER
        elif chart_type in ("line", "area"):
            dataset = TIMESERIES
        else:
            dataset = DISTRIBUTION
        config = build_chart_config(dataset, {"type": chart_type, "title": "T"})
        assert config["type"] in ("line", "bar", "pie", "doughnut")

    def test_unknown_type_is_tool_error(self):
        with pytest.raises(ToolError, match="Unknown chart type"):
            build_chart_config(DISTRIBUTION, {"type": "histogram"})


class TestBuilders:
    def test_line_config(self):
        config = build_chart_config(TIMESERIES, {"type": "line", "title": "Trend"})
        assert config["type"] == "line"
        assert config["data"]["labels"] == TIMESERIES["labels"]
        assert config["data"]["datasets"][0]["label"] == "New Cairo"
        assert config["data"]["datasets"][0]["fill"] is False

    def test_area_config_fills(self):
        config = build_chart_config(TIMESERIES, {"type": "area"})
        assert config["type"] == "line"
        assert config["data"]["datasets"][0]["fill"] is True

    def test_scatter_uses_line_controller_without_line(self):
        config = build_chart_config(SCATTER, {"type": "scatter"})
        assert config["type"] == "line"  # the frontend's Line mount
        assert config["data"]["datasets"][0]["showLine"] is False
        assert config["data"]["datasets"][0]["data"] == SCATTER["points"]
        assert config["options"]["scales"]["x"]["type"] == "linear"

    def test_scatter_without_points_is_tool_error(self):
        with pytest.raises(ToolError, match="price_vs_size"):
            build_chart_config({"kind": "scatter", "points": []}, {"type": "scatter"})

    def test_bar_config(self):
        config = build_chart_config(DISTRIBUTION, {"type": "bar"})
        assert config["type"] == "bar"
        assert config["options"]["indexAxis"] == "x"

    def test_hbar_flips_axis(self):
        config = build_chart_config(CATEGORICAL, {"type": "hbar"})
        assert config["type"] == "bar"
        assert config["options"]["indexAxis"] == "y"

    def test_pie_config(self):
        config = build_chart_config(CATEGORICAL, {"type": "pie"})
        assert config["type"] == "pie"
        assert config["data"]["labels"] == CATEGORICAL["labels"]
        assert config["data"]["datasets"][0]["data"] == [120.0, 60.0, 30.0]

    def test_doughnut_config(self):
        config = build_chart_config(CATEGORICAL, {"type": "doughnut"})
        assert config["type"] == "doughnut"

    def test_default_type_per_dataset(self):
        assert build_chart_config(TIMESERIES, {})["type"] == "line"
        assert build_chart_config(DISTRIBUTION, {})["type"] == "bar"
        assert build_chart_config(SCATTER, {})["type"] == "line"


class TestChartGenTool:
    async def test_uses_shared_dataset_and_chart_type(self):
        context = ToolContext(
            session_factory=None,
            settings=_settings(),
            shared={"last_dataset": DISTRIBUTION},
        )
        result = await chart_gen(
            context,
            AgentState(session_id="s"),
            {"chart_type": "hbar", "config": {"title": "Prices"}},
        )
        assert result["empty"] is False
        assert result["chart_type"] == "hbar"
        assert result["config"]["options"]["indexAxis"] == "y"
        assert result["title"] == "Prices"

    async def test_empty_when_no_data_and_no_db(self):
        context = ToolContext(session_factory=None, settings=_settings())
        result = await chart_gen(
            context, AgentState(session_id="s"), {}
        )
        assert result["empty"] is True

    async def test_legacy_stats_bridge(self):
        context = ToolContext(
            session_factory=None,
            settings=_settings(),
            shared={
                "last_stats": {
                    "title": "Avg EGP/m² — Egypt (all types)",
                    "series": [
                        {
                            "location": {"compound": "Madinty"},
                            "property_type": "apartment",
                            "points": [
                                {"stat_month": "2026-01", "avg_price_per_m2": 50000},
                                {"stat_month": "2026-02", "avg_price_per_m2": 52000},
                            ],
                        }
                    ],
                }
            },
        )
        result = await chart_gen(context, AgentState(session_id="s"), {})
        assert result["empty"] is False
        assert result["config"]["type"] == "line"
        assert result["config"]["data"]["labels"] == ["2026-01", "2026-02"]

    async def test_unknown_metric_fails_conversationally(self):
        context = ToolContext(
            session_factory=None,
            settings=_settings(),
            shared={"last_dataset": DISTRIBUTION},
        )
        with pytest.raises(ToolError):
            await chart_gen(
                context,
                AgentState(session_id="s"),
                {"config": {"type": "volcano"}},
            )
