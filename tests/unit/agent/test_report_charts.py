"""Tests for the report tool's within-the-file artifacts: markers →
```chart fences / tables, the data appendix, and the chart blocks the
graph streams alongside the report block."""

from __future__ import annotations

import json


from src.agent.tools.report_gen import (
    assemble_report_markdown,
    build_report_charts,
    build_report_tables,
    chart_fence,
)

DATA = {
    "stats": {
        "title": "Avg EGP/m² — New Cairo (all types)",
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
    },
    "price_stats": {
        "min_price": "900000",
        "max_price": "12000000",
        "avg_price_per_m2": "22500",
    },
    "bands": {"0-1m": 3, "2.5m-5m": 5, "5m-10m": 2},
    "total": 42,
}


class TestChartFence:
    def test_fence_is_self_contained_json(self):
        fence = chart_fence("Trend", {"type": "line", "data": {}})
        assert fence.startswith("```chart\n")
        assert fence.endswith("\n```")
        payload = json.loads(fence[len("```chart\n") : -len("\n```")])
        assert payload["title"] == "Trend"
        assert payload["config"]["type"] == "line"


class TestBuildArtifacts:
    def test_trend_and_bands_charts(self):
        charts = build_report_charts(DATA)
        assert set(charts) == {"trend", "bands"}
        assert charts["trend"]["config"]["type"] == "line"
        assert charts["trend"]["config"]["data"]["labels"] == [
            "2026-01",
            "2026-02",
        ]
        assert charts["bands"]["config"]["type"] == "bar"

    def test_no_charts_without_data(self):
        assert build_report_charts({"stats": None, "bands": None}) == {}

    def test_tables_from_price_stats_and_summary(self):
        tables = build_report_tables(DATA)
        assert "price_stats" in tables
        assert "| min_price | 900000 |" in tables["price_stats"]
        assert "summary" in tables
        assert "Madinty" in tables["summary"]


class TestAssembleReport:
    def test_markers_replaced_with_real_artifacts(self):
        charts = build_report_charts(DATA)
        tables = build_report_tables(DATA)
        markdown = (
            "# Report\n\n## Price analysis\n\n{{chart:trend}}\n\n"
            "{{table:price_stats}}\n\n## Takeaways\n\nDone."
        )
        assembled = assemble_report_markdown(markdown, charts, tables)
        assert "{{chart:trend}}" not in assembled
        assert "```chart" in assembled
        assert "| min_price | 900000 |" in assembled
        # trend placed by the writer; bands (unused) appended once —
        # and the placed chart is not duplicated into the appendix.
        assert assembled.count("```chart") == 2
        assert assembled.count('"title":"Avg EGP/m² — New Cairo (all types)"') == 1

    def test_unused_artifacts_land_in_appendix(self):
        charts = build_report_charts(DATA)
        tables = build_report_tables(DATA)
        markdown = "# Report\n\nJust prose, no markers.\n"
        assembled = assemble_report_markdown(markdown, charts, tables)
        assert "## Data appendix" in assembled
        assert assembled.count("```chart") == 2  # both charts appended
        assert "| min_price | 900000 |" in assembled

    def test_hallucinated_markers_are_stripped(self):
        charts = build_report_charts(DATA)
        assembled = assemble_report_markdown(
            "# R\n\n{{chart:volcano}}\n\n{{table:mystery}}\n",
            charts,
            {},
        )
        assert "{{" not in assembled
        assert "volcano" not in assembled

    def test_marker_whitespace_tolerated(self):
        assembled = assemble_report_markdown(
            "# R\n\n{{ chart:trend }}\n",
            build_report_charts(DATA),
            {},
        )
        assert "```chart" in assembled
