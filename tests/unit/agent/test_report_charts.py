"""Tests for the report tool's within-the-file artifacts: markers →
```chart fences / tables, the data appendix, and the chart blocks the
graph streams alongside the report block (the gather shapes are the
query engine's dataset dicts — the report performs its queries
intrinsically)."""

from __future__ import annotations

import json


from src.agent.tools.report_gen import (
    assemble_report_markdown,
    build_report_charts,
    build_report_tables,
    chart_fence,
)

DATA = {
    # The compound × avg_price_per_m2 dataset (queries.run_query shape —
    # the snapshot leaderboard; no time axis exists).
    "areas": {
        "kind": "categorical",
        "title": "Avg EGP/m² by compound — New Cairo (all types)",
        "labels": ["Palm Hills", "Katameya Dunes"],
        "series": [
            {"label": "Avg EGP/m² — New Cairo (all types)",
             "data": [50.0, 52.0]},
        ],
        "unit": "EGP/m² (thousands)",
        "summary": {"by_compound": {"Palm Hills": 50.0,
                                    "Katameya Dunes": 52.0}},
    },
    # The price_band × count dataset.
    "bands": {
        "kind": "categorical",
        "labels": ["0-1m", "2.5m-5m", "5m-10m"],
        "series": [{"label": "Properties", "data": [3.0, 5.0, 2.0]}],
        "unit": "properties",
        "summary": {"by_price_band": {"0-1m": 3.0, "2.5m-5m": 5.0,
                                      "5m-10m": 2.0}},
    },
    "price_stats": {
        "min_price": "900000",
        "max_price": "12000000",
        "avg_price_per_m2": "22500",
    },
    "total": 42,
    "filters": {},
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
    def test_areas_and_bands_charts(self):
        charts = build_report_charts(DATA)
        assert set(charts) == {"areas", "bands"}
        # The leaderboard renders as a horizontal bar.
        assert charts["areas"]["config"]["type"] == "bar"
        assert charts["areas"]["config"]["options"]["indexAxis"] == "y"
        assert charts["areas"]["config"]["data"]["labels"] == [
            "Palm Hills", "Katameya Dunes",
        ]
        assert charts["bands"]["config"]["type"] == "bar"
        assert charts["bands"]["config"]["data"]["labels"] == [
            "0-1m", "2.5m-5m", "5m-10m",
        ]

    def test_no_charts_without_data(self):
        assert build_report_charts({"areas": None, "bands": None}) == {}

    def test_empty_datasets_produce_no_charts(self):
        assert build_report_charts(
            {"areas": {"empty": True}, "bands": {"empty": True}}
        ) == {}

    def test_tables_from_price_stats_and_bands(self):
        tables = build_report_tables(DATA)
        assert "price_stats" in tables
        assert "| min_price | 900000 |" in tables["price_stats"]
        # The summary table is the price distribution (bands summary).
        assert "summary" in tables
        assert "0-1m" in tables["summary"]
        assert "2.5m-5m" in tables["summary"]


class TestAssembleReport:
    def test_markers_replaced_with_real_artifacts(self):
        charts = build_report_charts(DATA)
        tables = build_report_tables(DATA)
        markdown = (
            "# Report\n\n## Price analysis\n\n{{chart:areas}}\n\n"
            "{{table:price_stats}}\n\n## Takeaways\n\nDone."
        )
        assembled = assemble_report_markdown(markdown, charts, tables)
        assert "{{chart:areas}}" not in assembled
        assert "```chart" in assembled
        assert "| min_price | 900000 |" in assembled
        # areas placed by the writer; bands (unused) appended once —
        # and the placed chart is not duplicated into the appendix.
        assert assembled.count("```chart") == 2
        assert assembled.count(
            '"title":"Avg EGP/m² by compound — New Cairo (all types)"'
        ) == 1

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
            "# R\n\n{{ chart:areas }}\n",
            build_report_charts(DATA),
            {},
        )
        assert "```chart" in assembled
