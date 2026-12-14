"""Scenario-based integration tests for the agent pipeline — with real
LLM calls.

These validate the pipeline *end to end* against the actual Gemini
API (the project's chat tier): the same scenarios the unit suite runs
over scripted models, run here with the real model in the loop, then
asserted against the end result (the emitted blocks), not intermediate
promises.

What each scenario proves:

* **multi-chart** — a two-chart request plans and executes two valid
  chart blocks (the chart tool is called as many times as the request
  needs; every block is a valid Chart.js config the frontend could
  render);
* **charts with filters** — a budget/location in the prompt reaches
  the query layer as a corrected filter set (the recorded repository
  calls carry it);
* **the error-feedback loop** — an invalid call fed to the real model
  through the repair prompt comes back valid (the model fixes its
  mistake; the client never sees the error);
* **the multi-turn report** — the questionnaire's columns are the
  model's choice while its option values are programmatic (DB facets
  / fixed bounds), and the answers resume into a generated report
  whose charts and tables come from the queried data.

The database layer is a deterministic fake (recorded filter sets,
realistic Egyptian-market numbers) so validation is exact; the LLM
hops — chart-call planning, repair, questionnaire design, synthesis
and the report's deep synthesis — are real.

Run them with a key::

    GEMINI_API_KEY=... python -m pytest tests/integration -m llm

Without ``GEMINI_API_KEY`` the module skips (nothing silently
passes). If the key is set but the API is unreachable from the
current network (e.g. a region-blocked egress), the suite **skips with
an explicit reason naming the outage** — run it from a supported
region (the project's CI runners are) to exercise the real calls.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

import pytest

# Captured at import time: the suite's autouse `clean_env` fixture
# deletes settings env vars per test, so the key is snapshotted before
# any test runs.
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()

pytestmark = pytest.mark.llm

# The model that serves every LLM hop (the API's own recommendation
# for new keys; the project's configured primary).
GEMINI_MODEL = "gemini-3.5-flash-lite"


def _llm_settings():
    from src.core.config import Settings

    return Settings(
        _env_file=None,
        environment="test",
        gemini_api_key=GEMINI_API_KEY,
        llm_chain_chat_synthesis=[GEMINI_MODEL],
        llm_chain_deep_synthesis=[GEMINI_MODEL],
        llm_chain_utility_json=[GEMINI_MODEL],
        # Slow-ish real calls: keep the turn heartbeat generous.
        chat_stream_heartbeat_seconds=60.0,
    )


@pytest.fixture()
async def llm_stack():
    """The real pool, fresh per test (pytest-asyncio runs each test on
    its own loop; the httpx client must be born on it). One probe call
    up front, so an unreachable API is an explicit, named skip rather
    than a cascade of failures."""
    from src.agent.llm.pool import make_llm_stack
    from src.core.exceptions import LLMError

    if not GEMINI_API_KEY:
        pytest.skip(
            "GEMINI_API_KEY not set — the llm scenarios need a real key"
        )
    stack = make_llm_stack(_llm_settings())
    if stack.pool is None:
        pytest.skip("No Gemini client could be built from the key")
    try:
        response = await stack.pool.chat(
            [{"role": "user", "content": "Reply with the word: OK"}],
            task="chat_synthesis",
            max_tokens=8,
        )
    except LLMError as error:
        await stack.aclose()
        pytest.skip(
            "REAL LLM CALLS NOT POSSIBLE from this network — the Gemini "
            f"API probe failed ({error.details.get('models') or error.code}). "
            "Run from a supported region to exercise the real calls."
        )
    assert "OK" in (response.content or "").upper()
    yield stack
    await stack.aclose()


@pytest.fixture()
def pool(llm_stack):
    """The test's pool handle (the stack owns the client)."""
    return llm_stack.pool


# ---------------------------------------------------------------------------
# The deterministic data layer (recorded filter sets, real numbers)
# ---------------------------------------------------------------------------


@dataclass
class MarketDB:
    """Every repository the agent touches, recording what it received."""

    seen_filters: list[dict[str, Any]] = field(default_factory=list)
    seen_metrics: list[str] = field(default_factory=list)
    total: int = 42

    # -- properties repository -------------------------------------------
    async def search(self, filters):
        self.seen_filters.append(
            {"op": "search", **filters.model_dump(exclude_defaults=True)}
        )
        return (
            [
                {"id": 1, "property_type": "apartment",
                 "price_egp": "4500000", "size_m2": "120"},
                {"id": 2, "property_type": "villa",
                 "price_egp": "12000000", "size_m2": "300"},
            ],
            self.total,
        )

    async def count(self, filters):
        self.seen_filters.append(
            {"op": "count", **filters.model_dump(exclude_defaults=True)}
        )
        return self.total

    async def facets(self, filters):
        self.seen_filters.append(
            {"op": "facets", **filters.model_dump(exclude_defaults=True)}
        )
        return {
            "property_type": [("apartment", 28), ("villa", 9),
                              ("townhouse", 5)],
            "city": [("New Cairo", 22), ("Sheikh Zayed", 12)],
            "compound": [("Palm Hills", 8)],
            "price_band": [("1m-2.5m", 7), ("2.5m-5m", 19), ("5m-10m", 11)],
            "finishing": [("finished", 24)],
            "delivery_year": [(2027, 14), (2028, 6)],
            "governorate": [("Cairo", 30)],
        }

    async def price_stats(self, filters):
        self.seen_filters.append(
            {"op": "price_stats", **filters.model_dump(exclude_defaults=True)}
        )
        return {
            "min_price": "3500000", "max_price": "15000000",
            "avg_price": "6800000", "avg_price_per_m2": "38500",
        }

    # -- market stats repository -------------------------------------------
    async def series(self, *, location_ids=None, property_types=None,
                     months_start=None, months_end=None, limit=24):
        self.seen_metrics.append(
            {"op": "stats_series", "location_ids": location_ids}
        )
        return [
            {
                "location": {"governorate": "Cairo", "city": "New Cairo",
                             "compound": None},
                "property_type": "all",
                "points": [
                    {"stat_month": "2026-01", "avg_price_per_m2": 38000,
                     "listing_count": 18},
                    {"stat_month": "2026-02", "avg_price_per_m2": 39500,
                     "listing_count": 21},
                    {"stat_month": "2026-03", "avg_price_per_m2": 41000,
                     "listing_count": 19},
                ],
            }
        ]

    async def summary(self, *, location_ids=None, property_types=None,
                      limit=50):
        self.seen_metrics.append(
            {"op": "stats_summary", "location_ids": location_ids}
        )
        return [
            {
                "location": {"governorate": "Cairo", "city": "New Cairo",
                             "compound": None},
                "property_type": "all",
                "stat_month": "2026-03",
                "avg_price_per_m2": 41000,
                "listing_count": 19,
            },
        ]

    # -- locations repository -------------------------------------------
    async def autocomplete(self, query, *, limit=10):
        if "new cairo" in query.lower() or "القاهرة" in query:
            return [
                {"id": 7, "name_normalized": "new_cairo", "score": 0.95,
                 "compound": None, "city": "New Cairo",
                 "governorate": "Cairo"},
            ]
        return []

    # -- chat repository (report persistence) ----------------------------
    async def create_report(self, *, session_id, user_key, title, markdown):
        self.seen_metrics.append({"op": "persist_report", "title": title})
        return 101


class MarketDBFactory:
    """Session factory whose every session is the same recorded DB."""

    def __init__(self) -> None:
        self.db = MarketDB()

    def __call__(self):
        return self

    async def __aenter__(self):
        return self.db

    async def __aexit__(self, *args):
        return False


@pytest.fixture()
def market_db(monkeypatch):
    """Wire the recorded DB into every repository the tools resolve."""
    import src.agent.tools.stats_search as stats_module
    import src.db.repositories.chat as chat_module
    import src.db.repositories.locations as loc_module
    import src.db.repositories.market_stats as ms_module
    import src.db.repositories.properties as props_module

    factory = MarketDBFactory()

    # The repositories are constructed with (session, ...) and the
    # session is the DB itself; every method the tools call lands on
    # the recording instance.
    class _Repo:
        def __init__(self, session, *args, **kwargs):
            self._db = session

        def __getattr__(self, name):
            return getattr(self._db, name)

    monkeypatch.setattr(ms_module, "MarketStatsRepository", _Repo)
    monkeypatch.setattr(props_module, "PropertiesRepository", _Repo)
    monkeypatch.setattr(loc_module, "LocationsRepository", _Repo)
    monkeypatch.setattr(stats_module, "LocationsRepository", _Repo)
    monkeypatch.setattr(chat_module, "ChatRepository", _Repo)
    return factory


def _graph(pool, market_db_factory, events=None):
    from src.agent.graph import AgentGraph
    from src.agent.guardrails import Guardrails
    from src.agent.intent import IntentRouter

    async def on_event(event, data):
        if events is not None:
            events.append((event, data))

    return AgentGraph(
        intent_router=IntentRouter(pool),
        guardrails=Guardrails(pool),
        on_event=on_event,
    )


def _context(pool, market_db_factory):
    from src.agent.tools.base import ToolContext

    return ToolContext(
        session_factory=market_db_factory,
        settings=_llm_settings(),
        pool=pool,
    )


async def _run_turn(graph, context, state, message):
    return await graph.run_turn(context, state, message)


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------


class TestMultiChartScenario:
    async def test_two_chart_request_produces_two_valid_charts(
        self, pool, market_db
    ):
        """An explicit two-chart request: the planner proposes two
        calls, both execute intrinsically, both blocks are valid
        Chart.js configs, and the answer text is the real model's."""
        from src.agent.state import AgentState

        events: list[tuple[str, dict]] = []
        graph = _graph(pool, market_db, events)
        state = AgentState(session_id="scenario-1")
        turn = await _run_turn(
            graph,
            _context(pool, market_db),
            state,
            "Show me two charts: the average price per square meter "
            "trend over the last 12 months as a line chart, and the "
            "number of listings by property type as a bar chart.",
        )
        charts = [b for b in turn.blocks if b["type"] == "chart"]
        assert len(charts) == 2, [b["type"] for b in turn.blocks]
        # The trend: a line over months with real series data.
        assert charts[0]["config"]["type"] == "line"
        assert charts[0]["config"]["data"]["labels"] == [
            "2026-01", "2026-02", "2026-03",
        ]
        assert charts[0]["config"]["data"]["datasets"][0]["data"] == [
            38.0, 39.5, 41.0,
        ]
        # The type mix: a bar over property types with facet counts.
        assert charts[1]["config"]["type"] == "bar"
        assert charts[1]["config"]["data"]["labels"] == [
            "apartment", "villa", "townhouse",
        ]
        # No error block ever shipped to the client.
        assert not any(
            "snag" in str(b.get("md", "")).lower()
            for b in turn.blocks if b["type"] == "text"
        )
        # The synthesized lead-in is the real model's prose.
        assert any(b["type"] == "text" and len(b["md"]) > 30
                   for b in turn.blocks)
        # The SSE stream saw both chart executions.
        chart_ends = [
            d for name, d in events
            if name == "tool_end" and d.get("tool") == "chart_gen"
        ]
        assert len(chart_ends) == 2
        assert all(e["status"] == "ok" for e in chart_ends)


class TestFilteredChartScenario:
    async def test_budget_and_location_reach_the_query_layer(
        self, pool, market_db
    ):
        """A chart request whose filters are stated in prose: the
        planner encodes them, the correction layer normalizes them,
        and the recorded repository calls carry the corrected set."""
        from src.agent.state import AgentState

        graph = _graph(pool, market_db)
        state = AgentState(session_id="scenario-2")
        turn = await _run_turn(
            graph,
            _context(pool, market_db),
            state,
            "Draw a line chart of the average price per square meter "
            "in New Cairo for apartments under 5 million EGP.",
        )
        charts = [b for b in turn.blocks if b["type"] == "chart"]
        assert len(charts) == 1
        assert charts[0]["config"]["type"] == "line"
        # The filter set the queries ran with: New Cairo resolved,
        # the price ceiling corrected to an EGP bound.
        db = market_db.db
        facets_or_stats = [
            f for f in db.seen_filters
            if f["op"] in ("facets", "count", "price_stats")
        ] + [
            {"op": m["op"], "location_ids": m.get("location_ids")}
            for m in db.seen_metrics
        ]
        assert facets_or_stats, "the query layer ran nothing"
        assert any(
            f.get("price_max") is not None and f["price_max"] <= 6_000_000
            for f in db.seen_filters
        ), db.seen_filters
        assert any(
            f.get("location_ids") == [7]
            for f in db.seen_metrics
        ), db.seen_metrics


class TestRepairLoopScenario:
    async def test_the_model_fixes_an_invalid_call(self, pool, market_db):
        """The error-feedback loop against the real model: an invalid
        call plus its validation errors goes into the repair prompt and
        comes back a valid call (misuse is fixed by the model, and the
        raw error never reaches any client)."""
        from src.agent.prompts import build_chart_repair_messages
        from src.agent.tools.chart_gen import parse_chart_call
        from src.core.exceptions import LLMError

        invalid = {
            "x": "month", "y": "month",  # y cannot equal x
            "type": "histogram",          # not in the registry
            "filters": {"budget": "5M"},
        }
        parsed = parse_chart_call(invalid)
        assert not parsed.ok, "the fixture must be invalid"
        try:
            response = await pool.chat(
                build_chart_repair_messages(invalid, parsed.errors),
                task="utility_json",
                temperature=0.0,
                response_json=True,
                max_tokens=400,
            )
        except LLMError as error:  # pragma: no cover - network reality
            pytest.fail(f"repair call failed: {error.details}")
        try:
            data = response.json()
        except Exception:  # noqa: BLE001
            pytest.fail(f"repair answer was not JSON: {response.content!r}")
        if isinstance(data, dict) and "charts" in data and data["charts"]:
            data = data["charts"][0]
        repaired = parse_chart_call(data)
        assert repaired.ok, repaired.errors
        assert repaired.spec.x != repaired.spec.y
        assert repaired.spec.chart_type in (
            "bar", "hbar", "line", "area", "scatter", "pie", "doughnut",
        )


class TestReportScenario:
    async def test_questionnaire_then_generated_report(self, pool, market_db):
        """The multi-turn report against the real model: the first
        turn is the questionnaire (model-chosen columns, programmatic
        values), the answers resume into the generate leg whose file
        embeds the queried charts and tables."""
        from src.agent.state import AgentState

        graph = _graph(pool, market_db)
        state = AgentState(session_id="scenario-3")

        # ── Turn 1: always the questionnaire ──────────────────────────
        turn1 = await _run_turn(
            graph, _context(pool, market_db), state,
            "Generate a market report for me.",
        )
        surveys = [b for b in turn1.blocks if b["type"] == "survey"]
        assert len(surveys) == 1
        questions = surveys[0]["questions"]
        assert 1 <= len(questions) <= 4
        # Every option value is programmatic: the price range options
        # are the fixed bounds, the type options the live facet values.
        for question in questions:
            if question["key"] == "price_range":
                assert "2.5M – 5M EGP" in question["options"]
            if question["key"] == "property_type":
                assert question["options"][:2] == ["apartment", "villa"]

        # ── Turn 2: the answers resume the generate leg ───────────────
        turn2 = await _run_turn(
            graph, _context(pool, market_db), state,
            json.dumps({
                "location": ["New Cairo"],
                "price_range": "2.5M – 5M EGP",
                "property_type": ["apartment"],
            }),
        )
        reports = [b for b in turn2.blocks if b["type"] == "report"]
        assert len(reports) == 1
        markdown = reports[0]["md"]
        # Structure: a title, at least one embedded chart fence, and
        # the price-stats table with the *queried* numbers.
        assert markdown.startswith("# ")
        assert "```chart" in markdown
        assert "38500" in markdown or "38.5" in markdown, (
            "the report must cite the queried avg EGP/m²"
        )
        # The live chart blocks streamed ahead of the report block.
        charts = [b for b in turn2.blocks if b["type"] == "chart"]
        assert len(charts) >= 1
        # The questionnaire's answers narrowed the query layer.
        db = market_db.db
        assert any(
            f.get("price_max") == 5_000_000 for f in db.seen_filters
        ), db.seen_filters
        # And the state machine closed cleanly.
        assert state.phase == "complete"
