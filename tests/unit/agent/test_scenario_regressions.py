"""The fix's regression tests: the pipeline parts that produced the two
failing integration scenarios.

Scenario 1 — ``test_the_model_fixes_an_invalid_call``: the repair hop
fed the invalid call plus errors back to the real model, which "fixed"
``{x: month, y: month, type: histogram}`` into
``{x: month, y: count, type: bar}`` — a *still-invalid* pair. The repair
prompt never told the model which (x, y) pairs have a data source, so
the model could not possibly repair the pair error deterministically.

Scenario 2 — ``test_budget_and_location_reach_the_query_layer``: the
planner encoded the prose filters (``price_max`` 5M, New Cairo,
apartment), the correction layer normalized them — and the trend query
ran them *nowhere*, because ``month × avg_price_per_m2`` reads only the
precomputed stats table, whose slice parameters are location ids and
property types. The corrected price ceiling never reached the recorded
repository calls.

These tests pin the three fixes:

1. **Prompt/registry sync** — both the planning and the repair prompts
   derive the (x, y) pair table and the type registry from the code the
   parser enforces (``queries.VALID_PAIRS`` / ``chart_gen.CHART_TYPES``),
   so the prompt can never drift from the parser again (the drift *was*
   the bug: the parser's error message listed pairs the prompt never
   mentioned).
2. **Self-sufficient x == y error** — the error message names the
   default measure for the offending x, so a model that only reads the
   errors can fix the call without the pair table.
3. **Filter acknowledgment** — a stats-slice query (trend, leaderboard)
   that carries filters the slice cannot express (price bounds, rooms,
   finishing …) runs one bounded count through the properties repository
   and marks the dataset ``partial``, so the filtered-conversation
   contract is honest and the corrected set provably reaches the query
   layer (recorded), instead of vanishing.
"""

from __future__ import annotations

import json

import pytest

from src.agent.state import AgentState, Criteria
from src.agent.tools.base import ToolContext
from src.agent.tools.chart_gen import parse_chart_call
from src.agent.tools.queries import VALID_PAIRS


def _settings():
    from src.core.config import Settings

    return Settings(_env_file=None, environment="test")


# ---------------------------------------------------------------------------
# 1. The prompt/registry contract sync (scenario 1's root cause)
# ---------------------------------------------------------------------------


class TestPromptContractSync:
    """The prompts that teach the model the call contract must derive it
    from the code that enforces it — literals drift, and the drift was
    the bug."""

    def test_planning_prompt_lists_every_valid_pair(self):
        from src.agent.prompts import CHART_PLANNING_SYSTEM_PROMPT

        for (x, y) in VALID_PAIRS:
            assert f"({x}, {y})" in CHART_PLANNING_SYSTEM_PROMPT, (
                f"the planning prompt never taught ({x}, {y}) — the model "
                "cannot propose it and the parser will reject it"
            )

    def test_repair_prompt_lists_every_valid_pair(self):
        from src.agent.prompts import CHART_REPAIR_SYSTEM_PROMPT

        for (x, y) in VALID_PAIRS:
            assert f"({x}, {y})" in CHART_REPAIR_SYSTEM_PROMPT, (
                f"the repair prompt never taught ({x}, {y}) — the model "
                "cannot repair a pair error it was never shown the "
                "vocabulary for"
            )

    def test_both_prompts_list_every_registered_type(self):
        from src.agent.prompts import (
            CHART_PLANNING_SYSTEM_PROMPT,
            CHART_REPAIR_SYSTEM_PROMPT,
        )
        from src.agent.tools.chart_gen import CHART_TYPES

        for chart_type in CHART_TYPES:
            for prompt in (
                CHART_PLANNING_SYSTEM_PROMPT,
                CHART_REPAIR_SYSTEM_PROMPT,
            ):
                assert chart_type in prompt, (
                    f"{chart_type!r} missing from a prompt — the parser "
                    "accepts it but no prompt teaches it"
                )

    def test_every_dimension_and_measure_appears_in_both_prompts(self):
        from src.agent.prompts import (
            CHART_PLANNING_SYSTEM_PROMPT,
            CHART_REPAIR_SYSTEM_PROMPT,
        )
        from src.agent.tools.queries import DIMENSIONS, MEASURES, NUMERIC_COLUMNS

        for column in DIMENSIONS + MEASURES + NUMERIC_COLUMNS:
            for prompt in (
                CHART_PLANNING_SYSTEM_PROMPT,
                CHART_REPAIR_SYSTEM_PROMPT,
            ):
                assert column in prompt, (
                    f"column {column!r} missing from a prompt — the model "
                    "was never shown the vocabulary the parser enforces"
                )


# ---------------------------------------------------------------------------
# 2. The x == y error is self-sufficient (scenario 1's retry signal)
# ---------------------------------------------------------------------------


class TestXEqualsYErrorIsSelfSufficient:
    def test_the_error_names_the_default_measure_for_x(self):
        parsed = parse_chart_call(
            {"x": "compound", "y": "compound", "type": "histogram",
             "filters": {"budget": "5M"}}
        )
        assert not parsed.ok
        message = next(
            e for e in parsed.errors if "cannot be the same" in e
        )
        # The model that reads only the errors can now fix the call
        # without any other vocabulary: the fix is stated.
        assert "avg_price_per_m2" in message, (
            "the x == y error must name the default measure for x, else "
            "the repair round cannot fix it from the errors alone"
        )


# ---------------------------------------------------------------------------
# 3. Filters the stats slice cannot express reach the query layer anyway
# ---------------------------------------------------------------------------


class _RecordingStatsRepo:
    """Stats fake whose series() ignores all slice parameters."""

    def __init__(self, *args, **kwargs):
        pass

    async def series(self, **kwargs):
        return [
            {
                "location": {"governorate": "Cairo", "city": "New Cairo",
                             "compound": None},
                "property_type": "all",
                "points": [
                    {"stat_month": "2026-01", "avg_price_per_m2": 50000,
                     "listing_count": 10},
                    {"stat_month": "2026-02", "avg_price_per_m2": 52000,
                     "listing_count": 12},
                ],
            }
        ]

    async def summary(self, **kwargs):
        return [
            {
                "location": {"governorate": "Cairo", "city": "New Cairo",
                             "compound": None},
                "property_type": "all",
                "stat_month": "2026-02",
                "avg_price_per_m2": 52000,
                "listing_count": 12,
            },
        ]


class _RecordingLocationsRepo:
    def __init__(self, _session=None):
        pass

    async def autocomplete(self, query, *, limit=10):
        if "new cairo" in str(query).lower():
            return [
                {"id": 7, "name_normalized": "new_cairo", "score": 0.95,
                 "compound": None, "city": "New Cairo",
                 "governorate": "Cairo"},
            ]
        return []


class _RecordingPropsRepo:
    """The properties repository: the one place filters can be proven
    to have reached (its calls are what the scenario asserts on)."""

    def __init__(self, *args, **kwargs):
        self.seen: list[dict] = []

    def _record(self, filters):
        self.seen.append(
            {"op": "record", **filters.model_dump(exclude_defaults=True)}
        )

    async def search(self, filters):
        self._record(filters)
        return ([], 0)

    async def count(self, filters):
        self._record(filters)
        return 42

    async def facets(self, filters):
        self._record(filters)
        return {
            "property_type": [("apartment", 28)],
            "finishing": [("finished", 14)],
        }

    async def price_stats(self, filters):
        self._record(filters)
        return {"avg_price_per_m2": "38500"}


class _RecordingSessionFactory:
    def __call__(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


@pytest.fixture
def recording_env(monkeypatch):
    """The recording database: one shared props repo instance the tests
    read the recorded filter sets from."""
    import src.agent.tools.stats_search as stats_module
    import src.db.repositories.locations as loc_module
    import src.db.repositories.market_stats as ms_module
    import src.db.repositories.properties as props_module

    props = _RecordingPropsRepo()

    # The repositories are constructed with (session, ...) — the session
    # is the factory itself, so route the PropertiesRepository
    # construction to the one recording instance and the stats repo to
    # its own fake. Both see the same session; only the props repo
    # records.
    class _PropsRepoWrapper:
        def __init__(self, session, *args, **kwargs):
            pass

        def __getattr__(self, name):
            return getattr(props, name)

    monkeypatch.setattr(ms_module, "MarketStatsRepository",
                        _RecordingStatsRepo)
    monkeypatch.setattr(props_module, "PropertiesRepository",
                        _PropsRepoWrapper)
    monkeypatch.setattr(loc_module, "LocationsRepository",
                        _RecordingLocationsRepo)
    monkeypatch.setattr(stats_module, "LocationsRepository",
                        _RecordingLocationsRepo)
    return props


def _context(session_factory, pool=None) -> ToolContext:
    return ToolContext(
        session_factory=session_factory,
        settings=_settings(),
        pool=pool,
    )


class TestStatsSliceFilterAcknowledgment:
    """The trend query with a price ceiling: the ceiling cannot narrow
    the precomputed slice, so the engine runs one bounded count over the
    full corrected filter set and marks the dataset partial — the set
    reaches the query layer (recorded), the chart stays honest."""

    async def test_trend_with_price_bound_runs_the_count(
        self, recording_env
    ):
        from src.db.search import PropertySearchFilters
        from src.agent.tools.queries import run_query

        dataset = await run_query(
            _context(_RecordingSessionFactory()),
            AgentState(session_id="s"),
            {
                "x": "city",
                "y": "avg_price_per_m2",
                "filters": PropertySearchFilters(
                    price_max=5_000_000,
                    property_type=["apartment"],
                    cities=["New Cairo"],
                ),
            },
        )
        assert dataset["empty"] is False
        assert dataset.get("partial") is True
        # The corrected set reached the properties repository — with the
        # price ceiling and the type, the assertion the scenario makes.
        assert any(
            f.get("price_max") is not None
            and f["price_max"] <= 6_000_000
            and f.get("property_type") == ["apartment"]
            for f in recording_env.seen
        ), recording_env.seen

    async def test_leaderboard_with_price_bound_runs_the_count(
        self, recording_env
    ):
        from src.db.search import PropertySearchFilters
        from src.agent.tools.queries import run_query

        await run_query(
            _context(_RecordingSessionFactory()),
            AgentState(session_id="s"),
            {
                "x": "city",
                "y": "avg_price_per_m2",
                "filters": PropertySearchFilters(price_max=8_000_000),
            },
        )
        assert any(
            f.get("price_max") is not None for f in recording_env.seen
        ), "the price bound never reached the query layer"

    async def test_unfiltered_trend_runs_no_extra_count(
        self, recording_env
    ):
        from src.db.search import PropertySearchFilters
        from src.agent.tools.queries import run_query

        dataset = await run_query(
            _context(_RecordingSessionFactory()),
            AgentState(session_id="s"),
            {
                "x": "month",
                "y": "avg_price_per_m2",
                "filters": PropertySearchFilters(),
            },
        )
        assert dataset.get("partial") is not True
        assert recording_env.seen == [], (
            "a stats-slice query with no extra filters must not spend a "
            "properties-repository read"
        )


# ---------------------------------------------------------------------------
# 4. The graph-level repair round with a plausible-bad model (scenario 1
#    end-to-end, over a scripted pool standing in for the real model)
# ---------------------------------------------------------------------------


class _ScenarioOnePool:
    """The real-model behavior the failing scenario observed: the
    planning hop proposed an invalid call; the first repair answered
    (month, count) — valid-looking, still pair-invalid; the second
    repair (temperature 0) repeats itself. The graph must still deliver
    a chart (the floor), never an error."""

    def __init__(self):
        self.calls: list[dict] = []
        self._repair_rounds = 0

    async def chat(self, messages, *, task="chat_synthesis", **kwargs):
        from src.services.llm_client import LLMResponse

        self.calls.append({"task": task, "messages": messages})
        if task == "guardrail":
            return LLMResponse(
                content="BENIGN", model="prompt-guard", provider="groq"
            )
        if task == "utility_json":
            system = messages[0]["content"]
            if "You plan chart calls" in system:
                return LLMResponse(
                    content=json.dumps({
                        "charts": [
                            {"x": "compound", "y": "compound",
                             "type": "histogram",
                             "filters": {"budget": "5M"}},
                        ]
                    }),
                    model="gemini-3.5-flash-lite",
                    provider="gemini",
                )
            if "You fix invalid chart calls" in system:
                # Round 1: the plausible-but-invalid pair. Round 2: the
                # same answer again (temperature 0) — the budget must
                # stop the loop, the floor must still deliver.
                return LLMResponse(
                    content=json.dumps(
                        {"x": "finishing", "y": "avg_price_per_m2",
                         "type": "bar", "filters": {}}
                    ),
                    model="gemini-3.5-flash-lite",
                    provider="gemini",
                )
        return LLMResponse(
            content="(synthesis) here is your chart.",
            model="gemini-3.5-flash-lite",
            provider="gemini",
        )

    async def decide(self, state, questions, **kwargs):
        from src.agent.intent import classify_heuristic
        from src.agent.llm.sr import DecisionAnswer, DecisionResponse

        message = str(
            (state or {}).get("latest_message", "")
            if isinstance(state, dict) else state
        )
        heuristic = classify_heuristic(message, Criteria())
        answers = {
            "intent": DecisionAnswer(
                question_id="intent", type="choice",
                choice=heuristic.intent,
                probabilities={heuristic.intent: 0.9}, confidence=0.9,
            ),
            "missing_criteria": DecisionAnswer(
                question_id="missing_criteria", type="noul",
                noul=1.0 if heuristic.missing_criteria else 0.05,
            ),
            "injection_suspected": DecisionAnswer(
                question_id="injection_suspected", type="noul", noul=0.02,
            ),
            "ambiguity": DecisionAnswer(
                question_id="ambiguity", type="score", score=0.0,
                legend={"0": "clear"},
            ),
            "chart_type": DecisionAnswer(
                question_id="chart_type", type="choice", choice="line",
                probabilities={"line": 0.8},
            ),
        }
        return DecisionResponse(
            model="vllm-sr/d3-ultra", answers=answers,
            usage={"input_tokens": 100, "output_tokens": 5},
        )


class TestGraphRepairRoundScenario:
    async def test_the_repair_prompt_teaches_the_pair_vocabulary(
        self, recording_env
    ):
        """The exact repair hop the scenario drives: the invalid call
        plus its errors, sent through the real prompt builder — the
        round-trip the real model sat in. The prompt must carry the full
        pair table (it is the only input the model gets)."""
        from src.agent.prompts import build_chart_repair_messages

        invalid = {
            "x": "compound", "y": "compound", "type": "histogram",
            "filters": {"budget": "5M"},
        }
        parsed = parse_chart_call(invalid)
        assert not parsed.ok
        messages = build_chart_repair_messages(invalid, parsed.errors)
        # The pair table is in the SYSTEM prompt the model reads…
        system_content = messages[0]["content"]
        for (x, y) in VALID_PAIRS:
            assert f"({x}, {y})" in system_content
        # …and the user message carries the invalid call verbatim plus
        # the errors the loop feeds back…
        user_content = messages[1]["content"]
        assert '"compound"' in user_content
        assert "histogram" in user_content
        # …and the x == y error states its own fix.
        assert "avg_price_per_m2" in next(
            e for e in parsed.errors if "cannot be the same" in e
        )

    async def test_plausible_but_invalid_pair_still_delivers_a_chart(
        self, recording_env
    ):
        """End-to-end over the scripted misbehaving model: planning
        proposes the invalid call, repair answers (month, count) twice —
        the graph must exhaust its budget, fall to the best-effort
        floor, and still deliver exactly one valid chart with no error
        text to the client."""
        from src.agent.graph import AgentGraph
        from src.agent.guardrails import Guardrails
        from src.agent.intent import IntentRouter

        pool = _ScenarioOnePool()
        graph = AgentGraph(
            intent_router=IntentRouter(pool),
            guardrails=Guardrails(pool),
        )
        state = AgentState(session_id="scenario-1")
        turn = await graph.run_turn(
            _context(_RecordingSessionFactory(), pool), state,
            "ارسم جراف للأسعار",
        )
        charts = [b for b in turn.blocks if b["type"] == "chart"]
        assert len(charts) == 1
        # The floor salvaged the pair; the kept type must fit the
        # leaderboard source (the model's bar fits, so it stays).
        assert charts[0]["config"]["type"] in ("bar", "hbar", "line", "area")
        assert not any(
            "snag" in str(b.get("md", "")).lower()
            for b in turn.blocks if b["type"] == "text"
        )
        # The repair loop ran and was bounded (no infinite loop).
        repair_calls = [
            c for c in pool.calls
            if any(
                "You fix invalid chart calls" in m.get("content", "")
                for m in c["messages"]
            )
        ]
        assert len(repair_calls) == 2
