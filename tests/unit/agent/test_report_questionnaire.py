"""Tests for the report tool's multi-turn flow: the questionnaire
first leg (the model picks filter columns; the values are produced
programmatically), the programmatic answer mapping, and the generate
leg's pipeline."""

from __future__ import annotations

import json

import pytest

from src.agent.state import (
    AgentState,
)
from src.agent.tools.base import ToolContext
from src.agent.tools.report_gen import (
    PHASE_GENERATE,
    PHASE_QUESTIONNAIRE,
    apply_report_answers,
    build_report_questionnaire,
    has_report_artifact,
    report_gen,
)


def _settings():
    from src.core.config import Settings

    return Settings(_env_file=None, environment="test")


class _FakePropsRepo:
    def __init__(self, *args, **kwargs):
        pass

    async def facets(self, filters):
        return {
            "city": [("New Cairo", 90), ("Sheikh Zayed", 40)],
            "compound": [("Palm Hills", 30)],
            "property_type": [("apartment", 120), ("villa", 60)],
            "finishing": [("finished", 80)],
        }

    async def count(self, filters):
        return 10

    async def price_stats(self, filters):
        return {"min_price": "1000000", "max_price": "9000000"}


class _FakeMarketStatsRepo:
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
                ],
            }
        ]

    async def summary(self, **kwargs):
        # The snapshot leaderboard (one row per location × type).
        return [
            {
                "location": {"governorate": "Cairo", "city": "New Cairo",
                             "compound": "Palm Hills"},
                "property_type": "apartment",
                "stat_month": "2026-02",
                "avg_price_per_m2": 40000,
                "listing_count": 10,
            },
            {
                "location": {"governorate": "Cairo", "city": "New Cairo",
                             "compound": "Katameya Dunes"},
                "property_type": "villa",
                "stat_month": "2026-02",
                "avg_price_per_m2": 60000,
                "listing_count": 5,
            },
        ]


class _FakeLocationsRepo:
    def __init__(self, _session=None):
        pass

    async def autocomplete(self, query, *, limit=10):
        return []


class _FakeChatRepo:
    def __init__(self, _session=None):
        pass

    async def create_report(self, *, session_id, user_key, title, markdown):
        return 1


class _FakeSessionFactory:
    def __call__(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


@pytest.fixture
def db_env(monkeypatch):
    import src.agent.tools.stats_search as stats_module
    import src.db.repositories.chat as chat_module
    import src.db.repositories.properties as props_module
    import src.db.repositories.market_stats as ms_module
    import src.db.repositories.locations as loc_module

    monkeypatch.setattr(props_module, "PropertiesRepository", _FakePropsRepo)
    monkeypatch.setattr(ms_module, "MarketStatsRepository", _FakeMarketStatsRepo)
    monkeypatch.setattr(loc_module, "LocationsRepository", _FakeLocationsRepo)
    monkeypatch.setattr(chat_module, "ChatRepository", _FakeChatRepo)
    # stats_search imports the repository at module level, so the patch
    # must also cover its own binding (the location resolver).
    monkeypatch.setattr(
        stats_module, "LocationsRepository", _FakeLocationsRepo
    )
    return _FakeSessionFactory()


class _QuestionnairePool:
    """Pool fake: the questionnaire hop answers with chosen columns;
    everything else answers with a fixed markdown report."""

    def __init__(self, columns):
        self.columns = columns
        self.calls: list[dict] = []

    async def chat(self, messages, *, task="chat_synthesis", **kwargs):
        from src.services.llm_client import LLMResponse

        self.calls.append({"task": task, "messages": messages})
        system = messages[0]["content"]
        if "You choose the filter columns" in system:
            return LLMResponse(
                content=json.dumps(
                    {"columns": self.columns, "prompt": "Pick your filters:"}
                ),
                model="gpt-oss-20b",
                provider="groq",
            )
        return LLMResponse(
            content=(
                "# New Cairo market report\n\n## Market overview\n\n"
                "The New Cairo primary market remained active through the "
                "latest window, with apartment supply concentrated in the "
                "mid-market bands and steady per-square-metre pricing.\n\n"
                "## Price analysis\n\n{{chart:trend}}\n\n{{chart:bands}}\n\n"
                "{{table:price_stats}}\n\n## Takeaways\n\nMid-market "
                "apartments dominate supply; per-metre pricing is stable "
                "and the resale segment stays thin."
            ),
            model="gemini-4-hydrogen",
            provider="gemini",
        )


def _context(session_factory=None, pool=None) -> ToolContext:
    return ToolContext(
        session_factory=session_factory, settings=_settings(), pool=pool
    )


class TestBuildQuestionnaire:
    async def test_model_picks_columns_values_are_programmatic(self, db_env):
        """The report questionnaire's core contract: the model chose
        *which* columns to ask; every option value came from the
        database (facet counts), not from the model."""
        pool = _QuestionnairePool(
            ["location", "property_type", "price_range", "delivery_year"]
        )
        survey = await build_report_questionnaire(
            _context(db_env, pool),
            AgentState(session_id="s"),
            "Generate a market report",
            max_questions=4,
        )
        # The notes question always closes the questionnaire
        # (Addition 2); location/property_type render as multi
        # (Addition 1).
        keys = [q.key for q in survey.questions]
        assert keys == [
            "location", "property_type", "price_range", "notes",
        ]
        location_q = survey.questions[0]
        assert location_q.kind == "multi"
        assert location_q.options == [
            "New Cairo", "Sheikh Zayed", "Palm Hills",
        ]  # live facet values, not model inventions
        notes_q = survey.questions[-1]
        assert notes_q.key == "notes"
        assert notes_q.kind == "text"
        assert notes_q.optional is True

    async def test_known_criteria_skip_their_columns(self, db_env):
        pool = _QuestionnairePool(["location", "price_range"])
        state = AgentState(session_id="s")
        state.criteria.merge({"cities": ["New Cairo"]})
        survey = await build_report_questionnaire(
            _context(db_env, pool), state, "report please", max_questions=4
        )
        # location is already known → dropped; the floor fills budget
        # with other columns (property_type known? no → asked).
        keys = [q.key for q in survey.questions]
        assert "location" not in keys
        assert "property_type" in keys
        assert keys[-1] == "notes"  # always present

    async def test_deterministic_floor_without_a_pool(self, db_env):
        survey = await build_report_questionnaire(
            _context(db_env),
            AgentState(session_id="s"),
            "اعمل تقرير عن السوق",
            max_questions=4,
        )
        keys = [q.key for q in survey.questions]
        assert keys[:3] == ["location", "property_type", "price_range"]
        # Arabic request → Arabic labels, same keys.
        assert any("\u0600" <= ch <= "\u06ff" for ch in survey.prompt)

    async def test_invalid_model_columns_dropped(self, db_env):
        pool = _QuestionnairePool(["vibes", "location", "aura"])
        survey = await build_report_questionnaire(
            _context(db_env, pool),
            AgentState(session_id="s"),
            "report",
            max_questions=4,
        )
        keys = [q.key for q in survey.questions]
        assert "location" in keys
        assert all(k not in ("vibes", "aura") for k in keys)


class TestApplyAnswers:
    def test_price_range_label_maps_to_budget_bounds(self):
        state = AgentState(session_id="s")
        updates = apply_report_answers(
            state, {"price_range": "2.5M – 5M EGP"}
        )
        assert updates["budget_min_egp"] == 2_500_000
        assert updates["budget_max_egp"] == 5_000_000
        assert state.criteria.budget_max_egp == 5_000_000

    def test_location_answers_split_cities_and_compounds(self):
        state = AgentState(session_id="s")
        apply_report_answers(
            state, {"location": ["New Cairo", "Palm Hills"]}
        )
        assert state.criteria.cities == ["New Cairo"]
        assert state.criteria.compounds == ["Palm Hills"]

    def test_type_and_numeric_answers(self):
        state = AgentState(session_id="s")
        apply_report_answers(
            state,
            {"property_type": ["apartment", "villa"], "bedrooms_min": 2,
             "finishing": ["finished"]},
        )
        assert state.criteria.property_types == ["apartment", "villa"]
        assert state.criteria.bedrooms_min == 2
        assert state.criteria.finishing == ["finished"]

    def test_unknown_price_range_label_is_ignored(self):
        state = AgentState(session_id="s")
        updates = apply_report_answers(state, {"price_range": "dirt cheap"})
        assert "budget_min_egp" not in updates


class TestReportArtifactState:
    def test_has_report_artifact(self):
        state = AgentState(session_id="s")
        assert has_report_artifact(state) is False
        state.remember_artifact({"type": "report", "md": "# R"})
        assert has_report_artifact(state) is True


class TestReportToolLegs:
    async def test_questionnaire_leg_returns_survey(self, db_env):
        pool = _QuestionnairePool(["location", "price_range"])
        result = await report_gen(
            _context(db_env, pool),
            AgentState(session_id="s"),
            {"message": "make me a report", "phase": PHASE_QUESTIONNAIRE},
        )
        assert result["phase"] == PHASE_QUESTIONNAIRE
        assert result["survey"]["type"] == "survey"
        assert result["survey"]["id"].startswith("rq_")
        assert result["survey"]["questions"]

    async def test_generate_leg_produces_the_file(self, db_env):
        """The generate leg: the tool performed its own queries (trend
        series, bands, price stats), built the charts, ran the deep
        synthesis, and assembled the markers into real artifacts."""
        pool = _QuestionnairePool([])
        state = AgentState(session_id="s")
        state.criteria.merge({"cities": ["New Cairo"]})
        result = await report_gen(
            _context(db_env, pool),
            state,
            {"message": "report about New Cairo",
             "phase": PHASE_GENERATE},
        )
        assert result["phase"] == PHASE_GENERATE
        assert result["md"].startswith("# New Cairo market report")
        assert "```chart" in result["md"]
        assert "| min_price | 1000000 |" in result["md"]
        assert result["charts"], "embedded charts stream as blocks"
        assert result["filters"]["cities"] == ["New Cairo"]
        # The state can see a report artifact exists (the edit path).
        assert result["title"]
