"""Tests for the intent router over the SR decision protocol: decision
mapping (choice / noul / score), the utility-model criteria floor, and
the heuristic fallback."""

from __future__ import annotations

import json

import pytest

from src.agent.intent import IntentRouter
from src.agent.llm.sr import DecisionAnswer, DecisionResponse
from src.agent.state import Criteria
from src.core.exceptions import LLMError


def _decision(
    *,
    intent: str = "property_search",
    missing: float = 0.05,
    injection: float = 0.02,
    score: float = 0.0,
    chart: str | None = None,
) -> DecisionResponse:
    answers = {
        "intent": DecisionAnswer(
            question_id="intent",
            type="choice",
            choice=intent,
            probabilities={intent: 0.9},
            confidence=0.9,
        ),
        "missing_criteria": DecisionAnswer(
            question_id="missing_criteria", type="noul", noul=missing
        ),
        "injection_suspected": DecisionAnswer(
            question_id="injection_suspected", type="noul", noul=injection
        ),
        "ambiguity": DecisionAnswer(
            question_id="ambiguity",
            type="score",
            score=score,
            legend={"0": "clear", "1": "needs_clarification", "2": "ambiguous"},
        ),
        "chart_type": DecisionAnswer(
            question_id="chart_type",
            type="choice",
            choice=chart,
        ),
    }
    return DecisionResponse(model="vllm-sr/d3-ultra", answers=answers)


class FakePool:
    """decide() scripted; chat() serves the utility criteria call."""

    def __init__(self, decision: DecisionResponse | Exception | None = None):
        self.decision = decision
        self.decide_calls: list[dict] = []
        self.chat_calls: list[dict] = []

    async def decide(self, state, questions, *, task="intent_routing", **kw):
        self.decide_calls.append({"state": state, "questions": questions})
        if isinstance(self.decision, Exception):
            raise self.decision
        if self.decision is None:
            raise LLMError("decision call failed for task 'intent_routing'")
        return self.decision

    async def chat(self, messages, *, task="chat_synthesis", **kw):
        from src.services.llm_client import LLMResponse

        self.chat_calls.append({"task": task, "messages": messages})
        content = json.dumps(
            {
                "property_types": ["apartment"],
                "budget_max_egp": 5000000,
                "weird_key": "dropped",
            }
        )
        return LLMResponse(content=content, model="m", provider="groq")


class TestDecisionMapping:
    async def test_intent_and_flags_from_typed_answers(self):
        pool = FakePool(
            _decision(intent="generate_chart", chart="bar", score=1.0)
        )
        router = IntentRouter(pool)
        result = await router.classify(
            "ارسم جراف للأسعار", Criteria(), session_id="s", user_id="u"
        )
        assert result.intent == "generate_chart"
        assert result.source == "decision"
        assert result.chart_type == "bar"
        assert result.ambiguity == pytest.approx(0.5)
        assert result.injection_suspected is False

    async def test_noul_thresholds(self):
        pool = FakePool(_decision(missing=0.8, injection=0.9))
        result = await IntentRouter(pool).classify("عايز وحدة", Criteria())
        assert result.missing_criteria is True
        assert result.injection_suspected is True

    async def test_invalid_intent_falls_back_to_heuristic(self):
        pool = FakePool(_decision(intent="summarize_video"))
        result = await IntentRouter(pool).classify(
            "apartments under 5M", Criteria()
        )
        assert result.source == "heuristic"
        assert result.intent == "property_search"

    async def test_decision_error_falls_back_to_heuristic(self):
        pool = FakePool(LLMError("SR decision call failed: 503 (not_ready)"))
        result = await IntentRouter(pool).classify(
            "ارسم جراف للأسعار", Criteria()
        )
        assert result.source == "heuristic"
        assert result.intent == "generate_chart"

    async def test_state_carries_message_and_criteria(self):
        pool = FakePool(_decision())
        criteria = Criteria(budget_max_egp=5_000_000)
        await IntentRouter(pool).classify("apartments under 5M", criteria)
        state = pool.decide_calls[0]["state"]
        assert state["latest_message"] == "apartments under 5M"
        assert "5000000" in state["known_criteria"]
        assert state["assistant_role"]

    async def test_questions_are_typed_and_bounded(self):
        pool = FakePool(_decision())
        await IntentRouter(pool).classify("hello", Criteria())
        questions = pool.decide_calls[0]["questions"]
        assert questions["intent"]["type"] == "choice"
        assert len(questions) == 5  # well under the 64-question cap


class TestCriteriaUnion:
    async def test_search_intent_triggers_utility_extraction(self):
        pool = FakePool(_decision(intent="property_search"))
        result = await IntentRouter(pool).classify(
            "apartments under 5M", Criteria()
        )
        assert any(c["task"] == "utility_json" for c in pool.chat_calls)
        # Model slots survive sanitization; unknown keys dropped.
        assert result.criteria_updates["property_types"] == ["apartment"]
        assert result.criteria_updates["budget_max_egp"] == 5_000_000
        assert "weird_key" not in result.criteria_updates

    async def test_regex_floor_union_with_model_slots(self):
        pool = FakePool(_decision(intent="property_search"))
        result = await IntentRouter(pool).classify(
            "apartments under 5M in New Cairo", Criteria()
        )
        # "New Cairo" comes from the regex floor; "apartment" from the
        # utility model — the union keeps both.
        assert result.criteria_updates["cities"] == ["New Cairo"]
        assert result.criteria_updates["budget_max_egp"] == 5_000_000

    async def test_non_search_intent_skips_utility_call(self):
        pool = FakePool(_decision(intent="chitchat"))
        await IntentRouter(pool).classify("hello", Criteria())
        assert not any(
            c["task"] == "utility_json" for c in pool.chat_calls
        )

    async def test_utility_failure_keeps_regex_floor(self):
        class BrokenUtility(FakePool):
            async def chat(self, messages, *, task="chat_synthesis", **kw):
                if task == "utility_json":
                    raise LLMError("all models failed for task 'utility_json'")
                return await super().chat(messages, task=task, **kw)

        pool = BrokenUtility(_decision(intent="property_search"))
        result = await IntentRouter(pool).classify(
            "apartments under 5M", Criteria()
        )
        assert result.criteria_updates["budget_max_egp"] == 5_000_000


class TestNoPool:
    async def test_heuristic_floor(self):
        result = await IntentRouter(None).classify(
            "شقة في القاهرة الجديدة ٥ مليون", Criteria()
        )
        assert result.source == "heuristic"
        assert result.intent == "property_search"
        assert result.criteria_updates["budget_max_egp"] == 5_000_000
