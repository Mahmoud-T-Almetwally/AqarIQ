"""Tests for the pool's decide() path (System One routing through SR).

Fake SR clients (duck-typed) exercise the decision failover: chain
resolution, SR-client delegation, telemetry events, and the
single-model/single-key posture of the intent-routing task.
"""

from __future__ import annotations

import pytest

from src.agent.llm.pool import LLMPool
from src.agent.llm.sr import DecisionAnswer, DecisionResponse
from src.agent.llm.telemetry import UsageTracker
from src.core.exceptions import LLMError

QUESTIONS = {"intent": {"type": "choice", "instructions": "q", "criteria": {"a": "x"}}}


def _ok_decision() -> DecisionResponse:
    return DecisionResponse(
        model="vllm-sr/d3-ultra",
        answers={
            "intent": DecisionAnswer(
                question_id="intent", type="choice", choice="chitchat"
            )
        },
        usage={"input_tokens": 100, "output_tokens": 4},
    )


class FakeSRClient:
    def __init__(self, outcome: Exception | DecisionResponse | None = None):
        self.outcome = outcome if outcome is not None else _ok_decision()
        self.calls: list[dict] = []

    async def decide(self, state, questions, *, model=None, context=None):
        self.calls.append({"state": state, "model": model})
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome

    async def aclose(self) -> None:
        pass


def _pool(sr_client, tracker, settings) -> LLMPool:
    return LLMPool(
        clients={},
        rings=type("R", (), {"snapshot": lambda self: [], "providers": []})(),
        tracker=tracker,
        settings=settings,
        sr_client=sr_client,
    )


@pytest.fixture
def tracker() -> UsageTracker:
    return UsageTracker()


@pytest.fixture
def make_settings():
    from src.core.config import Settings

    def _factory(**overrides) -> Settings:
        return Settings(
            _env_file=None, environment="test", **overrides
        )

    return _factory


class TestPoolDecide:
    async def test_routes_to_sr_client(self, tracker, make_settings):
        sr = FakeSRClient()
        pool = _pool(sr, tracker, make_settings())
        response = await pool.decide({"latest_message": "hi"}, QUESTIONS)
        assert response.choice_of("intent") == "chitchat"
        assert sr.calls[0]["model"] == "vllm-sr/d3-ultra"

    async def test_failure_raises_for_heuristic_floor(
        self, tracker, make_settings
    ):
        sr = FakeSRClient(LLMError("SR decision call failed: 503 (not_ready)"))
        pool = _pool(sr, tracker, make_settings())
        with pytest.raises(LLMError, match="decision call failed"):
            await pool.decide("state", QUESTIONS)

    async def test_no_sr_client_raises(self, tracker, make_settings):
        pool = _pool(None, tracker, make_settings())
        with pytest.raises(LLMError):
            await pool.decide("state", QUESTIONS)

    async def test_decide_records_telemetry_event(self, tracker, make_settings):
        sr = FakeSRClient()
        pool = _pool(sr, tracker, make_settings())
        await pool.decide("state", QUESTIONS)
        events = tracker.recent_events(10)
        assert events
        event = events[0]
        assert event["task"] == "intent_routing"
        assert event["provider"] == "sr"
        assert event["status"] == "ok"
        assert event["tokens_in"] == 100

    async def test_explicit_model_bypasses_chain(self, tracker, make_settings):
        sr = FakeSRClient()
        pool = _pool(sr, tracker, make_settings())
        await pool.decide("state", QUESTIONS, model="vllm-sr/d3-ultra")
        assert sr.calls[0]["model"] == "vllm-sr/d3-ultra"

    async def test_chain_with_non_sr_model_fails(self, tracker, make_settings):
        sr = FakeSRClient()
        pool = _pool(sr, tracker, make_settings())
        with pytest.raises(LLMError):
            await pool.decide("state", QUESTIONS, model="gemini-3.5-flash-lite")
        assert sr.calls == []
