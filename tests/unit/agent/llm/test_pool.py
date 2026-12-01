"""Tests for the failover pool (src/agent/llm/pool.py).

Fake clients (duck-typed) exercise the pool's orchestration — chain
resolution, failover, telemetry events, error aggregation — while the
real client's ring behavior is covered in test_llm_client.py.
"""

from __future__ import annotations

import pytest

from src.agent.llm.keys import KeyRingSet
from src.agent.llm.pool import LLMPool, make_llm_stack
from src.agent.llm.telemetry import UsageTracker
from src.core.exceptions import LLMError, LLMRateLimitError, LLMTimeoutError
from src.services.llm_client import LLMResponse

MESSAGES = [{"role": "user", "content": "شقة في القاهرة الجديدة"}]


@pytest.fixture
def tracker() -> UsageTracker:
    """Real-clock tracker: the pool stamps events with ``time.time()``,
    so window summaries must be read on the same clock."""
    return UsageTracker()


class FakeClient:
    """Scripted stand-in for an LLMClient bound to one provider."""

    def __init__(self, provider: str, script: dict[str, Exception | LLMResponse]):
        self.provider = provider
        self.script = script
        self.calls: list[dict] = []

    async def chat(self, messages, *, model=None, temperature=0.0,
                   max_tokens=None, response_json=False, context=None):
        self.calls.append({"model": model, "context": context})
        outcome = self.script[model]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def aclose(self) -> None:
        pass


def _ok(provider: str, model: str, content: str = "تم") -> LLMResponse:
    return LLMResponse(
        content=content,
        model=model,
        provider=provider,
        usage={"prompt_tokens": 10, "completion_tokens": 4},
        key=f"{provider}-1",
        attempts=1,
    )


def _pool(clients, tracker, settings) -> LLMPool:
    return LLMPool(
        clients=clients, rings=KeyRingSet(), tracker=tracker, settings=settings
    )


class TestHappyPath:
    async def test_first_model_answers(self, tracker, make_settings):
        client = FakeClient(
            "gemini",
            {"gemini-3.5-flash-lite": _ok("gemini", "gemini-3.5-flash-lite")},
        )
        pool = _pool({"gemini": client}, tracker, make_settings())
        response = await pool.chat(
            MESSAGES, task="chat_synthesis", tool="db_search",
            user_id="u-1", device_id="d-1", session_id="s-1",
        )
        assert response.content == "تم"
        assert client.calls[0]["model"] == "gemini-3.5-flash-lite"
        assert client.calls[0]["context"].task == "chat_synthesis"
        assert client.calls[0]["context"].user_id == "u-1"
        (event,) = tracker.recent_events(1)
        assert event["status"] == "ok"
        assert event["model"] == "gemini-3.5-flash-lite"
        assert event["key"] == "gemini-1"
        assert event["models_tried"] == []
        assert event["tokens_in"] == 10
        assert event["user_id"] == "u-1"
        assert event["tool"] == "db_search"
        summary = tracker.usage_summary("hour")
        assert summary["totals"]["calls"] == 1
        # Per-user/tool attribution flows from the *client's* attempt
        # records (covered by the real-client ring tests); the pool
        # contributes the logical-call totals and the event itself.

    async def test_explicit_model_bypasses_the_chain(self, tracker, make_settings):
        client = FakeClient(
            "groq", {"qwen/qwen3.8-27b": _ok("groq", "qwen/qwen3.8-27b")}
        )
        pool = _pool({"groq": client}, tracker, make_settings())
        response = await pool.chat(MESSAGES, task="chat_synthesis",
                                   model="qwen/qwen3.8-27b")
        assert response.model == "qwen/qwen3.8-27b"


class TestFailover:
    async def test_rate_limited_model_falls_through(self, tracker, make_settings):
        gemini = FakeClient(
            "gemini",
            {"gemini-3.5-flash-lite": LLMRateLimitError(retry_after=60),
             "gemini-3.1-flash-lite": LLMRateLimitError(retry_after=60)},
        )
        groq = FakeClient(
            "groq", {"openai/gpt-oss-120b": _ok("groq", "openai/gpt-oss-120b")}
        )
        pool = _pool({"gemini": gemini, "groq": groq}, tracker, make_settings())
        response = await pool.chat(MESSAGES, task="chat_synthesis")
        assert response.provider == "groq"
        (event,) = tracker.recent_events(1)
        assert event["status"] == "ok"
        assert len(event["models_tried"]) == 2  # both Gemini tiers failed first

    async def test_all_models_rate_limited(self, tracker, make_settings):
        gemini = FakeClient(
            "gemini",
            {m: LLMRateLimitError(retry_after=60) for m in
             ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")},
        )
        groq = FakeClient(
            "groq",
            {m: LLMRateLimitError(retry_after=60) for m in
             ("openai/gpt-oss-120b", "qwen/qwen3.8-27b")},
        )
        pool = _pool({"gemini": gemini, "groq": groq}, tracker, make_settings())
        with pytest.raises(LLMError, match="all models failed"):
            await pool.chat(MESSAGES, task="chat_synthesis")
        (event,) = tracker.recent_events(1)
        assert event["status"] == "rate_limited"
        assert len(event["models_tried"]) == 4

    async def test_mixed_failures_aggregate_as_error(self, tracker, make_settings):
        gemini = FakeClient(
            "gemini",
            {"gemini-3.5-flash-lite": LLMTimeoutError("slow"),
             "gemini-3.1-flash-lite": LLMError("boom")},
        )
        groq = FakeClient(
            "groq",
            {"openai/gpt-oss-120b": LLMRateLimitError(retry_after=30),
             "qwen/qwen3.8-27b": LLMError("nope")},
        )
        pool = _pool({"gemini": gemini, "groq": groq}, tracker, make_settings())
        with pytest.raises(LLMError) as exc_info:
            await pool.chat(MESSAGES, task="chat_synthesis")
        models = exc_info.value.details["models"]
        assert {entry["error"] for entry in models} == {
            "llm_timeout", "llm_error", "llm_rate_limited", "llm_error"
        }
        (event,) = tracker.recent_events(1)
        assert event["status"] == "error"

    async def test_missing_provider_client_is_unavailable(
        self, tracker, make_settings
    ):
        # intent_routing's provider (sr) has no client configured.
        pool = _pool({}, tracker, make_settings())
        with pytest.raises(LLMError, match="all models failed"):
            await pool.chat(MESSAGES, task="intent_routing")
        (event,) = tracker.recent_events(1)
        assert event["status"] == "unavailable"

    async def test_unknown_task_raises_immediately(self, tracker, make_settings):
        pool = _pool({}, tracker, make_settings())
        with pytest.raises(ValueError, match="Unknown task profile"):
            await pool.chat(MESSAGES, task="nope")


class TestStackFactory:
    def test_partial_stack_from_plurals(self, make_settings):
        from pydantic import SecretStr

        settings = make_settings(
            gemini_api_keys=[SecretStr("g1"), SecretStr("g2")],
            groq_api_key=SecretStr("q1"),
        )
        stack = make_llm_stack(settings)
        assert stack.pool is not None
        assert sorted(stack.pool.clients) == ["gemini", "groq"]
        assert stack.rings.get("gemini").size == 2
        assert stack.rings.get("groq").size == 1
        # Gemini client runs in ring mode (no single key).
        gemini_client = stack.pool.clients["gemini"]
        assert gemini_client._key_ring is not None
        assert gemini_client._key_ring.size == 2
        assert stack.tracker is stack.pool.tracker

    def test_singular_keys_still_form_one_key_rings(self, make_settings):
        from pydantic import SecretStr

        settings = make_settings(
            gemini_api_key=SecretStr("g"),
            groq_api_key=SecretStr("q"),
        )
        stack = make_llm_stack(settings)
        assert stack.rings.get("gemini").size == 1
        assert stack.rings.get("groq").size == 1

    def test_no_credentials_yields_empty_pool_with_live_tracker(
        self, make_settings
    ):
        stack = make_llm_stack(make_settings())
        assert stack.pool is None
        assert isinstance(stack.tracker, UsageTracker)
        assert stack.rings.get("gemini").size == 0
        # The tracker still serves the usage API (empty, not broken).
        assert stack.tracker.usage_summary("hour")["totals"]["requests"] == 0

    async def test_stack_aclose(self, make_settings):
        from pydantic import SecretStr

        stack = make_llm_stack(
            make_settings(gemini_api_key=SecretStr("g"))
        )
        await stack.aclose()  # closes owned clients without error


class TestEventRecord:
    async def test_event_shape_matches_api_contract(
        self, tracker, make_settings
    ):
        groq = FakeClient(
            "groq", {"openai/gpt-oss-120b": _ok("groq", "openai/gpt-oss-120b")}
        )
        gemini = FakeClient(
            "gemini",
            {"gemini-3.5-flash-lite": LLMRateLimitError(retry_after=60),
             "gemini-3.1-flash-lite": LLMRateLimitError(retry_after=60)},
        )
        pool = _pool({"gemini": gemini, "groq": groq}, tracker, make_settings())
        response = await pool.chat(MESSAGES, task="chat_synthesis", user_id="u-9")
        assert response.provider == "groq"
        (event,) = tracker.recent_events(1)
        for key in (
            "timestamp", "task", "status", "latency_ms", "provider", "model",
            "key", "tool", "user_id", "device_id", "session_id", "attempts",
            "tokens_in", "tokens_out", "models_tried", "error_code",
        ):
            assert key in event
        assert event["user_id"] == "u-9"
