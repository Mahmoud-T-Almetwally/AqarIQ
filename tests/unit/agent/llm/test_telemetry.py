"""Tests for usage telemetry (src/agent/llm/telemetry.py)."""

from __future__ import annotations

import pytest
from fakeredis import FakeAsyncRedis

from src.agent.llm.telemetry import (
    ATTEMPT_OK,
    ATTEMPT_RATE_LIMITED,
    CallContext,
    RedisUsageStore,
    UsageEvent,
    UsageTracker,
)
from src.services.redis_client import make_redis_client

# Mirrors conftest.BASE_NOW (kept local: conftest is not importable).
BASE_NOW = 1_795_000_000.0


class TestRecording:
    def test_attempt_dimensions(self, tracker):
        tracker.record_attempt(
            CallContext(task="chat_synthesis", tool="chart_gen"),
            provider="gemini",
            model="gemini-3.5-flash-lite",
            key="gemini-1",
            status=ATTEMPT_OK,
            tokens_in=120,
            tokens_out=30,
        )
        summary = tracker.usage_summary("hour")
        assert summary["totals"]["requests"] == 1
        assert summary["totals"]["ok"] == 1
        assert summary["totals"]["tokens_in"] == 120
        assert {row["value"] for row in summary["by_model"]} == {
            "gemini-3.5-flash-lite"
        }
        assert {row["value"] for row in summary["by_status"]} == {"ok"}
        # Context dims attribute the round-trip.
        assert {row["value"] for row in summary["by_task"]} == {
            "chat_synthesis"
        }
        assert {row["value"] for row in summary["by_tool"]} == {"chart_gen"}

    def test_attempt_without_context_counts_as_direct(self, tracker):
        tracker.record_attempt(
            None, provider="groq", model="qwen/qwen3.8-27b", key=None,
            status=ATTEMPT_RATE_LIMITED,
        )
        summary = tracker.usage_summary("hour")
        assert summary["totals"]["rate_limited"] == 1
        # key=None aggregates under a neutral label, not a crash.
        assert {row["value"] for row in summary["by_key"]} == {"(none)"}
        assert {row["value"] for row in summary["by_task"]} == {"direct"}

    def test_call_totals_without_dim_double_count(self, tracker):
        """A logical call contributes totals + the event ring only — the
        per-user/task dims come from its attempts, never twice."""
        tracker.record_attempt(
            CallContext(task="etl_extraction", tool="extractor", session_id="s-1"),
            provider="groq",
            model="openai/gpt-oss-120b",
            key="groq-1",
            status=ATTEMPT_OK,
            tokens_in=500,
            tokens_out=200,
        )
        tracker.record_call(
            UsageEvent(
                timestamp=tracker._clock(),
                task="etl_extraction",
                status=ATTEMPT_OK,
                latency_ms=900.0,
                provider="groq",
                model="openai/gpt-oss-120b",
                key="groq-1",
                tool="extractor",
                session_id="s-1",
                attempts=1,
                tokens_in=500,
                tokens_out=200,
            )
        )
        summary = tracker.usage_summary("hour")
        assert summary["totals"]["calls"] == 1
        assert summary["totals"]["avg_latency_ms"] == 900.0
        assert summary["totals"]["requests"] == 1  # one attempt, once
        by_task = {row["value"]: row for row in summary["by_task"]}
        assert by_task["etl_extraction"]["requests"] == 1
        by_session = {row["value"]: row for row in summary["by_session"]}
        assert by_session["s-1"]["tokens_in"] == 500
        # Labels the caller never supplied stay absent.
        assert summary["by_user"] == []
        assert summary["by_device"] == []


class TestWindows:
    def test_minute_hour_day_rollover(self, tracker, clock):
        tracker.record_attempt(
            None, provider="groq", model="openai/gpt-oss-20b", key="groq-1",
            status=ATTEMPT_OK, tokens_in=10, tokens_out=5,
        )
        clock.advance(61)  # minute rolls; hour and day do not
        minute = tracker.usage_summary("minute")
        hour = tracker.usage_summary("hour")
        day = tracker.usage_summary("day")
        assert minute["totals"]["requests"] == 0
        assert hour["totals"]["requests"] == 1
        assert day["totals"]["requests"] == 1

        # Advance past the end of the current UTC day (BASE_NOW is
        # 40,000 s into its day): hour and day both roll.
        clock.advance(86400 - (BASE_NOW % 86400) + 1)
        assert tracker.usage_summary("hour")["totals"]["requests"] == 0
        assert tracker.usage_summary("day")["totals"]["requests"] == 0

    def test_window_start_iso_is_utc_aligned(self, tracker, clock):
        summary = tracker.usage_summary("minute")
        assert summary["window_started_at"].endswith("+00:00")


class TestEvents:
    def test_ring_is_bounded_and_newest_first(self, clock):
        tracker = UsageTracker(max_events=3, clock=clock)
        for i in range(5):
            tracker.record_call(
                UsageEvent(
                    timestamp=clock.value,
                    task="chat_synthesis",
                    status=ATTEMPT_OK,
                    latency_ms=float(i),
                    provider="gemini",
                    model="gemini-3.5-flash-lite",
                    key=f"gemini-{i % 2}",
                )
            )
        events = tracker.recent_events(10)
        assert len(events) == 3
        assert [event["latency_ms"] for event in events] == [4.0, 3.0, 2.0]

    def test_event_serialization(self, tracker):
        tracker.record_call(
            UsageEvent(
                timestamp=tracker._clock(),
                task="chat_synthesis",
                status="rate_limited",
                latency_ms=12.5,
                provider="gemini",
                model="gemini-3.5-flash-lite",
                key=None,
                models_tried=("gemini-3.5-flash-lite (llm_rate_limited)",),
                error_code="rate_limited",
            )
        )
        event = tracker.recent_events(1)[0]
        assert event["models_tried"] == [
            "gemini-3.5-flash-lite (llm_rate_limited)"
        ]
        assert event["timestamp"].endswith("+00:00")


class TestCardinalityCap:
    def test_overflow_aggregates_under_other(self, clock):
        tracker = UsageTracker(max_dimension_values=2, clock=clock)
        for i in range(5):
            tracker.record_attempt(
                CallContext(task="chat_synthesis", user_id=f"user-{i}"),
                provider="gemini",
                model="gemini-3.5-flash-lite",
                key=None,
                status=ATTEMPT_OK,
            )
        values = {row["value"] for row in tracker.usage_summary("hour")["by_user"]}
        assert values == {"user-0", "user-1", "(other)"}


class TestQuotaCounters:
    def test_reserve_and_settle(self, tracker):
        tracker.reserve_request("groq", "groq-1", "openai/gpt-oss-20b", 500)
        counts = tracker.quota_counts("groq", "groq-1", "openai/gpt-oss-20b")
        assert counts["minute_requests"] == 1
        assert counts["minute_tokens"] == 500
        tracker.settle_tokens("groq", "groq-1", "openai/gpt-oss-20b", 100)
        counts = tracker.quota_counts("groq", "groq-1", "openai/gpt-oss-20b")
        assert counts["minute_tokens"] == 600

    def test_unseen_combo_reads_zero(self, tracker):
        counts = tracker.quota_counts("gemini", "gemini-9", "gemini-3-flash")
        assert counts["minute_requests"] == 0
        assert counts["day_requests"] == 0

    def test_day_snapshot_round_trip(self, tracker):
        tracker.reserve_request("gemini", "gemini-1", "gemini-4-hydrogen", 100)
        blob = {"entries": tracker.day_snapshot()}
        fresh = UsageTracker(clock=tracker._clock)
        applied = fresh.restore_day_snapshot(blob)
        assert applied == 1
        counts = fresh.quota_counts("gemini", "gemini-1", "gemini-4-hydrogen")
        assert counts["day_requests"] == 1
        assert counts["day_tokens"] == 100

    def test_restore_drops_stale_days(self, tracker):
        blob = {
            "entries": {
                "groq|groq-1|openai/gpt-oss-120b": {
                    "day": "2020-01-01", "requests": 99, "tokens": 999
                }
            }
        }
        assert tracker.restore_day_snapshot(blob) == 0

    def test_restore_max_merges_with_live_counters(self, tracker):
        tracker.reserve_request("groq", "groq-1", "openai/gpt-oss-120b", 10)
        blob = {
            "entries": {
                "groq|groq-1|openai/gpt-oss-120b": {
                    "day": tracker.day_snapshot()[
                        "groq|groq-1|openai/gpt-oss-120b"
                    ]["day"],
                    "requests": 5,
                    "tokens": 50,
                }
            }
        }
        tracker.restore_day_snapshot(blob)
        counts = tracker.quota_counts("groq", "groq-1", "openai/gpt-oss-120b")
        assert counts["day_requests"] == 5  # max(1, 5)
        assert counts["day_tokens"] == 50  # max(10, 50)

    def test_restore_tolerates_garbage(self, tracker):
        assert tracker.restore_day_snapshot({}) == 0
        assert tracker.restore_day_snapshot({"entries": {"x": 1}}) == 0


class TestDimensionQueries:
    def test_dimension_summary(self, tracker):
        tracker.record_attempt(
            CallContext(task="chat_synthesis"),
            provider="gemini",
            model="gemini-3.5-flash-lite",
            key="gemini-1",
            status=ATTEMPT_OK,
        )
        summary = tracker.dimension_summary("model", "minute")
        assert summary["dimension"] == "model"
        assert summary["rows"][0]["value"] == "gemini-3.5-flash-lite"

    def test_unknown_dimension_raises(self, tracker):
        with pytest.raises(ValueError, match="Unknown dimension"):
            tracker.dimension_summary("nope", "hour")

    def test_quota_snapshot_lists_combos(self, tracker):
        tracker.reserve_request("gemini", "gemini-1", "gemini-3-flash", 5)
        rows = tracker.quota_snapshot()
        assert rows == [
            {
                "provider": "gemini",
                "key": "gemini-1",
                "model": "gemini-3-flash",
                "minute_requests": 1,
                "minute_tokens": 5,
                "day_requests": 1,
                "day_tokens": 5,
                "day_id": rows[0]["day_id"],
            }
        ]


class TestRedisStore:
    @pytest.fixture
    def redis_client(self, make_settings):
        return make_redis_client(
            make_settings(redis_url="redis://example:6379/0"),
            client=FakeAsyncRedis(decode_responses=True),
        )

    async def test_flush_then_restore(self, redis_client, tracker):
        tracker.reserve_request("groq", "groq-1", "qwen/qwen3.8-27b", 250)
        store = RedisUsageStore(redis_client)
        await store.flush(tracker)
        fresh = UsageTracker(clock=tracker._clock)
        assert await store.restore(fresh) == 1
        counts = fresh.quota_counts("groq", "groq-1", "qwen/qwen3.8-27b")
        assert counts["day_tokens"] == 250

    async def test_restore_without_blob_is_zero(self, redis_client, tracker):
        store = RedisUsageStore(redis_client)
        assert await store.restore(tracker) == 0

    async def test_restore_with_corrupt_blob_is_zero(self, redis_client, tracker):
        await redis_client.set("llm:usage:daily", "not json at all")
        store = RedisUsageStore(redis_client)
        assert await store.restore(tracker) == 0

    def test_bad_constructor_arguments(self):
        with pytest.raises(ValueError):
            UsageTracker(max_events=-1)
        with pytest.raises(ValueError):
            UsageTracker(max_dimension_values=0)
