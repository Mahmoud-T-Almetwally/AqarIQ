"""Tests for the multi-account key ring (src/agent/llm/keys.py)."""

from __future__ import annotations

import pytest

from src.agent.llm.keys import APIKey, KeyRing, KeyRingSet
from src.core.exceptions import LLMRateLimitError

LITE = "gemini-3.5-flash-lite"  # 15 RPM / 250K TPM / 500 RPD
FLAGSHIP = "gemini-4-hydrogen"  # 5 RPM / 250K TPM / 20 RPD
GROQ_BIG = "openai/gpt-oss-120b"  # 30 RPM / 8K TPM / 1K RPD / 200K TPD


class TestConstruction:
    def test_aliases_follow_position(self, make_ring):
        ring = make_ring("gemini", ["a", "b", "c"])
        assert ring.aliases == ["gemini-1", "gemini-2", "gemini-3"]
        assert ring.size == 3

    def test_blank_and_duplicate_values_are_dropped(self, make_ring):
        ring = make_ring("groq", ["a", "", "a", "b"])
        # Aliases follow the filtered sequence (no gaps for the dashboard).
        assert ring.aliases == ["groq-1", "groq-2"]
        assert ring.key_by_alias("groq-1").value == "a"
        assert ring.key_by_alias("groq-2").value == "b"

    def test_empty_ring(self, make_ring):
        ring = make_ring("gemini", [])
        assert ring.size == 0

    def test_invalid_safety_factor(self):
        with pytest.raises(ValueError):
            KeyRing("gemini", ["a"], safety_factor=0.0)
        with pytest.raises(ValueError):
            KeyRing("gemini", ["a"], safety_factor=1.5)

    def test_from_settings_builds_both_providers(self, make_settings, tracker):
        from pydantic import SecretStr

        settings = make_settings(
            gemini_api_keys=[SecretStr("g1"), SecretStr("g2")],
            groq_api_key=SecretStr("q1"),
        )
        rings = KeyRingSet.from_settings(settings, tracker=tracker)
        assert rings.get("gemini").size == 2
        assert rings.get("groq").size == 1
        assert rings.providers == ["gemini", "groq"]
        assert bool(rings) is True

    def test_from_settings_without_any_key(self, make_settings):
        rings = KeyRingSet.from_settings(make_settings())
        assert rings.get("gemini").size == 0
        assert rings.get("groq").size == 0
        assert bool(rings) is False


class TestRotation:
    def test_acquires_spread_across_keys(self, make_ring, tracker):
        """Least-utilized-first: N keys absorb N requests evenly, not
        left-to-right — maximizing the aggregate RPM pool."""
        ring = make_ring("gemini", ["k1", "k2", "k3"], tracker=tracker)
        aliases = [ring.acquire(LITE).key.alias for _ in range(6)]
        assert aliases == [
            "gemini-1", "gemini-2", "gemini-3",
            "gemini-1", "gemini-2", "gemini-3",
        ]

    def test_single_key_ring_always_returns_that_key(self, make_ring, tracker):
        ring = make_ring("groq", ["only"], tracker=tracker)
        for _ in range(5):
            assert ring.acquire(GROQ_BIG).key.alias == "groq-1"

    def test_reservation_counts_toward_admission(self, make_ring, tracker):
        """Reserved requests (in-flight) count immediately: concurrent
        callers cannot collectively overshoot RPM."""
        ring = make_ring("gemini", ["k1"], tracker=tracker, safety_factor=1.0)
        for _ in range(5):  # FLAGSHIP rpm = 5
            ring.acquire(FLAGSHIP)
        with pytest.raises(LLMRateLimitError) as exc_info:
            ring.acquire(FLAGSHIP)
        assert exc_info.value.retry_after is not None
        assert 0 < exc_info.value.retry_after <= 60  # minute window

    def test_safety_factor_reduces_effective_limit(self, make_ring, tracker):
        ring = make_ring("gemini", ["k1"], tracker=tracker, safety_factor=0.5)
        for _ in range(2):  # 0.5 × rpm 5 → 2 requests
            ring.acquire(FLAGSHIP)
        with pytest.raises(LLMRateLimitError):
            ring.acquire(FLAGSHIP)

    def test_tpm_admission_blocks_oversized_request(self, make_ring, tracker):
        """Groq's 8K TPM: an estimated 8.5K-token request cannot fit."""
        ring = make_ring("groq", ["k1"], tracker=tracker)
        with pytest.raises(LLMRateLimitError) as exc_info:
            ring.acquire(GROQ_BIG, est_tokens=8_500)
        # Token windows release at the next minute boundary.
        assert 0 < exc_info.value.retry_after <= 60

    def test_rpd_exhaustion_reports_day_reset(self, make_ring, tracker, clock):
        ring = make_ring("gemini", ["k1"], tracker=tracker)
        # Burn the 20 RPD budget in minute-sized batches (RPM=5 binds first
        # within any single minute, so the windows must roll between them).
        for _ in range(4):
            for _ in range(5):
                ring.acquire(FLAGSHIP)
            clock.advance(61)
        with pytest.raises(LLMRateLimitError) as exc_info:
            ring.acquire(FLAGSHIP)
        # Day-scale retry: the provider-day (Pacific) rollover, so far
        # more than a minute away.
        assert exc_info.value.retry_after > 60

    def test_minute_window_rolls_and_admits_again(
        self, make_ring, tracker, clock
    ):
        ring = make_ring("gemini", ["k1"], tracker=tracker)
        for _ in range(5):
            ring.acquire(FLAGSHIP)
        with pytest.raises(LLMRateLimitError):
            ring.acquire(FLAGSHIP)
        clock.advance(61)  # past the minute boundary
        assert ring.acquire(FLAGSHIP).key.alias == "gemini-1"

    def test_unmanaged_model_has_no_local_limits(self, make_ring, tracker):
        ring = make_ring("sr", ["k1"], tracker=tracker)
        for _ in range(100):
            ring.acquire("vllm-sr/d3-turbo")

    def test_header_reported_remaining_blocks_key(self, make_ring, tracker):
        """Provider-reported x-ratelimit-remaining wins over our local
        (lagging) counters."""
        ring = make_ring("gemini", ["k1", "k2"], tracker=tracker)
        lease = ring.acquire(LITE)
        lease.quota.remaining_tokens = 10  # tiny remainder reported
        # Key 1 cannot fit a 100-token request anymore; key 2 can.
        next_lease = ring.acquire(LITE, est_tokens=100)
        assert next_lease.key.alias == "gemini-2"


class TestCooldowns:
    def test_429_cooldown_skips_key(self, make_ring, tracker):
        ring = make_ring("gemini", ["k1", "k2"], tracker=tracker)
        first = ring.acquire(LITE)
        first.quota.mark_exhausted(60.0)  # provider 429 on key 1
        second = ring.acquire(LITE)
        assert second.key.alias == "gemini-2"

    def test_all_keys_cooling_raises_with_retry_hint(self, make_ring, tracker):
        ring = make_ring("gemini", ["k1"], tracker=tracker)
        ring.acquire(LITE).quota.mark_exhausted(45.0)
        with pytest.raises(LLMRateLimitError) as exc_info:
            ring.acquire(LITE)
        assert 0 < exc_info.value.retry_after <= 45

    def test_mark_key_failed_disables_across_models(self, make_ring, tracker):
        """An auth-dead key is disabled provider-wide, not per model."""
        ring = make_ring("gemini", ["k1", "k2"], tracker=tracker)
        lease = ring.acquire(LITE)
        ring.mark_key_failed(lease)
        assert ring.acquire(LITE).key.alias == "gemini-2"
        assert ring.acquire(FLAGSHIP).key.alias == "gemini-2"

    def test_auth_failure_expires(self, make_ring, tracker, clock):
        from src.agent.llm.keys import AUTH_FAILURE_COOLDOWN_SECONDS

        ring = make_ring("gemini", ["k1"], tracker=tracker)
        lease = ring.acquire(LITE)
        ring.mark_key_failed(lease, cooldown=10)
        with pytest.raises(LLMRateLimitError):
            ring.acquire(LITE)
        clock.advance(11)
        assert ring.acquire(LITE).key.alias == "gemini-1"
        assert AUTH_FAILURE_COOLDOWN_SECONDS == 3_600


class TestSettlement:
    def test_settle_corrects_token_estimate(self, make_ring, tracker):
        ring = make_ring("groq", ["k1"], tracker=tracker)
        lease = ring.acquire(GROQ_BIG, est_tokens=1_000)
        ring.settle(lease, tokens_in=700, tokens_out=200)  # actual 900
        counts = tracker.quota_counts("groq", "groq-1", GROQ_BIG)
        assert counts["minute_tokens"] == 900
        assert counts["day_tokens"] == 900

    def test_settle_clamps_at_zero_on_rollover(self, make_ring, tracker, clock):
        ring = make_ring("groq", ["k1"], tracker=tracker)
        lease = ring.acquire(GROQ_BIG, est_tokens=1_000)
        clock.advance(120)  # minute rolled: estimate lives in the old window
        ring.settle(lease, tokens_in=100, tokens_out=0)
        counts = tracker.quota_counts("groq", "groq-1", GROQ_BIG)
        assert counts["minute_tokens"] == 0  # clamped, never negative


class TestSnapshot:
    def test_snapshot_reports_health_and_limits(self, make_ring, tracker):
        ring = make_ring("gemini", ["k1", "k2"], tracker=tracker)
        ring.acquire(LITE)
        snapshot = ring.snapshot()
        assert snapshot["provider"] == "gemini"
        assert snapshot["keys_configured"] == 2
        keys = {key["alias"]: key for key in snapshot["keys"]}
        assert keys["gemini-1"]["status"] == "available"
        lite = keys["gemini-1"]["models"][0]
        assert lite["model"] == LITE
        assert lite["limits"] == {"rpm": 15, "tpm": 250_000, "rpd": 500}
        assert lite["usage"]["minute_requests"] == 1
        # Key 2 was examined as an acquire candidate, so its per-model
        # entry exists — reporting zero usage (an honest dashboard view).
        gemini_2 = {m["model"]: m for m in keys["gemini-2"]["models"]}
        assert gemini_2[LITE]["usage"]["minute_requests"] == 0

    def test_snapshot_shows_disabled_key(self, make_ring, tracker):
        ring = make_ring("gemini", ["k1"], tracker=tracker)
        ring.mark_key_failed(ring.acquire(LITE))
        key = ring.snapshot()["keys"][0]
        assert key["status"] == "disabled"
        assert key["retry_in_seconds"] > 0


class TestKeyObject:
    def test_api_key_is_frozen(self):
        key = APIKey(provider="gemini", alias="gemini-1", value="v", index=0)
        with pytest.raises(Exception):
            key.value = "other"  # type: ignore[misc]

    def test_key_by_alias(self, make_ring):
        ring = make_ring("gemini", ["a", "b"])
        assert ring.key_by_alias("gemini-2").value == "b"
        assert ring.key_by_alias("gemini-9") is None
