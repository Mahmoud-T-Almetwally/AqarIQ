"""Tests for the static quota catalog (src/agent/llm/quotas.py)."""

from __future__ import annotations

import pytest

from src.agent.llm.quotas import (
    GEMINI_QUOTAS,
    GROQ_QUOTAS,
    PROVIDER_GEMINI,
    PROVIDER_GROQ,
    PROVIDER_SR,
    catalog_snapshot,
    day_window,
    quota_for,
    resolve_provider,
    seconds_to_next_minute,
)


class TestCatalog:
    def test_gemini_table_matches_provider_limits_card(self):
        """The verified Nov 2026 Gemini quotas, model for model."""
        by_model = {q.model: q for q in GEMINI_QUOTAS}
        expected = {
            "gemini-4-hydrogen": (5, 250_000, 20),
            "gemini-3.8-flash": (5, 250_000, 20),
            "gemini-3.6-flash": (5, 250_000, 20),
            "gemini-3.5-flash-lite": (15, 250_000, 500),
            "gemini-3.1-flash-lite": (15, 250_000, 500),
            "gemini-3-flash": (5, 250_000, 20),
            "gemini-2.5-flash": (5, 250_000, 20),
            "gemini-2.5-flash-lite": (10, 250_000, 20),
        }
        assert set(by_model) == set(expected)
        for model, (rpm, tpm, rpd) in expected.items():
            quota = by_model[model]
            assert (quota.rpm, quota.tpm, quota.rpd) == (rpm, tpm, rpd)
            assert quota.provider == PROVIDER_GEMINI

    def test_groq_table_matches_provider_limits_card(self):
        """The verified Nov 2026 Groq quotas, model for model."""
        by_model = {q.model: q for q in GROQ_QUOTAS}
        expected = {
            "meta-llama/llama-prompt-guard-2-22m": (30, 15_000, 14_400, 500_000),
            "meta-llama/llama-prompt-guard-2-86m": (30, 15_000, 14_400, 500_000),
            "openai/gpt-oss-120b": (30, 8_000, 1_000, 200_000),
            "openai/gpt-oss-20b": (30, 8_000, 1_000, 200_000),
            "openai/gpt-oss-safeguard-20b": (3, 2_000, 1_000, 200_000),
            "qwen/qwen3.8-27b": (30, 8_000, 1_000, 200_000),
        }
        assert set(by_model) == set(expected)
        for model, (rpm, tpm, rpd, tpd) in expected.items():
            quota = by_model[model]
            assert (quota.rpm, quota.tpm, quota.rpd, quota.tpd) == (rpm, tpm, rpd, tpd)
            assert quota.provider == PROVIDER_GROQ

    def test_catalog_lookup(self):
        assert quota_for("openai/gpt-oss-120b") is not None
        assert quota_for("gemini-3.5-flash-lite") is not None
        assert quota_for("totally-unknown") is None

    def test_snapshot_shape(self):
        snapshot = catalog_snapshot()
        assert set(snapshot) == {"gemini", "groq"}
        assert len(snapshot["gemini"]) == 8
        assert len(snapshot["groq"]) == 6
        assert snapshot["groq"][0]["limits"]["rpm"] == 30


class TestProviderResolution:
    @pytest.mark.parametrize(
        ("model", "provider"),
        [
            ("gemini-3.5-flash-lite", PROVIDER_GEMINI),
            ("gemini-embedding-2", PROVIDER_GEMINI),  # prefix rule
            ("gemini-9-pro", PROVIDER_GEMINI),  # future id, not in catalog
            ("openai/gpt-oss-120b", PROVIDER_GROQ),
            ("meta-llama/llama-prompt-guard-2-22m", PROVIDER_GROQ),
            ("qwen/qwen3.8-27b", PROVIDER_GROQ),
            ("some/new-model", PROVIDER_GROQ),  # slash names default to groq
            ("vllm-sr/d3-turbo", PROVIDER_SR),
            ("vllm-sr/d3-ultra", PROVIDER_SR),
        ],
    )
    def test_resolution(self, model: str, provider: str):
        assert resolve_provider(model) == provider

    def test_unresolvable(self):
        assert resolve_provider("mystery") is None


class TestDayWindows:
    def test_day_ids_differ_across_timezones(self):
        """Gemini resets at midnight Pacific, Groq at midnight UTC —
        around 18:00 UTC the two calendars show different seconds left."""
        now = 1_795_000_000.0  # 2026-11-30 ~18:26 UTC
        gemini = day_window("gemini", now=now)
        groq = day_window("groq", now=now)
        assert gemini.day_id == groq.day_id  # same date in both
        # UTC day ends sooner than the Pacific one.
        assert groq.seconds_left < gemini.seconds_left

    def test_day_rolls_over(self):
        now = 1_795_000_000.0
        first = day_window("groq", now=now)
        same_day = day_window("groq", now=now + 3_600)
        next_day = day_window("groq", now=now + first.seconds_left + 1)
        assert first.day_id == same_day.day_id
        assert next_day.day_id != first.day_id
        assert next_day.seconds_left > 0

    def test_next_minute_boundary(self):
        assert 0.0 < seconds_to_next_minute(now=1_000.0) <= 60.0
        assert seconds_to_next_minute(now=60.0) == 60.0
