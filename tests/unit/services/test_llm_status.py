"""Tests for the per-provider status policy tables (llm_status.py).

Each assertion pins one documented behavior (Gemini / Groq API error
references) to the action the transport executes — the table is the
contract.
"""

from __future__ import annotations

import pytest

from src.services.llm_status import (
    DISABLE_KEY,
    FAIL,
    RETRY_SAME_KEY,
    ROTATE_KEY,
    SWITCH_MODEL,
    policies_snapshot,
    status_policy,
)


class TestGeminiPolicies:
    @pytest.mark.parametrize(
        ("status", "action"),
        [
            (400, FAIL),
            (401, DISABLE_KEY),
            (402, FAIL),
            (403, DISABLE_KEY),
            (404, SWITCH_MODEL),
            (408, RETRY_SAME_KEY),
            (409, RETRY_SAME_KEY),
            (422, FAIL),
            (429, ROTATE_KEY),
            (500, RETRY_SAME_KEY),
            (501, SWITCH_MODEL),
            (502, RETRY_SAME_KEY),
            (503, SWITCH_MODEL),
            (504, RETRY_SAME_KEY),
        ],
    )
    def test_documented_status(self, status: int, action: str) -> None:
        assert status_policy("gemini", status).action == action

    def test_503_reason_matches_docs(self) -> None:
        decision = status_policy("gemini", 503)
        assert decision.reason == "service_unavailable"
        assert decision.switches_model
        assert not decision.switches_key

    def test_429_rotates_key_not_model(self) -> None:
        decision = status_policy("gemini", 429)
        assert decision.switches_key
        assert not decision.switches_model

    def test_unknown_5xx_is_retryable(self) -> None:
        assert status_policy("gemini", 599).action == RETRY_SAME_KEY

    def test_unknown_4xx_is_terminal(self) -> None:
        assert status_policy("gemini", 418).action == FAIL


class TestGroqPolicies:
    @pytest.mark.parametrize(
        ("status", "action"),
        [
            (400, FAIL),
            (401, DISABLE_KEY),
            (403, DISABLE_KEY),
            (404, SWITCH_MODEL),
            (413, SWITCH_MODEL),
            (422, FAIL),
            (429, ROTATE_KEY),
            (500, RETRY_SAME_KEY),
            (502, RETRY_SAME_KEY),
            (503, SWITCH_MODEL),
            (504, RETRY_SAME_KEY),
        ],
    )
    def test_documented_status(self, status: int, action: str) -> None:
        assert status_policy("groq", status).action == action

    def test_413_switches_model(self) -> None:
        # Groq's request_too_large: re-keying cannot shrink the body.
        decision = status_policy("groq", 413)
        assert decision.action == SWITCH_MODEL
        assert decision.reason == "request_too_large"


class TestSnapshot:
    def test_both_providers_exposed(self) -> None:
        snapshot = policies_snapshot()
        assert set(snapshot) == {"gemini", "groq"}
        assert snapshot["gemini"][429]["action"] == ROTATE_KEY
        assert snapshot["groq"][503]["action"] == SWITCH_MODEL
