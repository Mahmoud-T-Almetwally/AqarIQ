"""Shared fixtures for the agent/LLM unit tests.

A controllable clock keeps every fixed-window counter deterministic:
tests set ``clock.value``, record activity, then advance it past a
window boundary to assert the rollover semantics.
"""

from __future__ import annotations

from typing import Callable

import pytest

from src.agent.llm.keys import KeyRing
from src.agent.llm.telemetry import UsageTracker

# 2026-11-30T18:00:00Z — well inside both a UTC hour and the UTC day.
BASE_NOW = 1_795_000_000.0


class FakeClock:
    """Mutable time source: tests advance it explicitly."""

    def __init__(self, value: float = BASE_NOW) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def tracker(clock: FakeClock) -> UsageTracker:
    return UsageTracker(clock=clock)


@pytest.fixture
def make_ring(
    clock: FakeClock,
) -> Callable[..., KeyRing]:
    """Ring factory bound to the fake clock (tracker optional)."""

    def _factory(
        provider: str,
        values: list[str],
        *,
        tracker: UsageTracker | None = None,
        safety_factor: float = 1.0,
    ) -> KeyRing:
        return KeyRing(
            provider,
            values,
            tracker=tracker,
            safety_factor=safety_factor,
            clock=clock,
        )

    return _factory
