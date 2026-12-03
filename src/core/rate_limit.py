"""Per-user chat rate limiting — the declarative limit table + enforcer.

Project-Description §5 gives the shape ("a Redis token bucket per IP,
e.g. 20 messages/day, 10/hour"); this module generalizes it to *every
repeatable chat action a user can take*:

====================================  =====================================
Action (limit id)                      Default budget (per user, per day)
====================================  =====================================
``messages``                           20 (plus 10 per hour)
``sessions``                           5
``uploads``                            10
``report_downloads``                   10
``reports``                            3
====================================  =====================================

Design rules, mirroring the transport conventions the app already
established (``services/redis_client.py``):

* **Fixed windows in Redis.** One ``INCR`` per action via
  ``RedisClient.incr_with_ttl`` — the key embeds the window's bucket
  start (``chat:quota:<action>:<user>:<window>:<bucket>``) so counters
  are naturally partitioned per window and the TTL only reaps stale
  buckets. At demo scale (even 100 users × 25 actions/day) this is tens
  of thousands of commands a month against the 500K shared budget.
* **Fail open on outage, by convention.** A degraded
  ``incr_with_ttl`` returns 0 and the action is allowed but logged —
  the same posture the cache layer documents ("a counter that cannot be
  incremented must not silently allow unbounded traffic" is a strict-
  mode concern; the chat quotas choose availability). The one-process
  memory fallback below still bounds abuse when Redis is *not
  configured at all* (local dev, tests).
* **A rejection stops at the first tripped window.** Windows are
  consumed in order (hour before day): a message refused by the hourly
  cap never touches the daily budget, and a message refused by the
  daily cap has only spent its (fast-resetting) hourly unit.
* **Quota visibility.** :meth:`ChatRateLimiter.remaining` powers
  ``GET /api/v1/chat/quota`` so the frontend can disable the send
  button honestly instead of discovering the 429 at submit time.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from src.core.config import Settings
from src.core.exceptions import RateLimitExceededError
from src.core.logging import get_logger
from src.services.redis_client import RedisClient

import redis.asyncio as aioredis

logger = get_logger(__name__)

# Fixed-window spans; counters are keyed by bucket start so a window's
# counter never serves a different window, and TTLs only reap stale ones.
WINDOW_SECONDS = {"hour": 3600, "day": 86400}

# Atomic decrement-with-floor for :meth:`ChatRateLimiter.refund` (N6).
# KEYS[1] = quota counter, ARGV[1] = window TTL seconds. A missing or
# zero counter stays at 0 (a refund can never go negative), and the TTL
# is refreshed only when a decrement actually happened — Redis executes
# the whole script atomically, so concurrent refunds each land exactly
# one decrement.
_REFUND_LUA = """
local current = tonumber(redis.call('GET', KEYS[1]) or '0')
if current <= 0 then
    return 0
end
redis.call('DECR', KEYS[1])
redis.call('EXPIRE', KEYS[1], ARGV[1])
return current - 1
"""


@dataclass(frozen=True)
class LimitSpec:
    """One repeatable action's budget."""

    id: str
    window: str  # "hour" | "day"
    # Settings field whose value is the limit; resolved at enforcement
    # time so a deploy-time env change re-tunes limits without a redeploy
    # of code — the project's configuration philosophy.
    setting: str

    @property
    def ttl_seconds(self) -> int:
        return WINDOW_SECONDS[self.window]


# The whole limit surface, one row per repeatable chat action. Order is
# the enforcement order (messages' hour window first — the fastest one
# to trip and the cheapest to answer).
LIMIT_SPECS: tuple[LimitSpec, ...] = (
    LimitSpec("messages", "hour", "rate_limit_messages_per_hour"),
    LimitSpec("messages", "day", "rate_limit_messages_per_day"),
    LimitSpec("sessions", "day", "rate_limit_sessions_per_day"),
    LimitSpec("uploads", "day", "rate_limit_uploads_per_day"),
    LimitSpec("report_downloads", "day", "rate_limit_report_downloads_per_day"),
    LimitSpec("reports", "day", "rate_limit_reports_per_day"),
)

KNOWN_ACTIONS: tuple[str, ...] = tuple(
    dict.fromkeys(spec.id for spec in LIMIT_SPECS)
)


def _window_start(window: str, now: float) -> int:
    """Bucket-start epoch seconds for a fixed window (UTC-aligned)."""
    span = WINDOW_SECONDS[window]
    return int(now // span * span)


class MemoryQuotaStore:
    """Process-local fixed-window store (used when Redis is not configured).

    On local/test runs this is the only store; on Render it never runs
    (Redis is configured), because a *second* counter next to Redis
    would drift rather than help. Counters are pruned opportunistically
    on write; a restart forgets them, which errs toward availability.
    """

    def __init__(self, *, clock: Any = time.time) -> None:
        self._counts: dict[tuple[str, str, str, int], int] = {}
        self._clock = clock

    def incr(self, key: tuple[str, str, str, int]) -> int:
        now = self._clock()
        stale = [k for k in self._counts if k[3] + 86400 < now]
        for k in stale:
            del self._counts[k]
        self._counts[key] = self._counts.get(key, 0) + 1
        return self._counts[key]

    def peek(self, key: tuple[str, str, str, int]) -> int:
        return self._counts.get(key, 0)

    def reset(self) -> None:
        self._counts.clear()


class ChatRateLimiter:
    """Enforces every :data:`LIMIT_SPECS` row against one user key.

    Redis is authoritative when configured (atomic ``INCR`` via
    ``incr_with_ttl``); the in-memory store serves only Redis-less
    environments. An increment returning a count *above* the limit is
    the rejection signal — fixed-window counters simply keep counting,
    which makes the next window's first check correct.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        redis: RedisClient | None = None,
        memory: MemoryQuotaStore | None = None,
        clock: Any = time.time,
    ) -> None:
        self._settings = settings
        self._redis = redis
        self._memory = memory or MemoryQuotaStore(clock=clock)
        self._clock = clock

    # ------------------------------------------------------------------
    # Enforcement
    # ------------------------------------------------------------------

    def _limit(self, spec: LimitSpec) -> int:
        return max(1, int(getattr(self._settings, spec.setting)))

    def _specs_for(self, action: str) -> list[LimitSpec]:
        specs = [s for s in LIMIT_SPECS if s.id == action]
        if not specs:
            raise ValueError(
                f"Unknown chat action {action!r}; valid: {', '.join(KNOWN_ACTIONS)}"
            )
        return specs

    async def check_and_increment(
        self, action: str, user_key: str
    ) -> dict[str, int]:
        """Raise :class:`RateLimitExceededError` when ``action`` is over
        budget for ``user_key``, else consume one unit of every window.

        Returns the action's remaining budgets (``{window: left}``).
        Windows are consumed in :data:`LIMIT_SPECS` order, so an action
        rejected by its hour window never touches its day window.
        """
        specs = self._specs_for(action)
        now = self._clock()
        remaining: dict[str, int] = {}

        for spec in specs:
            limit = self._limit(spec)
            count = await self._increment(spec, user_key, now)
            if count > limit:
                retry_after = self._seconds_to_reset(spec.window, now)
                logger.info(
                    "chat.rate_limited",
                    action=action,
                    window=spec.window,
                    limit=limit,
                    user_key=user_key,
                )
                raise RateLimitExceededError(
                    f"{'Daily' if spec.window == 'day' else 'Hourly'} limit "
                    f"reached for {action}.",
                    retry_after=retry_after,
                    details={
                        "action": action,
                        "window": spec.window,
                        "limit": limit,
                        "retry_after_seconds": retry_after,
                    },
                )
            remaining[spec.window] = max(0, limit - count)
        return remaining

    async def refund(self, action: str, user_key: str) -> None:
        """Give back one unit of every window (best effort).

        Used when an action was metered but never delivered — a report
        generation whose tool failed outright (L12): the user must not
        lose budget for a report they never received. Never raises past
        a Redis outage (the counter is then already failing open).

        The decrement is atomic (N6): a Lua ``DECR``-with-floor on the
        raw client, so two concurrent refunds cannot both read the same
        count and lose a decrement — the read-then-``SET`` version had
        exactly that race. The script re-applies the window TTL on
        every hit so a refund can never resurrect an expired key (the
        floor check runs first and a missing key short-circuits to 0).
        """
        specs = self._specs_for(action)
        now = self._clock()
        for spec in specs:
            bucket = _window_start(spec.window, now)
            key = self._bucket_key(spec, user_key, bucket)
            if self._redis is not None:
                try:
                    await self._redis.raw.eval(
                        _REFUND_LUA,
                        1,
                        self._redis.namespaced(key),
                        spec.ttl_seconds,
                    )
                except aioredis.RedisError as error:
                    logger.warning(
                        "chat.refund_failed",
                        action=action,
                        window=spec.window,
                        user_key=user_key,
                        error=str(error),
                    )
                    return
            else:
                current = self._memory._counts.get(
                    (spec.id, user_key, spec.window, bucket), 0
                )
                if current > 0:
                    self._memory._counts[
                        (spec.id, user_key, spec.window, bucket)
                    ] = current - 1

    async def remaining(self, action: str, user_key: str) -> dict[str, int]:
        """Remaining budget per window without consuming anything."""
        specs = self._specs_for(action)
        now = self._clock()
        result: dict[str, int] = {}
        for spec in specs:
            current = await self._current_count(spec, user_key, now)
            result[spec.window] = max(0, self._limit(spec) - current)
        return result

    def _seconds_to_reset(self, window: str, now: float) -> int:
        span = WINDOW_SECONDS[window]
        return max(1, span - int(now) % span)

    # ------------------------------------------------------------------
    # Storage (atomic Redis increment; memory only without Redis)
    # ------------------------------------------------------------------

    async def _increment(
        self, spec: LimitSpec, user_key: str, now: float
    ) -> int:
        """Atomically count one action; returns the new count.

        A degraded Redis returns 0 (documented fail-open) — logged by
        the wrapper itself, so a quota outage is visible without being
        fatal.
        """
        bucket = _window_start(spec.window, now)
        if self._redis is not None:
            return await self._redis.incr_with_ttl(
                self._bucket_key(spec, user_key, bucket),
                ttl_seconds=spec.ttl_seconds,
            )
        return self._memory.incr((spec.id, user_key, spec.window, bucket))

    async def _current_count(
        self, spec: LimitSpec, user_key: str, now: float
    ) -> int:
        """The window's current count, read-only (quota badge)."""
        bucket = _window_start(spec.window, now)
        if self._redis is not None:
            raw = await self._redis.get(self._bucket_key(spec, user_key, bucket))
            try:
                return int(raw) if raw is not None else 0
            except (TypeError, ValueError):
                return 0
        return self._memory.peek((spec.id, user_key, spec.window, bucket))

    @staticmethod
    def _bucket_key(spec: LimitSpec, user_key: str, bucket: int) -> str:
        return f"chat:quota:{spec.id}:{user_key}:{spec.window}:{bucket}"


__all__ = [
    "ChatRateLimiter",
    "KNOWN_ACTIONS",
    "LIMIT_SPECS",
    "LimitSpec",
    "MemoryQuotaStore",
    "WINDOW_SECONDS",
]
