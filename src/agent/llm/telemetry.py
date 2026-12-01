"""LLM usage telemetry — per model, per key, per task, per user/device/tool.

This module is the "groundwork" observability layer for the agent
architecture (Project-Description §4, §5): every chat-completion attempt
the service issues is counted here along the dimensions the future
dashboard needs, and every *logical* call (one user turn, possibly with
failover across several models and keys) is recorded as an event.

Design, driven by the free-tier constraints:

* **Counters live in memory.** The API runs one process on Render, so
  process state is the whole live truth (the same argument
  ``services/rate_limit.py`` makes). Reads for the dashboard are then
  free — no Redis commands, no Neon wake-ups, no latency.
* **Only daily quota counters are persisted**, as a single JSON blob in
  Upstash flushed every ``llm_telemetry_flush_seconds`` and on graceful
  shutdown. Upstash's 500 K commands/month is a shared budget (cache
  reads live there too), so the flush is one ``SET`` per interval, not a
  per-request write. The blob survives Render's daily restarts so RPD /
  TPD admission control does not reset to zero on every deploy; it is
  *per-process*, so a concurrent ETL run on GitHub Actions writes its
  own blob — a rare, documented, self-correcting overlap (provider 429s
  and their cooldowns are the ground truth either way).
* **Fixed windows, UTC.** minute (RPM/TPM admission), hour and day
  (dashboard). Daily *quota* windows follow the provider's reset
  timezone (Gemini: midnight Pacific; Groq: midnight UTC) via
  :mod:`src.agent.llm.quotas`; the dashboard's day is the UTC calendar
  day. Window buckets reset lazily on write and read as zero when stale,
  so nothing needs a background pruning job.
* **Bounded cardinality.** Per dimension, at most
  ``llm_telemetry_max_dimension_values`` distinct values are tracked;
  overflow aggregates under ``"(other)"`` so a flood of anonymous
  session ids cannot grow memory without bound.
* **Privacy.** ``user_id`` / ``device_id`` / ``session_id`` are opaque
  labels supplied by the caller (the chat API will pass a hashed IP or a
  client-generated device id); raw PII must never be routed through
  telemetry, mirroring the project-wide LLM privacy stance (§8).
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Literal

from src.agent.llm.quotas import QuotaWindows, day_window
from src.core.logging import get_logger
from src.services.redis_client import RedisClient

logger = get_logger(__name__)

# Attempt outcomes (the vocabulary of the "status" dimension).
ATTEMPT_OK = "ok"
ATTEMPT_RATE_LIMITED = "rate_limited"
ATTEMPT_TIMEOUT = "timeout"
ATTEMPT_AUTH_ERROR = "auth_error"
ATTEMPT_ERROR = "error"
ATTEMPT_UNAVAILABLE = "unavailable"

# Task label used when a client is called directly (no pool context) —
# e.g. the ETL extractor's batched calls.
TASK_DIRECT = "direct"

WindowKind = Literal["minute", "hour", "day"]
_WINDOW_SECONDS: dict[str, int] = {"minute": 60, "hour": 3_600, "day": 86_400}

# Dimensions written per *attempt* (one HTTP round-trip) and per *call*
# (one logical pool invocation), respectively.
_ATTEMPT_DIMS = ("model", "provider", "key", "status")
_CALL_DIMS = ("task", "tool", "user", "device", "session")
ALL_DIMENSIONS = (*_ATTEMPT_DIMS, *_CALL_DIMS)

_OVERFLOW_VALUE = "(other)"


def _window_index(kind: str, now: float) -> int:
    return int(now // _WINDOW_SECONDS[kind])


def _window_start_iso(kind: str, now: float) -> str:
    started = _window_index(kind, now) * _WINDOW_SECONDS[kind]
    return datetime.fromtimestamp(started, tz=timezone.utc).isoformat()


@dataclass(frozen=True)
class CallContext:
    """Who asked, for what, through which agent tool.

    ``task`` is a :mod:`src.agent.llm.routing` task profile name;
    ``tool`` is the agent tool that triggered the call (``db_search``,
    ``chart_gen``, …); ``user_id`` / ``device_id`` / ``session_id`` are
    opaque caller-supplied labels.
    """

    task: str = "chat_synthesis"
    tool: str | None = None
    user_id: str | None = None
    device_id: str | None = None
    session_id: str | None = None

    def as_dict(self) -> dict[str, str | None]:
        return {
            "task": self.task,
            "tool": self.tool,
            "user_id": self.user_id,
            "device_id": self.device_id,
            "session_id": self.session_id,
        }


@dataclass(frozen=True)
class UsageEvent:
    """One logical LLM call: attempts, failovers, latency, tokens."""

    timestamp: float
    task: str
    status: str
    latency_ms: float
    provider: str
    model: str
    key: str | None
    tool: str | None = None
    user_id: str | None = None
    device_id: str | None = None
    session_id: str | None = None
    attempts: int | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    models_tried: tuple[str, ...] = ()
    error_code: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "timestamp": datetime.fromtimestamp(
                self.timestamp, tz=timezone.utc
            ).isoformat(),
            "task": self.task,
            "status": self.status,
            "latency_ms": round(self.latency_ms, 1),
            "provider": self.provider,
            "model": self.model,
            "key": self.key,
            "tool": self.tool,
            "user_id": self.user_id,
            "device_id": self.device_id,
            "session_id": self.session_id,
            "attempts": self.attempts,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "models_tried": list(self.models_tried),
            "error_code": self.error_code,
        }


@dataclass
class _Bucket:
    """One dimension value inside one window kind."""

    index: int = -1
    requests: int = 0
    ok: int = 0
    tokens_in: int = 0
    tokens_out: int = 0

    def roll(self, index: int) -> None:
        """Reset the bucket when its window has rolled over."""
        if self.index != index:
            self.index = index
            self.requests = 0
            self.ok = 0
            self.tokens_in = 0
            self.tokens_out = 0

    def add(self, *, request: int, ok: int, tokens_in: int, tokens_out: int) -> None:
        self.requests += request
        self.ok += ok
        self.tokens_in += tokens_in
        self.tokens_out += tokens_out


@dataclass
class _CallTotals:
    """Logical-call totals for one window kind (latency lives here)."""

    index: int = -1
    calls: int = 0
    latency_ms_sum: float = 0.0

    def roll(self, index: int) -> None:
        if self.index != index:
            self.index = index
            self.calls = 0
            self.latency_ms_sum = 0.0


class UsageTracker:
    """In-memory usage telemetry with lazy fixed windows.

    All mutation happens on the event loop (single-process service), so
    no locks. A ``clock`` callable is injectable for deterministic tests.
    """

    def __init__(
        self,
        *,
        max_events: int = 500,
        max_dimension_values: int = 256,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if max_events < 0:
            raise ValueError("max_events must be >= 0")
        if max_dimension_values < 1:
            raise ValueError("max_dimension_values must be >= 1")
        self._clock = clock
        self._max_dimension_values = max_dimension_values
        # (provider, key_alias, model) -> admission windows
        self._quota_windows: dict[tuple[str, str, str], QuotaWindows] = {}
        # dim -> value -> window kind -> bucket
        self._dims: dict[str, dict[str, dict[str, _Bucket]]] = {
            name: {} for name in ALL_DIMENSIONS
        }
        # window kind -> attempt totals
        self._attempt_totals: dict[str, _Bucket] = {}
        # window kind -> logical-call totals
        self._call_totals: dict[str, _CallTotals] = {}
        self._events: deque[UsageEvent] = deque(maxlen=max_events or None)

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record_attempt(
        self,
        context: CallContext | None,
        *,
        provider: str,
        model: str,
        key: str | None,
        status: str,
        tokens_in: int = 0,
        tokens_out: int = 0,
    ) -> None:
        """Count one provider round-trip along every dimension.

        Called by the LLM client (via its tracker hook) for every HTTP
        attempt — successes, 429s, timeouts and hard errors alike — so
        ``by_model`` / ``by_key`` reflect what the *provider* saw, which
        is what its quotas meter. The caller's context attributes the
        round-trip: task / tool / user / device / session labels land in
        the same rollups, giving the dashboard per-user and per-tool
        request counts per model. ``context`` may be ``None`` for direct
        client calls (the ETL extractor); those count under task
        ``"direct"``.
        """
        now = self._clock()
        ok = 1 if status == ATTEMPT_OK else 0
        values: dict[str, str] = {
            "model": model,
            "provider": provider,
            "key": key or "(none)",
            "status": status,
            "task": context.task if context is not None else TASK_DIRECT,
        }
        if context is not None:
            if context.tool:
                values["tool"] = context.tool
            if context.user_id:
                values["user"] = context.user_id
            if context.device_id:
                values["device"] = context.device_id
            if context.session_id:
                values["session"] = context.session_id
        for dim, value in values.items():
            self._add_to_dimension(dim, value, now, request=1, ok=ok,
                                   tokens_in=tokens_in, tokens_out=tokens_out)
        for kind in _WINDOW_SECONDS:
            bucket = self._rolled(self._attempt_totals, kind, now, _Bucket)
            bucket.add(request=1, ok=ok, tokens_in=tokens_in, tokens_out=tokens_out)

    def record_call(self, event: UsageEvent) -> None:
        """Record one logical call: totals, average latency and the event.

        Deliberately writes no dimension rollups — every dimension is
        already attributed per round-trip by :meth:`record_attempt`;
        writing them again here would double-count ``by_task`` /
        ``by_user``. The event ring keeps the per-call detail (failover
        chain, latency, final key) for the activity feed.
        """
        now = event.timestamp
        for kind in _WINDOW_SECONDS:
            totals = self._rolled(self._call_totals, kind, now, _CallTotals)
            totals.calls += 1
            totals.latency_ms_sum += event.latency_ms
        self._events.append(event)

    # ------------------------------------------------------------------
    # Quota admission counters (key ring integration)
    # ------------------------------------------------------------------

    def quota_counts(
        self, provider: str, key: str, model: str
    ) -> dict[str, Any]:
        """Current-window admission counters for (provider, key, model).

        Read-only: stale windows read as zero without being reset.
        """
        windows = self._quota_windows.get((provider, key, model))
        now = self._clock()
        minute = _window_index("minute", now)
        day = day_window(provider, now=now)
        if windows is None:
            return QuotaWindows().effective(minute, day.day_id)
        return windows.effective(minute, day.day_id)

    def reserve_request(
        self, provider: str, key: str, model: str, est_tokens: int
    ) -> None:
        """Reserve one request (+ token estimate) for admission control.

        Called when a key ring hands out a key: the request count is
        incremented *before* the HTTP call so concurrent in-flight
        requests cannot collectively overshoot RPM; the token estimate
        is corrected after the response by :meth:`settle_tokens`.
        """
        windows = self._quota_windows_for(provider, key, model)
        now = self._clock()
        windows.roll(_window_index("minute", now), day_window(provider, now=now).day_id)
        windows.minute_requests += 1
        windows.minute_tokens += max(0, est_tokens)
        windows.day_requests += 1
        windows.day_tokens += max(0, est_tokens)

    def settle_tokens(
        self, provider: str, key: str, model: str, token_delta: int
    ) -> None:
        """Correct the token estimate with the response's actual usage.

        ``token_delta`` is ``actual_total - estimate`` (may be negative);
        a negative result is clamped at zero, which only ever happens
        when a call straddled a window rollover — the conservative
        direction for admission control.
        """
        windows = self._quota_windows.get((provider, key, model))
        if windows is None or token_delta == 0:
            return
        windows.minute_tokens = max(0, windows.minute_tokens + token_delta)
        windows.day_tokens = max(0, windows.day_tokens + token_delta)

    # ------------------------------------------------------------------
    # Daily persistence (Redis blob)
    # ------------------------------------------------------------------

    def day_snapshot(self) -> dict[str, dict[str, Any]]:
        """Today's quota counters, keyed ``provider|key|model``."""
        now = self._clock()
        day_ids = {
            provider: day_window(provider, now=now).day_id
            for provider in {entry[0] for entry in self._quota_windows}
        }
        entries: dict[str, dict[str, Any]] = {}
        for (provider, key, model), windows in self._quota_windows.items():
            day_id = day_ids[provider]
            if windows.day_id != day_id:
                continue  # stale: nothing to persist for today
            entries[f"{provider}|{key}|{model}"] = {
                "day": day_id,
                "requests": windows.day_requests,
                "tokens": windows.day_tokens,
            }
        return entries

    def restore_day_snapshot(self, blob: dict[str, Any]) -> int:
        """Apply a persisted day snapshot (max-merge, today's entries only).

        Returns how many entries were applied. Entries from another
        process whose day has since rolled over are dropped; values are
        merged with ``max`` so a restore can only raise counters, never
        zero a live one.
        """
        entries = blob.get("entries")
        if not isinstance(entries, dict):
            return 0
        now = self._clock()
        applied = 0
        for combo, raw in entries.items():
            parts = str(combo).split("|")
            if len(parts) != 3 or not isinstance(raw, dict):
                continue
            provider, key, model = parts
            day_id = day_window(provider, now=now).day_id
            if raw.get("day") != day_id:
                continue
            requests = _coerce_int(raw.get("requests"))
            tokens = _coerce_int(raw.get("tokens"))
            if requests is None and tokens is None:
                continue
            windows = self._quota_windows_for(provider, key, model)
            windows.roll(_window_index("minute", now), day_id)
            windows.day_requests = max(windows.day_requests, requests or 0)
            windows.day_tokens = max(windows.day_tokens, tokens or 0)
            applied += 1
        if applied:
            logger.info("telemetry.day_counters_restored", entries=applied)
        return applied

    # ------------------------------------------------------------------
    # Dashboard queries
    # ------------------------------------------------------------------

    def usage_summary(self, window: WindowKind = "hour") -> dict[str, Any]:
        """The dashboard payload: totals + every dimension's rollup."""
        now = self._clock()
        index = _window_index(window, now)
        totals = self._attempt_totals.get(window)
        call_totals = self._call_totals.get(window)
        attempts = self._stale_aware(totals, index)
        calls = self._stale_aware(call_totals, index)

        by_status = self._dimension_rows("status", window, now)
        rate_limited = next(
            (row["requests"] for row in by_status if row["value"] == ATTEMPT_RATE_LIMITED),
            0,
        )
        summary: dict[str, Any] = {
            "window": window,
            "window_started_at": _window_start_iso(window, now),
            "generated_at": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
            "totals": {
                "requests": attempts.requests if attempts else 0,
                "ok": attempts.ok if attempts else 0,
                "errors": (attempts.requests - attempts.ok) if attempts else 0,
                "rate_limited": rate_limited,
                "calls": calls.calls if calls else 0,
                "tokens_in": attempts.tokens_in if attempts else 0,
                "tokens_out": attempts.tokens_out if attempts else 0,
                "avg_latency_ms": (
                    round(calls.latency_ms_sum / calls.calls, 1)
                    if calls and calls.calls
                    else 0.0
                ),
            },
        }
        for dim in ALL_DIMENSIONS:
            summary[f"by_{dim}"] = self._dimension_rows(dim, window, now)
        return summary

    def dimension_summary(self, dimension: str, window: WindowKind = "hour") -> dict[str, Any]:
        if dimension not in ALL_DIMENSIONS:
            raise ValueError(
                f"Unknown dimension {dimension!r}; valid: {', '.join(ALL_DIMENSIONS)}"
            )
        now = self._clock()
        return {
            "dimension": dimension,
            "window": window,
            "window_started_at": _window_start_iso(window, now),
            "rows": self._dimension_rows(dimension, window, now),
        }

    def recent_events(self, limit: int = 50) -> list[dict[str, Any]]:
        """Newest-first logical-call events from the bounded ring."""
        limit = max(0, min(limit, len(self._events)))
        return [event.as_dict() for event in list(self._events)[-limit:][::-1]]

    def quota_snapshot(self) -> list[dict[str, Any]]:
        """Live admission counters per (provider, key, model)."""
        rows = []
        for (provider, key, model) in sorted(self._quota_windows):
            counts = self.quota_counts(provider, key, model)
            rows.append(
                {
                    "provider": provider,
                    "key": key,
                    "model": model,
                    **counts,
                }
            )
        return rows

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _quota_windows_for(
        self, provider: str, key: str, model: str
    ) -> QuotaWindows:
        combo = (provider, key, model)
        windows = self._quota_windows.get(combo)
        if windows is None:
            windows = QuotaWindows()
            self._quota_windows[combo] = windows
        return windows

    def _add_to_dimension(
        self,
        dim: str,
        value: str,
        now: float,
        *,
        request: int,
        ok: int,
        tokens_in: int,
        tokens_out: int,
    ) -> None:
        """Add one record to a dimension value across all window kinds."""
        values = self._dims[dim]
        if value not in values and len(values) >= self._max_dimension_values:
            value = _OVERFLOW_VALUE
        windows = values.setdefault(value, {})
        for kind in _WINDOW_SECONDS:
            bucket = self._rolled(windows, kind, now, _Bucket)
            bucket.add(request=request, ok=ok, tokens_in=tokens_in, tokens_out=tokens_out)

    @staticmethod
    def _rolled(
        store: dict[str, Any], kind: str, now: float, factory: Callable[[], Any]
    ) -> Any:
        """Fetch the window object for ``kind``, rolling it if stale.

        ``factory`` builds the type this store holds (``_Bucket`` for
        attempt/dimension windows, ``_CallTotals`` for logical calls);
        rolling is delegated to each type's own ``roll`` method.
        """
        bucket = store.get(kind)
        if bucket is None:
            bucket = factory()
            store[kind] = bucket
        bucket.roll(_window_index(kind, now))
        return bucket

    def _dimension_rows(self, dim: str, window: str, now: float) -> list[dict[str, Any]]:
        index = _window_index(window, now)
        rows: list[dict[str, Any]] = []
        for value, windows in self._dims.get(dim, {}).items():
            bucket = windows.get(window)
            if bucket is None or bucket.index != index:
                continue  # no activity in this window
            rows.append(
                {
                    "value": value,
                    "requests": bucket.requests,
                    "ok": bucket.ok,
                    "errors": bucket.requests - bucket.ok,
                    "tokens_in": bucket.tokens_in,
                    "tokens_out": bucket.tokens_out,
                }
            )
        rows.sort(key=lambda row: (-row["requests"], row["value"]))
        return rows

    @staticmethod
    def _stale_aware(bucket: _Bucket | _CallTotals | None, index: int) -> Any:
        if bucket is None or bucket.index != index:
            return None
        return bucket


def _coerce_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


class RedisUsageStore:
    """Persists the tracker's daily quota counters as one Redis blob.

    One ``SET`` per flush and one ``GET`` per boot — the Upstash command
    budget is shared with the response cache, so per-request writes are
    deliberately avoided. Outages degrade silently (the wrapper logs);
    telemetry simply becomes process-local until Redis returns.
    """

    STORAGE_KEY = "llm:usage:daily"

    def __init__(self, redis: RedisClient, *, ttl_seconds: int = 2 * 86_400) -> None:
        self._redis = redis
        self._ttl = ttl_seconds

    async def flush(self, tracker: UsageTracker) -> None:
        """Write today's day-window counters (silent on outage)."""
        blob = {
            "updated_at": datetime.now(tz=timezone.utc).isoformat(),
            "entries": tracker.day_snapshot(),
        }
        await self._redis.set_json(self.STORAGE_KEY, blob, ttl_seconds=self._ttl)

    async def restore(self, tracker: UsageTracker) -> int:
        """Reload persisted counters into the tracker; entries applied."""
        blob = await self._redis.get_json(self.STORAGE_KEY)
        if not isinstance(blob, dict):
            return 0
        return tracker.restore_day_snapshot(blob)


async def telemetry_flush_loop(
    store: RedisUsageStore, tracker: UsageTracker, interval_seconds: float
) -> None:
    """Periodically persist daily counters; runs as a lifespan task.

    Cancelled at shutdown, after which the lifespan performs one final
    flush. Redis outages are logged by the wrapper and otherwise ignored
    — the loop keeps running and retries on the next tick.
    """
    while True:
        await asyncio_sleep(interval_seconds)
        try:
            await store.flush(tracker)
        except Exception as error:  # noqa: BLE001 - flush must never kill the loop
            logger.warning("telemetry.flush_failed", error=str(error))


async def asyncio_sleep(seconds: float) -> None:
    """Indirection so tests can fast-forward the flush interval."""
    import asyncio

    await asyncio.sleep(seconds)


__all__ = [
    "ATTEMPT_AUTH_ERROR",
    "ATTEMPT_ERROR",
    "ATTEMPT_OK",
    "ATTEMPT_RATE_LIMITED",
    "ATTEMPT_TIMEOUT",
    "ATTEMPT_UNAVAILABLE",
    "ALL_DIMENSIONS",
    "CallContext",
    "RedisUsageStore",
    "TASK_DIRECT",
    "UsageEvent",
    "UsageTracker",
    "telemetry_flush_loop",
]
