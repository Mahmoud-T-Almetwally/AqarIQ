"""Multi-account key rings with quota-aware rotation (Gemini & Groq).

Free-tier quotas are **per account**, so configuring several keys —
``GEMINI_API_KEYS`` / ``GROQ_API_KEYS`` as comma-separated env vars —
multiplies every RPM/TPM/RPD/TPD number in :mod:`src.agent.llm.quotas`
by the number of keys. This module turns that into throughput:

* **Admission control before the network.** ``acquire(model)`` skips
  keys whose (model-scoped) budget is locally known to be spent in the
  current minute or provider day, and keys cooling down from a 429 — so
  a known-exhausted budget costs zero latency and zero requests.
* **Least-utilized-first rotation.** Among admissible keys the ring
  picks the one with the lowest current-minute request ratio (ties:
  lowest day ratio, then stable index) — this spreads both bursty RPM
  traffic and scarce RPD budgets evenly, maximizing the aggregate pool
  instead of draining keys left-to-right.
* **Reservation, then settlement.** ``acquire`` increments the request
  counters *before* the HTTP call (concurrent in-flight requests cannot
  collectively overshoot RPM) with a token estimate; the client settles
  the estimate against the response's real ``usage`` afterwards.
* **Provider truth wins.** Header-reported remaining counts
  (``x-ratelimit-remaining-*``) and 429 ``Retry-After`` cooldowns are
  tracked per (key, model) on :class:`~src.services.rate_limit.ProviderQuota`
  — the same machinery the single-key path uses — and both the local
  counters *and* the provider's word must agree before a key is used.

Key-level failures (401/403 — a revoked or mistyped key) disable that
key for an hour instead of failing the call: with several accounts in
the ring, one bad key must not take the provider down.

Aliases (``gemini-1``, ``groq-2`` …) are position-derived and never
secret; telemetry and the dashboard use them exclusively. Reordering
the env list mid-day re-attaches counters to different aliases — rare,
self-correcting via provider headers, documented in Agent-LLM.md.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import math

from src.agent.llm.quotas import (
    ModelQuota,
    QuotaWindows,
    day_window,
    quota_for,
    seconds_to_next_minute,
)
from src.agent.llm.telemetry import UsageTracker
from src.core.exceptions import LLMRateLimitError
from src.core.logging import get_logger
from src.services.rate_limit import ProviderQuota

logger = get_logger(__name__)

# Cooldown for a key the provider actively rejected as unauthorized —
# long enough to keep a dead key out of every request, short enough to
# recover a transient provider-side auth hiccup within the hour.
AUTH_FAILURE_COOLDOWN_SECONDS = 3_600.0


@dataclass(frozen=True)
class APIKey:
    """One account credential: position-derived alias, never the value."""

    provider: str
    alias: str
    value: str
    index: int


@dataclass
class KeyLease:
    """A key acquired for one model, with its reservation bookkeeping."""

    key: APIKey
    model: str
    quota: ProviderQuota
    reserved_tokens: int

    @property
    def alias(self) -> str:
        return self.key.alias


class KeyRing:
    """All keys of one provider, with per-(key, model) quota state."""

    def __init__(
        self,
        provider: str,
        values: Sequence[str],
        *,
        tracker: UsageTracker | None = None,
        safety_factor: float = 1.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not 0.0 < safety_factor <= 1.0:
            raise ValueError("safety_factor must be in (0, 1]")
        self.provider = provider
        self._tracker = tracker
        self._safety = safety_factor
        self._clock = clock
        seen: set[str] = set()
        keys: list[APIKey] = []
        for value in values:
            value = (value or "").strip()
            if not value or value in seen:
                continue  # blank or duplicated credential
            seen.add(value)
            keys.append(
                APIKey(
                    provider=provider,
                    alias=f"{provider}-{len(keys) + 1}",
                    value=value,
                    index=len(keys),
                )
            )
        self._keys: tuple[APIKey, ...] = tuple(keys)
        self._quotas: dict[tuple[str, str], ProviderQuota] = {}
        self._dead_until: dict[str, float] = {}
        # Admission counters when no tracker is attached (standalone
        # runs like the ETL extractor): same window semantics as the
        # tracker's store, just process-local and unpersisted.
        self._local_windows: dict[tuple[str, str], QuotaWindows] = {}

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def size(self) -> int:
        return len(self._keys)

    @property
    def aliases(self) -> list[str]:
        return [key.alias for key in self._keys]

    def key_by_alias(self, alias: str) -> APIKey | None:
        for key in self._keys:
            if key.alias == alias:
                return key
        return None

    def quota_for(self, key: APIKey, model: str) -> ProviderQuota:
        """Per-(key, model) rate-limit state, created on demand."""
        combo = (key.alias, model)
        quota = self._quotas.get(combo)
        if quota is None:
            quota = ProviderQuota(name=f"{key.alias}:{model}")
            self._quotas[combo] = quota
        return quota

    # ------------------------------------------------------------------
    # Rotation
    # ------------------------------------------------------------------

    def acquire(self, model: str, est_tokens: int = 0) -> KeyLease:
        """Pick the least-utilized admissible key for ``model``.

        Raises :class:`~src.core.exceptions.LLMRateLimitError` — the same
        fail-fast contract the single-key client path uses — when no key
        can serve the model right now (counters, cooldowns, or
        provider-reported remaining); ``retry_after`` is the seconds
        until the earliest constraint on any key releases, so the pool
        can fail over to another model with the provider-equivalent hint.
        """
        best: tuple[tuple[float, float, int], APIKey, ProviderQuota] | None = None
        for key in self._keys:
            quota = self.quota_for(key, model)
            if not self._admissible(key, quota, model, est_tokens):
                continue
            counts = self._counts(key, model)
            limits = quota_for(model)
            minute_ratio = (
                counts["minute_requests"] / limits.rpm
                if limits is not None and limits.rpm
                else float(counts["minute_requests"])
            )
            day_ratio = (
                counts["day_requests"] / limits.rpd
                if limits is not None and limits.rpd
                else float(counts["day_requests"])
            )
            score = (minute_ratio, day_ratio, key.index)
            if best is None or score < best[0]:
                best = (score, key, quota)
        if best is None:
            retry_after = self.earliest_release(model, est_tokens)
            raise LLMRateLimitError(
                f"all {self.provider} keys are exhausted for {model}",
                retry_after=(
                    max(1, math.ceil(retry_after))
                    if retry_after is not None and retry_after > 0
                    else None
                ),
                details={
                    "provider": self.provider,
                    "model": model,
                    "keys": self.size,
                },
            )
        _, key, quota = best
        self._reserve(key, model, est_tokens)
        lease = KeyLease(
            key=key, model=model, quota=quota, reserved_tokens=est_tokens
        )
        logger.debug(
            "keyring.lease",
            provider=self.provider,
            key=key.alias,
            model=model,
            est_tokens=est_tokens,
        )
        return lease

    def settle(self, lease: KeyLease, tokens_in: int, tokens_out: int) -> None:
        """Correct the lease's token estimate with the real usage."""
        actual = tokens_in + tokens_out
        delta = actual - lease.reserved_tokens
        if not delta:
            return
        if self._tracker is not None:
            self._tracker.settle_tokens(
                self.provider, lease.key.alias, lease.model, delta
            )
            return
        windows = self._windows_for(lease.key.alias, lease.model)
        windows.minute_tokens = max(0, windows.minute_tokens + delta)
        windows.day_tokens = max(0, windows.day_tokens + delta)

    def mark_key_failed(self, lease: KeyLease, cooldown: float = AUTH_FAILURE_COOLDOWN_SECONDS) -> None:
        """Disable one key provider-wide (auth failure: 401/403)."""
        self._dead_until[lease.key.alias] = self._clock() + cooldown
        logger.error(
            "keyring.key_disabled",
            provider=self.provider,
            key=lease.key.alias,
            model=lease.model,
            cooldown_seconds=round(cooldown),
        )

    def earliest_release(self, model: str, est_tokens: int = 0) -> float | None:
        """Seconds until the earliest constraint on any key releases."""
        now = self._clock()
        candidates: list[float] = []
        next_minute = seconds_to_next_minute(now=now)
        day = day_window(self.provider, now=now)
        for key in self._keys:
            deadline = self._dead_until.get(key.alias)
            if deadline is not None:
                if deadline <= now:
                    self._dead_until.pop(key.alias, None)
                else:
                    candidates.append(deadline - now)
                    continue
            quota = self.quota_for(key, model)
            if not quota.available:
                reset = quota.seconds_until_reset()
                if reset is not None:
                    candidates.append(reset)
                continue
            counts = self._counts(key, model)
            limits = quota_for(model)
            if self._limit_hit(counts, limits, est_tokens):
                # minute constraints release at the next boundary; day
                # constraints at the provider-day rollover.
                day_hit = (
                    limits is not None
                    and (
                        (limits.rpd is not None and counts["day_requests"] >= limits.rpd)
                        or (limits.tpd is not None and counts["day_tokens"] + est_tokens > limits.tpd)
                    )
                )
                candidates.append(day.seconds_left if day_hit else next_minute)
        return min(candidates) if candidates else None

    def snapshot(self) -> dict[str, object]:
        """Dashboard view: per-key health and per-(key, model) usage."""
        now = self._clock()
        keys_out: list[dict[str, object]] = []
        for key in self._keys:
            deadline = self._dead_until.get(key.alias)
            if deadline is not None and deadline <= now:
                self._dead_until.pop(key.alias, None)
                deadline = None
            models_out: list[dict[str, object]] = []
            for (alias, model), quota in sorted(self._quotas.items()):
                if alias != key.alias:
                    continue
                limits = quota_for(model)
                counts = self._counts(key, model)
                models_out.append(
                    {
                        "model": model,
                        "available": quota.available,
                        "reset_in_seconds": quota.seconds_until_reset(),
                        "usage": {
                            "minute_requests": counts["minute_requests"],
                            "minute_tokens": counts["minute_tokens"],
                            "day_requests": counts["day_requests"],
                            "day_tokens": counts["day_tokens"],
                        },
                        "limits": limits.limits() if limits else None,
                        "provider_reported": {
                            "remaining_requests": quota.remaining_requests,
                            "remaining_tokens": quota.remaining_tokens,
                        },
                    }
                )
            keys_out.append(
                {
                    "alias": key.alias,
                    "status": (
                        "disabled" if deadline is not None
                        else "available"
                    ),
                    "retry_in_seconds": (
                        round(deadline - now, 1) if deadline is not None else None
                    ),
                    "models": models_out,
                }
            )
        return {
            "provider": self.provider,
            "keys_configured": len(self._keys),
            "safety_factor": self._safety,
            "keys": keys_out,
        }

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _admissible(
        self, key: APIKey, quota: ProviderQuota, model: str, est_tokens: int
    ) -> bool:
        now = self._clock()
        deadline = self._dead_until.get(key.alias)
        if deadline is not None:
            if deadline <= now:
                self._dead_until.pop(key.alias, None)
            else:
                return False
        if not quota.available:
            return False
        if quota.remaining_requests is not None and quota.remaining_requests <= 0:
            return False
        if quota.remaining_tokens is not None and quota.remaining_tokens < est_tokens:
            return False
        counts = self._counts(key, model)
        return not self._limit_hit(counts, quota_for(model), est_tokens)

    def _limit_hit(
        self,
        counts: Mapping[str, int],
        limits: ModelQuota | None,
        est_tokens: int,
    ) -> bool:
        """True when *our local counters* say this request cannot fit."""
        if limits is None:
            return False  # unmanaged model: no local admission control
        if limits.rpm is not None and counts["minute_requests"] + 1 > limits.rpm * self._safety:
            return True
        if limits.tpm is not None and counts["minute_tokens"] + est_tokens > limits.tpm * self._safety:
            return True
        if limits.rpd is not None and counts["day_requests"] + 1 > limits.rpd * self._safety:
            return True
        if limits.tpd is not None and counts["day_tokens"] + est_tokens > limits.tpd * self._safety:
            return True
        return False

    def _counts(self, key: APIKey, model: str) -> dict[str, int]:
        if self._tracker is not None:
            counts = self._tracker.quota_counts(self.provider, key.alias, model)
        else:
            now = self._clock()
            windows = self._windows_for(key.alias, model)
            counts = windows.effective(
                int(now // 60), day_window(self.provider, now=now).day_id
            )
        return {
            "minute_requests": int(counts["minute_requests"]),
            "minute_tokens": int(counts["minute_tokens"]),
            "day_requests": int(counts["day_requests"]),
            "day_tokens": int(counts["day_tokens"]),
        }

    def _reserve(self, key: APIKey, model: str, est_tokens: int) -> None:
        if self._tracker is not None:
            self._tracker.reserve_request(
                self.provider, key.alias, model, est_tokens
            )
            return
        now = self._clock()
        windows = self._windows_for(key.alias, model)
        windows.roll(
            int(now // 60), day_window(self.provider, now=now).day_id
        )
        est_tokens = max(0, est_tokens)
        windows.minute_requests += 1
        windows.minute_tokens += est_tokens
        windows.day_requests += 1
        windows.day_tokens += est_tokens

    def _windows_for(self, alias: str, model: str) -> QuotaWindows:
        combo = (alias, model)
        windows = self._local_windows.get(combo)
        if windows is None:
            windows = QuotaWindows()
            self._local_windows[combo] = windows
        return windows


class KeyRingSet:
    """The provider → ring map the app boots with."""

    def __init__(self, rings: Mapping[str, KeyRing] | None = None) -> None:
        self._rings: dict[str, KeyRing] = dict(rings or {})

    def get(self, provider: str) -> KeyRing | None:
        return self._rings.get(provider)

    def __bool__(self) -> bool:
        return any(ring.size > 0 for ring in self._rings.values())

    def __len__(self) -> int:
        return len(self._rings)

    @property
    def providers(self) -> list[str]:
        return list(self._rings)

    def snapshot(self) -> list[dict[str, object]]:
        return [ring.snapshot() for ring in self._rings.values()]

    @classmethod
    def from_settings(
        cls,
        settings: Any,  # Settings — typed loosely to mirror extractor.py
        *,
        tracker: UsageTracker | None = None,
    ) -> KeyRingSet:
        """Build rings from the plural/singular key settings.

        ``GEMINI_API_KEYS`` / ``GROQ_API_KEYS`` (comma-separated) are the
        intended multi-account form; a singular ``GEMINI_API_KEY`` still
        yields a one-key ring so single-account setups share the same
        admission-control path.
        """
        safety = float(
            getattr(settings, "llm_admission_safety_factor", 1.0) or 1.0
        )
        rings = {
            "gemini": KeyRing(
                "gemini",
                settings.gemini_key_values,
                tracker=tracker,
                safety_factor=safety,
            ),
            "groq": KeyRing(
                "groq",
                settings.groq_key_values,
                tracker=tracker,
                safety_factor=safety,
            ),
        }
        return cls(rings)


__all__ = [
    "APIKey",
    "AUTH_FAILURE_COOLDOWN_SECONDS",
    "KeyLease",
    "KeyRing",
    "KeyRingSet",
]
