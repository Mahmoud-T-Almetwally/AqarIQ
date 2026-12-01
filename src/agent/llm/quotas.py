"""Static free-tier quota catalog — per model, per key (account).

Free-tier LLM budgets are the scarcest resource this service has
(Project-Description §4), and they are **per model and per account**:
configuring N keys multiplies every number below by N. The catalog is the
single place where those numbers live; the key ring
(:mod:`src.agent.llm.keys`) consults it for admission control *before*
a request is spent, so a known-exhausted budget is never retried into.

Verified against the providers' limits cards (Nov 2026). Providers do
change these without notice — when they do, update the table below (and
the tier chains in :mod:`src.agent.llm.routing` if lineups move) via a
normal code change; model *swap-outs* stay env-configurable through the
``LLM_CHAIN_*`` settings.

Quota semantics encoded here:

* **RPM** — requests per rolling minute (admission: fixed 60 s window);
* **TPM** — tokens per rolling minute (prompt + completion);
* **RPD** — requests per provider day. Gemini resets its day at midnight
  *Pacific* time, Groq at midnight UTC — the ``day_reset_tz`` field
  carries that so counters reset on the provider's clock, not ours;
* **TPD** — tokens per provider day (Groq only).

Models absent from the catalog (private vLLM-SR deployments, brand-new
model ids before a catalog update) are *unmanaged*: they rotate keys but
carry no local admission control — provider 429s and their
``Retry-After`` headers remain the only guard, exactly the pre-rotation
behavior. The embedding model is likewise out of scope here: it lives on
the native Generative Language surface and is paced by the ETL
embedder's own budget settings.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

try:  # zoneinfo needs a tz database; UTC is the fallback when absent.
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover - Python always ships zoneinfo
    ZoneInfo = None  # type: ignore[assignment, misc]

PROVIDER_GEMINI = "gemini"
PROVIDER_GROQ = "groq"
PROVIDER_SR = "sr"

# Where each provider's daily quota clock resets. Google's AI Studio
# quotas roll at midnight Pacific; Groq at midnight UTC.
_GEMINI_DAY_TZ = "America/Los_Angeles"
_GROQ_DAY_TZ = "UTC"

_SECONDS_PER_MINUTE = 60
_SECONDS_PER_DAY = 86_400


@dataclass(frozen=True)
class ModelQuota:
    """Free-tier limits for one model, as seen by one key/account."""

    provider: str
    model: str
    rpm: int | None = None
    tpm: int | None = None
    rpd: int | None = None
    tpd: int | None = None
    day_reset_tz: str = "UTC"

    def limits(self) -> dict[str, int]:
        """Non-null limits only, for logs and the dashboard payload."""
        out: dict[str, int] = {}
        for name in ("rpm", "tpm", "rpd", "tpd"):
            value = getattr(self, name)
            if value is not None:
                out[name] = value
        return out

    def as_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "limits": self.limits(),
            "day_reset_tz": self.day_reset_tz,
        }


def _gemini(model: str, rpm: int, rpd: int, tpm: int = 250_000) -> ModelQuota:
    return ModelQuota(
        provider=PROVIDER_GEMINI,
        model=model,
        rpm=rpm,
        tpm=tpm,
        rpd=rpd,
        day_reset_tz=_GEMINI_DAY_TZ,
    )


def _groq(model: str, rpm: int, tpm: int, rpd: int, tpd: int) -> ModelQuota:
    return ModelQuota(
        provider=PROVIDER_GROQ,
        model=model,
        rpm=rpm,
        tpm=tpm,
        rpd=rpd,
        tpd=tpd,
        day_reset_tz=_GROQ_DAY_TZ,
    )


# ---------------------------------------------------------------------------
# The catalog
# ---------------------------------------------------------------------------

GEMINI_QUOTAS: tuple[ModelQuota, ...] = (
    _gemini("gemini-4-hydrogen", rpm=5, rpd=20),
    _gemini("gemini-3.8-flash", rpm=5, rpd=20),
    _gemini("gemini-3.6-flash", rpm=5, rpd=20),
    _gemini("gemini-3.5-flash-lite", rpm=15, rpd=500),
    _gemini("gemini-3.1-flash-lite", rpm=15, rpd=500),
    _gemini("gemini-3-flash", rpm=5, rpd=20),
    _gemini("gemini-2.5-flash", rpm=5, rpd=20),
    _gemini("gemini-2.5-flash-lite", rpm=10, rpd=20),
)

GROQ_QUOTAS: tuple[ModelQuota, ...] = (
    _groq("meta-llama/llama-prompt-guard-2-22m", rpm=30, tpm=15_000, rpd=14_400, tpd=500_000),
    _groq("meta-llama/llama-prompt-guard-2-86m", rpm=30, tpm=15_000, rpd=14_400, tpd=500_000),
    _groq("openai/gpt-oss-120b", rpm=30, tpm=8_000, rpd=1_000, tpd=200_000),
    _groq("openai/gpt-oss-20b", rpm=30, tpm=8_000, rpd=1_000, tpd=200_000),
    _groq("openai/gpt-oss-safeguard-20b", rpm=3, tpm=2_000, rpd=1_000, tpd=200_000),
    _groq("qwen/qwen3.8-27b", rpm=30, tpm=8_000, rpd=1_000, tpd=200_000),
)

MODEL_QUOTAS: dict[str, ModelQuota] = {
    quota.model: quota for quota in (*GEMINI_QUOTAS, *GROQ_QUOTAS)
}


def quota_for(model: str) -> ModelQuota | None:
    """Catalog entry for ``model``, or ``None`` when unmanaged."""
    return MODEL_QUOTAS.get(model)


def resolve_provider(model: str) -> str | None:
    """Which provider serves ``model`` (``None`` when unresolvable).

    Exact catalog hit first; otherwise prefix conventions: ``gemini-*``
    is Gemini, ``vllm-sr/*`` is the intent router, and any other slash
    name is a Groq id. Unresolvable ids are a configuration typo and are
    rejected at startup by the chain validators.
    """
    entry = MODEL_QUOTAS.get(model)
    if entry is not None:
        return entry.provider
    if model.startswith("gemini"):
        return PROVIDER_GEMINI
    if model.startswith("vllm-sr/"):
        return PROVIDER_SR
    if "/" in model:
        return PROVIDER_GROQ
    return None


def provider_day_tz(provider: str) -> str:
    """The timezone whose midnight resets ``provider``'s daily quotas."""
    return {
        PROVIDER_GEMINI: _GEMINI_DAY_TZ,
        PROVIDER_GROQ: _GROQ_DAY_TZ,
    }.get(provider, _GROQ_DAY_TZ)


# ---------------------------------------------------------------------------
# Provider-day arithmetic
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DayWindow:
    """One provider day: its id plus when it ends.

    ``day_id`` is the calendar date (``2026-11-30``) of *now* in the
    provider's reset timezone; counters keyed by it reset together when
    the date rolls over, which is exactly when the provider's own RPD /
    TPD budget refreshes.
    """

    day_id: str
    seconds_left: float


@dataclass
class QuotaWindows:
    """Admission counters for one (provider, key, model) combo.

    Two fixed windows: the UTC minute (RPM/TPM) and the provider day
    (RPD/TPD — resets on the provider's clock, see :func:`day_window`).
    Buckets reset lazily when their index rolls over on write; stale
    windows read as zero via :meth:`effective`.

    Shared by the usage tracker (cross-client store + Redis
    persistence) and by key rings without a tracker (their own local
    admission state), so both count identically.
    """

    minute_index: int = -1
    minute_requests: int = 0
    minute_tokens: int = 0
    day_id: str = ""
    day_requests: int = 0
    day_tokens: int = 0

    def roll(self, minute_index: int, day_id: str) -> None:
        if self.minute_index != minute_index:
            self.minute_index = minute_index
            self.minute_requests = 0
            self.minute_tokens = 0
        if self.day_id != day_id:
            self.day_id = day_id
            self.day_requests = 0
            self.day_tokens = 0

    def effective(self, minute_index: int, day_id: str) -> dict[str, Any]:
        current_minute = self.minute_index == minute_index
        current_day = self.day_id == day_id
        return {
            "minute_requests": self.minute_requests if current_minute else 0,
            "minute_tokens": self.minute_tokens if current_minute else 0,
            "day_requests": self.day_requests if current_day else 0,
            "day_tokens": self.day_tokens if current_day else 0,
            "day_id": day_id,
        }


def day_window(provider: str, *, now: float | None = None) -> DayWindow:
    """Current quota-day for ``provider`` (timezone-aware, UTC fallback)."""
    timestamp = now if now is not None else time.time()
    tz = _provider_timezone(provider)
    local = datetime.fromtimestamp(timestamp, tz=tz)
    day_id = local.strftime("%Y-%m-%d")
    # The next local midnight: take tomorrow (ts + 24 h) and roll it back
    # to 00:00 in the same tz — the true elapsed time to that instant is
    # then simply the difference of Unix timestamps (DST-proof).
    tomorrow = datetime.fromtimestamp(timestamp + _SECONDS_PER_DAY, tz=tz)
    midnight = tomorrow.replace(hour=0, minute=0, second=0, microsecond=0)
    seconds_left = max(0.0, midnight.timestamp() - timestamp)
    return DayWindow(day_id=day_id, seconds_left=round(seconds_left, 3))


def seconds_to_next_minute(*, now: float | None = None) -> float:
    """Seconds until the next UTC minute boundary (RPM/TPM windows)."""
    timestamp = now if now is not None else time.time()
    return max(0.0, _SECONDS_PER_MINUTE - (timestamp % _SECONDS_PER_MINUTE))


def _provider_timezone(provider: str) -> Any:
    if ZoneInfo is None:  # pragma: no cover - always present on Linux
        return timezone.utc
    try:
        return ZoneInfo(provider_day_tz(provider))
    except Exception:  # noqa: BLE001 - unknown zone name: fall back to UTC
        return timezone.utc


def catalog_snapshot() -> dict[str, Any]:
    """The whole catalog as a dashboard-ready dict."""
    return {
        "gemini": [quota.as_dict() for quota in GEMINI_QUOTAS],
        "groq": [quota.as_dict() for quota in GROQ_QUOTAS],
    }


__all__ = [
    "DayWindow",
    "QuotaWindows",
    "GEMINI_QUOTAS",
    "GROQ_QUOTAS",
    "MODEL_QUOTAS",
    "ModelQuota",
    "PROVIDER_GEMINI",
    "PROVIDER_GROQ",
    "PROVIDER_SR",
    "catalog_snapshot",
    "day_window",
    "provider_day_tz",
    "quota_for",
    "resolve_provider",
    "seconds_to_next_minute",
]
