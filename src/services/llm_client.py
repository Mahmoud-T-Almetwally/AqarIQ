"""Async client for OpenAI-compatible LLM APIs (Gemini, Groq, vLLM-SR).

All three providers in this stack (Project-Description §4) expose
OpenAI-compatible ``/chat/completions`` endpoints, so one client covers
the chat failover chain and the intent router:

* ``gemini`` — synthesis primary, then fallback model;
* ``groq``   — second fallback and ETL feature extraction;
* ``sr``     — Jev intent router.

Non-goals: streaming and tool calling are not needed yet and stay
unimplemented (``stream=False`` requests only). Embeddings arrive with the
ETL phase as a separate method.

Two auth modes, set at construction:

* **single key** (``api_key``) — the original behavior: one credential,
  one quota entry (``quota_key`` or the provider name) checked
  pre-call and updated from response headers;
* **key ring** (``key_ring``, from :mod:`src.agent.llm.keys`) — several
  accounts per provider: every attempt acquires the least-utilized
  admissible key (quota-aware rotation), a 429 rotates to the next key
  instead of failing the call, and a 401/403 disables that key for an
  hour while the ring carries on. Per-(key, model) quota state comes
  from the ring; the failover pool owns *cross-model* ordering.

An optional ``tracker`` (:mod:`src.agent.llm.telemetry`) records every
provider round-trip (status, latency-side usage, key alias) along the
dashboard dimensions; recording is passive and never changes behavior.

Failure policy (per call, on top of the pool's cross-provider failover):

* rate-limited (429 or tracked quota exhausted) → fail **fast** with
  :class:`~src.core.exceptions.LLMRateLimitError` carrying ``retry_after``
  — never burn retries or another provider's budget on a known-exhausted
  one; the quota tracker (:mod:`src.services.rate_limit`) arms a cooldown
  from the response's ``Retry-After`` / reset headers. Ring mode adds one
  exception: when another key can still admit the request, the 429
  rotates keys immediately (no sleep, no extra budget spent);
* timeout / connection error → retried up to ``llm_max_retries`` with
  exponential backoff, then :class:`LLMTimeoutError` / :class:`LLMError`;
* 401/403 → :class:`LLMAuthError` immediately (retrying cannot fix a key);
* malformed body or empty completion → :class:`LLMResponseFormatError`.

The client is provider-agnostic on purpose: one instance per provider
(``make_llm_clients`` builds the three configured ones), the failover pool
owns *ordering* — that belongs to the agent layer.
"""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import httpx2

from src.core.config import Settings
from src.core.exceptions import (
    ConfigurationError,
    LLMAuthError,
    LLMError,
    LLMRateLimitError,
    LLMResponseFormatError,
    LLMTimeoutError,
)
from src.core.logging import get_logger
from src.services.rate_limit import (
    ProviderQuota,
    RateLimitRegistry,
    get_rate_limit_registry,
    parse_retry_after,
)

if TYPE_CHECKING:  # agent-layer types, imported only for annotations
    from src.agent.llm.keys import KeyLease, KeyRing, KeyRingSet
    from src.agent.llm.telemetry import CallContext, UsageTracker

logger = get_logger(__name__)

_RETRYABLE_STATUS = {408, 500, 502, 503, 504}
_BACKOFF_BASE_SECONDS = 1.5
_CHAT_COMPLETIONS_PATH = "/chat/completions"

# Attempt statuses reported to the telemetry tracker.
_STATUS_OK = "ok"
_STATUS_RATE_LIMITED = "rate_limited"
_STATUS_TIMEOUT = "timeout"
_STATUS_AUTH_ERROR = "auth_error"
_STATUS_ERROR = "error"


def estimate_request_tokens(
    messages: list[dict[str, str]], max_tokens: int | None
) -> int:
    """Rough token estimate for TPM/TPD admission control.

    ~3 characters per token — deliberately conservative for
    Arabic-heavy prompts (Arabic tokenizes denser than English) — plus
    the completion cap when the caller sets one, else a small default.
    Estimates only gate admission; real usage settles afterwards.
    """
    chars = sum(len(str(message.get("content", ""))) for message in messages)
    return chars // 3 + 16 + (max_tokens if max_tokens else 256)


@dataclass(frozen=True)
class LLMResponse:
    """One completed chat completion."""

    content: str
    model: str
    provider: str
    finish_reason: str | None = None
    usage: dict[str, int] | None = None
    # Key alias that served the request (ring mode; None when a single
    # key is configured) and how many HTTP attempts the call took.
    key: str | None = None
    attempts: int = 1

    def json(self) -> Any:
        """Parse ``content`` as JSON, raising on garbage.

        Extraction and routing prompts instruct the model to answer with
        JSON only; this is the enforcement point. A fence-stripping retry
        handles models that wrap the answer in a ```` ```json ```` block
        despite instructions.
        """
        try:
            return json.loads(self.content)
        except json.JSONDecodeError as error:
            try:
                return json.loads(_strip_code_fence(self.content))
            except json.JSONDecodeError:
                raise LLMResponseFormatError(
                    "Model response was not valid JSON",
                    details={
                        "provider": self.provider,
                        "model": self.model,
                        "parse_error": error.msg,
                    },
                ) from error


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        first_newline = stripped.find("\n")
        if first_newline != -1:
            stripped = stripped[first_newline + 1 :]
        if stripped.rstrip().endswith("```"):
            stripped = stripped.rstrip()[:-3]
    return stripped.strip()


class LLMClient:
    """Async chat-completions client for one OpenAI-compatible provider.

    Requests go to the absolute ``{base_url}/chat/completions`` URL with
    per-request auth headers, so several clients can safely share one
    ``httpx2.AsyncClient`` (connection pool) while keeping their own host
    and API key. In ring mode the ``Authorization`` header is built per
    attempt from the acquired key, which is what makes rotation safe on
    a shared connection pool.
    """

    def __init__(
        self,
        *,
        provider: str,
        base_url: str,
        default_model: str,
        settings: Settings,
        api_key: str | None = None,
        registry: RateLimitRegistry | None = None,
        http_client: httpx2.AsyncClient | None = None,
        quota_key: str | None = None,
        key_ring: KeyRing | None = None,
        tracker: UsageTracker | None = None,
    ) -> None:
        if not base_url or not base_url.startswith(("http://", "https://")):
            raise ConfigurationError(
                f"{provider} base URL is not configured",
                details={"provider": provider, "base_url": base_url},
            )
        if key_ring is None and not (api_key and api_key.strip()):
            raise ConfigurationError(
                f"{provider} API key is not configured",
                details={"provider": provider, "missing": [f"{provider.upper()}_API_KEY"]},
            )
        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.settings = settings
        self._key_ring = key_ring
        self._tracker = tracker
        self.registry = registry or get_rate_limit_registry()
        # Quota tracking is keyed per model, not per provider: Groq's
        # free-tier limits (RPM/TPM/TPD) are per model, so a daily-exhausted
        # primary must not fail-fast a fresh fallback on the same key.
        # In ring mode the per-(key, model) entries owned by the ring are
        # authoritative instead; this one stays for single-key mode.
        self.quota: ProviderQuota = self.registry.get(quota_key or provider)
        self._url = f"{self.base_url}{_CHAT_COMPLETIONS_PATH}"
        self._auth_headers = {
            "Authorization": f"Bearer {api_key}" if api_key else "",
            "Content-Type": "application/json",
        }
        self._owns_client = http_client is None
        self._client = http_client or httpx2.AsyncClient(
            timeout=httpx2.Timeout(settings.llm_timeout_seconds)
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        response_json: bool = False,
        context: CallContext | None = None,
    ) -> LLMResponse:
        """Run one chat completion.

        Args:
            messages: OpenAI-format messages (``role``/``content``).
            model: Override the client's default model (failover chain).
            temperature: 0 for extraction/routing, higher for synthesis.
            max_tokens: Cap the answer length (free-tier TPM protection).
            response_json: Ask for guaranteed JSON (``response_format``) —
                providers pass it through or ignore it; parse either way.
            context: Telemetry attribution (task/tool/user/device) for
                the per-attempt usage records.
        """
        resolved_model = model or self.default_model
        payload: dict[str, Any] = {
            "model": resolved_model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if response_json:
            payload["response_format"] = {"type": "json_object"}

        est_tokens = (
            estimate_request_tokens(messages, max_tokens)
            if self._key_ring is not None
            else 0
        )
        attempts = 0
        max_retries = self.settings.llm_max_retries
        for attempt in range(max_retries + 1):
            final_attempt = attempt >= max_retries

            # ── acquire credentials for this attempt ───────────────────
            lease: KeyLease | None = None
            auth_headers = self._auth_headers
            if self._key_ring is not None:
                # Raises LLMRateLimitError (with the earliest reset as
                # retry_after) when every key is spent or cooling for
                # this model — the same fail-fast contract as the
                # single-key path, so the pool treats both uniformly.
                lease = self._key_ring.acquire(resolved_model, est_tokens)
                auth_headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {lease.key.value}",
                }
            else:
                # Fail fast when this provider is known-exhausted — the
                # pool should have routed elsewhere; reaching here means
                # every option is spent.
                self._ensure_available()
            attempts += 1

            try:
                response = await self._client.post(
                    self._url, json=payload, headers=auth_headers
                )
            except httpx2.TimeoutException as error:
                if final_attempt:
                    self._record_attempt(
                        context, resolved_model, lease, _STATUS_TIMEOUT
                    )
                    raise LLMTimeoutError(
                        f"{self.provider} timed out after "
                        f"{max_retries + 1} attempts",
                        details={
                            "provider": self.provider,
                            "model": resolved_model,
                        },
                    ) from error
                logger.warning(
                    "llm.timeout_retry",
                    provider=self.provider,
                    model=resolved_model,
                    attempt=attempt + 1,
                )
                await asyncio.sleep(_BACKOFF_BASE_SECONDS**attempt)
                continue
            except httpx2.HTTPError as error:
                if final_attempt:
                    self._record_attempt(
                        context, resolved_model, lease, _STATUS_ERROR
                    )
                    raise LLMError(
                        f"{self.provider} unreachable: {error}",
                        details={
                            "provider": self.provider,
                            "model": resolved_model,
                        },
                    ) from error
                logger.warning(
                    "llm.connection_retry",
                    provider=self.provider,
                    model=resolved_model,
                    attempt=attempt + 1,
                )
                await asyncio.sleep(_BACKOFF_BASE_SECONDS**attempt)
                continue

            if response.status_code == 200:
                quota = lease.quota if lease is not None else self.quota
                quota.update_from_headers(response.headers)
                parsed = self._parse_success(
                    response,
                    resolved_model,
                    key=lease.key.alias if lease is not None else None,
                    attempts=attempts,
                )
                tokens_in, tokens_out = _usage_tokens(parsed.usage)
                if lease is not None and self._key_ring is not None:
                    self._key_ring.settle(lease, tokens_in, tokens_out)
                self._record_attempt(
                    context,
                    resolved_model,
                    lease,
                    _STATUS_OK,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                )
                return parsed

            # ── non-200 handling ────────────────────────────────────────
            status = response.status_code
            if status == 429:
                retry_after = parse_retry_after(response.headers.get("retry-after"))
                quota = lease.quota if lease is not None else self.quota
                quota.mark_exhausted(retry_after)
                self._record_attempt(
                    context, resolved_model, lease, _STATUS_RATE_LIMITED
                )
                if lease is not None and not final_attempt:
                    # Another key may still admit this request — rotate
                    # immediately (no sleep: a different budget, not a
                    # retry of the same one). The next acquire raises
                    # KeyRingExhausted → LLMRateLimitError when nothing
                    # is left, so no extra requests are ever spent.
                    logger.warning(
                        "llm.rate_limit_rotate",
                        provider=self.provider,
                        model=resolved_model,
                        key=lease.key.alias,
                        attempt=attempt + 1,
                    )
                    continue
                effective_wait = (
                    retry_after
                    if retry_after is not None
                    else quota.seconds_until_reset()
                )
                raise LLMRateLimitError(
                    f"{self.provider} rate limit hit",
                    retry_after=(
                        max(1, math.ceil(effective_wait))
                        if effective_wait is not None and effective_wait > 0
                        else None
                    ),
                )
            if status in (401, 403):
                self._record_attempt(
                    context, resolved_model, lease, _STATUS_AUTH_ERROR
                )
                if lease is not None and self._key_ring is not None and not final_attempt:
                    # One bad credential must not take the provider down:
                    # disable this key (provider-wide, an hour) and let
                    # the next attempt pick a healthy one.
                    self._key_ring.mark_key_failed(lease)
                    continue
                raise LLMAuthError(
                    f"{self.provider} rejected the API key",
                    details={"provider": self.provider, "status": status},
                )
            if status in _RETRYABLE_STATUS:
                self._record_attempt(
                    context, resolved_model, lease, _STATUS_ERROR
                )
                if final_attempt:
                    raise LLMError(
                        f"{self.provider} returned {status} "
                        f"after {max_retries + 1} attempts",
                        details={
                            "provider": self.provider,
                            "model": resolved_model,
                            "status": status,
                        },
                    )
                logger.warning(
                    "llm.status_retry",
                    provider=self.provider,
                    model=resolved_model,
                    status=status,
                    attempt=attempt + 1,
                )
                await asyncio.sleep(_BACKOFF_BASE_SECONDS**attempt)
                continue

            # Terminal, non-retryable status (404 model gone, 400 bad
            # request, …): no key rotation can fix a model-level problem.
            self._record_attempt(context, resolved_model, lease, _STATUS_ERROR)
            raise LLMError(
                f"{self.provider} returned {status}",
                details={
                    "provider": self.provider,
                    "model": resolved_model,
                    "status": status,
                },
            )

        raise LLMError(  # unreachable; for the type checker
            f"{self.provider} exhausted its retry budget",
            details={"provider": self.provider, "model": resolved_model},
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _record_attempt(
        self,
        context: CallContext | None,
        model: str,
        lease: KeyLease | None,
        status: str,
        *,
        tokens_in: int = 0,
        tokens_out: int = 0,
    ) -> None:
        """Feed one provider round-trip to the usage tracker, if attached."""
        if self._tracker is None:
            return
        self._tracker.record_attempt(
            context,
            provider=self.provider,
            model=model,
            key=lease.key.alias if lease is not None else None,
            status=status,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
        )

    def _ensure_available(self) -> None:
        if not self.quota.available:
            reset = self.quota.seconds_until_reset()
            raise LLMRateLimitError(
                f"{self.provider} quota is exhausted; retry later",
                retry_after=max(1, math.ceil(reset)) if reset and reset > 0 else None,
            )

    def _parse_success(
        self,
        response: httpx2.Response,
        model: str,
        *,
        key: str | None = None,
        attempts: int = 1,
    ) -> LLMResponse:
        try:
            data = response.json()
        except ValueError as error:
            raise LLMResponseFormatError(
                f"{self.provider} returned a non-JSON body",
                details={"provider": self.provider, "model": model},
            ) from error
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise LLMResponseFormatError(
                f"{self.provider} response missing choices/content",
                details={
                    "provider": self.provider,
                    "model": model,
                    "body": str(data)[:500],
                },
            ) from error
        if not isinstance(content, str) or not content.strip():
            raise LLMResponseFormatError(
                f"{self.provider} returned an empty completion",
                details={"provider": self.provider, "model": model},
            )
        usage = data.get("usage")
        return LLMResponse(
            content=content,
            model=data.get("model", model),
            provider=self.provider,
            finish_reason=data["choices"][0].get("finish_reason"),
            usage={
                key_: value
                for key_, value in (usage or {}).items()
                if isinstance(value, int)
            }
            or None,
            key=key,
            attempts=attempts,
        )


def _usage_tokens(usage: dict[str, int] | None) -> tuple[int, int]:
    """(prompt_tokens, completion_tokens) from an OpenAI usage block."""
    if not usage:
        return 0, 0
    return (
        int(usage.get("prompt_tokens", 0) or 0),
        int(usage.get("completion_tokens", 0) or 0),
    )


def make_llm_clients(
    settings: Settings,
    *,
    registry: RateLimitRegistry | None = None,
    http_client: httpx2.AsyncClient | None = None,
    key_rings: KeyRingSet | None = None,
    tracker: UsageTracker | None = None,
) -> dict[str, LLMClient]:
    """Build the gemini / groq / sr clients from settings.

    Raises :class:`ConfigurationError` naming the first missing setting, so
    startup fails loudly instead of at first call. An optional shared
    ``http_client`` reuses one connection pool across providers; each client
    still targets its own host with its own key.

    Key handling: when plural key settings are present
    (``GEMINI_API_KEYS`` / ``GROQ_API_KEYS``) the gemini/groq clients are
    built in **ring mode** — every call rotates across the configured
    accounts with per-(key, model) quota admission — and a ring passed via
    ``key_rings`` (shared cooldown state) takes precedence over a fresh
    one. Otherwise the singular key settings are required, exactly as
    before. ``tracker``, when given, attaches usage telemetry to every
    provider round-trip.
    """
    # Imported here (not at module top) so that importing this module
    # never triggers the agent package import chain — services must stay
    # importable from anywhere without cycles.
    from src.agent.llm.keys import KeyRingSet

    def _required(field_name: str, *, kind: str = "key") -> str:
        value: object = getattr(settings, field_name)
        if hasattr(value, "get_secret_value"):
            value = value.get_secret_value()
        if not isinstance(value, str) or not value.strip():
            raise ConfigurationError(
                f"{field_name.upper()} is not configured",
                details={"missing": [field_name.upper()], "kind": kind},
            )
        return value.strip()

    rings = key_rings if key_rings is not None else KeyRingSet.from_settings(
        settings, tracker=tracker
    )
    gemini_ring = rings.get("gemini") if rings else None
    groq_ring = rings.get("groq") if rings else None
    use_gemini_ring = gemini_ring is not None and gemini_ring.size > 0
    use_groq_ring = groq_ring is not None and groq_ring.size > 0

    specs = {
        "gemini": (
            settings.gemini_base_url,
            None
            if use_gemini_ring
            else _required("gemini_api_key"),
            settings.gemini_primary_model,
            gemini_ring if use_gemini_ring else None,
        ),
        "groq": (
            settings.groq_base_url,
            None
            if use_groq_ring
            else _required("groq_api_key"),
            settings.groq_model,
            groq_ring if use_groq_ring else None,
        ),
        "sr": (
            _required("sr_base_url", kind="url"),
            _required("sr_api_key"),
            settings.sr_router_model,
            None,  # single-key by design (§4: one key, one budget)
        ),
    }
    return {
        provider: LLMClient(
            provider=provider,
            base_url=base_url,
            api_key=api_key,
            default_model=default_model,
            settings=settings,
            registry=registry,
            http_client=http_client,
            key_ring=ring,
            tracker=tracker,
        )
        for provider, (base_url, api_key, default_model, ring) in specs.items()
    }
