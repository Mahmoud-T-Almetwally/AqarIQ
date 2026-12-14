"""Async client for OpenAI-compatible LLM APIs (Gemini, Groq).

Rewritten around one idea: **every non-200 status is handled exactly the
way its provider documents it**. The per-provider decision tables live
in :mod:`src.services.llm_status` (transcribed from the Gemini and Groq
API references); this module executes them:

* **429 → rotate the key** (ring mode): each key/account carries its own
  per-model quota, so the same logical call continues on a different
  budget with zero sleep; when no admissible key remains the ring
  raises :class:`~src.core.exceptions.LLMRateLimitError` and the *pool*
  moves to the next model (a smaller Gemini, then Groq's keys).
* **401/403 → disable the key** provider-wide for an hour and rotate —
  one revoked credential never takes the provider down.
* **503 / 404 / 413 → switch model or provider, never re-key**: the
  service is unavailable (Gemini's docs call it ``UNAVAILABLE``), the
  model is gone, or the request body is too large — all three are
  model-level problems, so the transport raises immediately and the
  failover pool walks its chain. This is the deliberate behavioral
  change of the rewrite: the previous client retried 503 s on the same
  key with backoff, burning latency and retries for an identical
  result.
* **500 / 502 / 504 / 408 / 409 / timeouts → backoff + retry**, then
  raise for the pool to fail over (Gemini's troubleshooting guide:
  exponential backoff ~1 s doubling, on transient errors only).
* **400 / 422 → terminal** for this model (bad request, validation);
  the pool may still try a different model.

Two auth modes, set at construction (unchanged from the groundwork):

* **single key** (``api_key``) — one credential, one quota entry
  (``quota_key`` or the provider name) checked pre-call and updated
  from response headers (Groq's ``x-ratelimit-*`` / ``retry-after``);
* **key ring** (``key_ring``, from :mod:`src.agent.llm.keys`) — several
  accounts per provider with quota-aware rotation.

Non-goals: streaming and tool calling (``stream=False`` requests only).
The vLLM-SR decision system is *not* served here — it speaks the System
One protocol, implemented by :mod:`src.agent.llm.sr`.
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
from src.services.llm_status import (
    RETRY_SAME_KEY,
    ROTATE_KEY,
    DISABLE_KEY,
    status_policy,
)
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
        """Run one chat completion, executing the provider's documented
        status policy on every non-200 response.

        The attempt loop is uniform: each iteration acquires credentials
        (ring mode re-acquires per attempt — a retried request reserves
        its minute-budget again, conservative by design), posts, and
        dispatches the outcome through the policy table. ``max_retries +
        1`` HTTP round-trips is the hard budget (key rotations inside
        that budget cost no sleep; transient retries sleep an
        exponential backoff).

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
        max_retries = self.settings.llm_max_retries
        attempts = 0

        while True:
            # ── acquire credentials for this attempt ───────────────────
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
                lease = None
                auth_headers = self._auth_headers
            attempts += 1

            try:
                response = await self._client.post(
                    self._url, json=payload, headers=auth_headers
                )
            except httpx2.TimeoutException as error:
                self._record_attempt(
                    context, resolved_model, lease, _STATUS_TIMEOUT
                )
                if attempts > max_retries:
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
                    attempt=attempts,
                )
                await asyncio.sleep(_BACKOFF_BASE_SECONDS**attempts)
                continue
            except httpx2.HTTPError as error:
                self._record_attempt(
                    context, resolved_model, lease, _STATUS_ERROR
                )
                if attempts > max_retries:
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
                    attempt=attempts,
                )
                await asyncio.sleep(_BACKOFF_BASE_SECONDS**attempts)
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

            # ── non-200: execute the provider's documented policy ──────
            decision = status_policy(self.provider, response.status_code)
            if decision.action == RETRY_SAME_KEY:
                # Transient server error: exponential backoff, then
                # re-acquire and retry — the pool's model switch only
                # happens once the retry budget is spent. (Gemini's
                # troubleshooting guide: backoff on 5xx/408, never on
                # 4xx client errors.)
                self._record_attempt(
                    context, resolved_model, lease, _STATUS_ERROR
                )
                if attempts > max_retries:
                    raise LLMError(
                        f"{self.provider} returned {response.status_code} "
                        f"({decision.reason}) after {max_retries + 1} attempts",
                        details={
                            "provider": self.provider,
                            "model": resolved_model,
                            "status": response.status_code,
                            "reason": decision.reason,
                            **_error_body(response),
                        },
                    )
                logger.warning(
                    "llm.status_retry",
                    provider=self.provider,
                    model=resolved_model,
                    status=response.status_code,
                    reason=decision.reason,
                    attempt=attempts,
                )
                await asyncio.sleep(_BACKOFF_BASE_SECONDS**attempts)
                continue
            self._execute_status_policy(
                response, attempts, max_retries, resolved_model, lease, context
            )
            # _execute_status_policy either raised, or asked for another
            # attempt (key rotation); loop around and re-acquire.

    # ------------------------------------------------------------------
    # Status-policy execution
    # ------------------------------------------------------------------

    def _execute_status_policy(
        self,
        response: httpx2.Response,
        attempts: int,
        max_retries: int,
        model: str,
        lease: KeyLease | None,
        context: "CallContext | None",
    ) -> None:
        """Act on one non-200 response exactly as its provider documents.

        Outcomes (mirroring :mod:`src.services.llm_status`):

        * ``rotate_key`` (429): arm the (key, model) quota cooldown, then
          retry on a *different key, same model* — no sleep, a different
          budget; raise :class:`LLMRateLimitError` when the attempt
          budget is spent or single-key mode leaves no key to rotate to.
        * ``disable_key`` (401/403): disable the key provider-wide, then
          rotate; raise :class:`LLMAuthError` when no rotation remains.
        * ``switch_model`` (503/404/413/501) and ``fail`` (400/422):
          raise immediately — re-keying cannot fix a model-level
          problem; the pool owns the next model/provider.

        (``retry_same_key`` — transient 5xx/408/409 — is handled inline
        by the attempt loop, which owns every ``asyncio.sleep``.)
        """
        status = response.status_code
        decision = status_policy(self.provider, status)
        error_detail = _error_body(response)

        if decision.action == ROTATE_KEY:
            retry_after = parse_retry_after(response.headers.get("retry-after"))
            quota = lease.quota if lease is not None else self.quota
            quota.mark_exhausted(retry_after)
            self._record_attempt(
                context, model, lease, _STATUS_RATE_LIMITED
            )
            if lease is not None and attempts <= max_retries:
                # Another key may still admit this request — rotate
                # immediately (no sleep: a different budget, not a
                # retry of the same one). The next acquire raises
                # LLMRateLimitError when nothing is left, so no extra
                # provider budget is ever spent.
                logger.warning(
                    "llm.rate_limit_rotate",
                    provider=self.provider,
                    model=model,
                    key=lease.key.alias,
                    attempt=attempts,
                    reason=decision.reason,
                )
                return
            effective_wait = (
                retry_after
                if retry_after is not None
                else quota.seconds_until_reset()
            )
            raise LLMRateLimitError(
                f"{self.provider} rate limit hit ({decision.reason})",
                retry_after=(
                    max(1, math.ceil(effective_wait))
                    if effective_wait is not None and effective_wait > 0
                    else None
                ),
                details={
                    "provider": self.provider,
                    "model": model,
                    "status": status,
                    **error_detail,
                },
            )

        if decision.action == DISABLE_KEY:
            self._record_attempt(
                context, model, lease, _STATUS_AUTH_ERROR
            )
            if (
                lease is not None
                and self._key_ring is not None
                and attempts <= max_retries
            ):
                # One bad credential must not take the provider down:
                # disable this key (provider-wide, an hour) and let the
                # next attempt pick a healthy one.
                self._key_ring.mark_key_failed(lease)
                return
            raise LLMAuthError(
                f"{self.provider} rejected the API key ({decision.reason})",
                details={
                    "provider": self.provider,
                    "model": model,
                    "status": status,
                    **error_detail,
                },
            )

        # SWITCH_MODEL (503/404/413/501) and FAIL (400/422): raise now.
        # Re-keying cannot fix a model-level problem, and sleeping only
        # delays the pool's move to the next model/provider.
        self._record_attempt(context, model, lease, _STATUS_ERROR)
        action = "switch_model" if decision.action == "switch_model" else "fail"
        raise LLMError(
            f"{self.provider} returned {status} ({decision.reason})",
            details={
                "provider": self.provider,
                "model": model,
                "status": status,
                "reason": decision.reason,
                "action": action,
                **error_detail,
            },
        )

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


def _error_body(response: httpx2.Response) -> dict[str, Any]:
    """Best-effort extraction of the provider's error payload.

    Both shapes seen across the OpenAI-compatible world are tolerated:
    the OpenAI form ``{"error": {"message", "type", "code"}}`` and
    Gemini's ``{"error": {"code", "message", "status"}}``. Only short
    strings ride along — log/diagnostic material, never user-facing.
    """
    try:
        data = response.json()
    except ValueError:
        return {"body": response.text[:300]}
    if not isinstance(data, dict):
        return {"body": str(data)[:300]}
    error = data.get("error")
    if isinstance(error, dict):
        return {
            key: str(value)[:300]
            for key, value in (
                ("error_message", error.get("message")),
                ("error_type", error.get("type")),
                ("error_status", error.get("status")),
            )
            if value is not None
        }
    return {"body": str(data)[:300]}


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

    Note: the ``sr`` client built here is an OpenAI-compatibility
    fallback only. The SR decision system is natively served by
    :class:`~src.agent.llm.sr.SystemOneClient` (the System One
    protocol); this entry exists so strict callers that historically
    requested all three clients keep working.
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


__all__ = [
    "LLMClient",
    "LLMResponse",
    "estimate_request_tokens",
    "make_llm_clients",
]
