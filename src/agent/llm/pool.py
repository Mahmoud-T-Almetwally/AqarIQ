"""The failover pool — task chains × key rotation × decisions × telemetry.

Two entry points own the "spend the right budget on the right task"
policy (Project-Description §4):

**:meth:`LLMPool.chat`** — one logical generative call:

1. resolve the failover chain for the *task*
   (:func:`~src.agent.llm.routing.resolve_chain` — env-overridable,
   catalog-validated);
2. for each model in order, find its provider client and call it with
   full telemetry attribution; the client (ring mode) picks the key,
   rotates on 429 s / dead keys and settles token usage internally;
3. any :class:`LLMError` — rate-limited, timed out, auth-dead, bad
   response, **or the documented switch-model statuses (503/404/413,
   handled by :mod:`src.services.llm_status`)** — fails over to the
   next model. A rate-limited model costs zero extra requests because
   the ring's admission control fails fast *before* the network; a
   503 s out immediately because re-keying cannot help;
4. exactly one logical-call telemetry event records what the user
   experienced: final status, latency, tokens, the models tried and
   the error codes that pushed the chain along.

**:meth:`LLMPool.decide`** — one logical *decision* call on the SR
system (agent loop step 2): typed questions about a state, answered by
the vLLM-SR decision model over the native System One protocol
(:mod:`src.agent.llm.sr`) with calibrated probabilities. The decision
chain is single-model by design (§4 Layer 1: keys created from one IP
share budgets, one key only); SR failures raise so the intent layer's
heuristic floor answers — never blocking the turn.

The pool never *waits* on rate limits — pacing is the caller's policy
(the ETL extractor sleeps out TPM windows; chat fails over instead).
When a whole chain is spent the pool raises one :class:`LLMError`
summarizing every model's failure code, so the API layer can surface a
single, honest error.

``make_llm_stack`` is the composition root the app factory uses: it
builds the tracker, the key rings, whichever provider clients the
configured credentials allow (partial stacks are fine locally — an
absent provider simply fails over), and the System One client when the
SR deployment is configured.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from src.agent.llm.keys import KeyRingSet
from src.agent.llm.quotas import resolve_provider
from src.agent.llm.routing import resolve_chain
from src.agent.llm.sr import DecisionResponse, SystemOneClient
from src.agent.llm.telemetry import (
    ATTEMPT_OK,
    CallContext,
    UsageEvent,
    UsageTracker,
)
from src.core.config import Settings
from src.core.exceptions import LLMError
from src.core.logging import get_logger
from src.services.llm_client import LLMClient, LLMResponse

logger = get_logger(__name__)


@dataclass
class LLMStack:
    """The tracker, rings, decision client and pool the app boots with.

    ``pool`` is ``None`` when no provider credentials are configured at
    all (local/test); the tracker and rings still exist so the usage API
    and tests have a stable surface.
    """

    tracker: UsageTracker
    rings: KeyRingSet
    pool: LLMPool | None
    # The native SR decision client, when configured (also reachable
    # through the pool's decide() — exposed for direct callers/tests).
    sr_client: SystemOneClient | None = None

    async def aclose(self) -> None:
        if self.pool is not None:
            await self.pool.aclose()
        elif self.sr_client is not None:
            await self.sr_client.aclose()


class LLMPool:
    """Task-aware chat completions and decisions, with failover."""

    def __init__(
        self,
        *,
        clients: dict[str, LLMClient],
        rings: KeyRingSet,
        tracker: UsageTracker,
        settings: Settings,
        sr_client: SystemOneClient | None = None,
    ) -> None:
        self._clients = clients
        self._rings = rings
        self.tracker = tracker
        self._settings = settings
        self._sr_client = sr_client

    @property
    def rings(self) -> KeyRingSet:
        return self._rings

    @property
    def clients(self) -> dict[str, LLMClient]:
        return dict(self._clients)

    @property
    def sr_client(self) -> SystemOneClient | None:
        return self._sr_client

    async def aclose(self) -> None:
        for client in self._clients.values():
            await client.aclose()
        if self._sr_client is not None:
            await self._sr_client.aclose()

    # ------------------------------------------------------------------
    # Generative calls (OpenAI-compatible providers)
    # ------------------------------------------------------------------

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        task: str = "chat_synthesis",
        model: str | None = None,
        tool: str | None = None,
        user_id: str | None = None,
        device_id: str | None = None,
        session_id: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        response_json: bool = False,
    ) -> LLMResponse:
        """One logical LLM call, failing over along the task's chain.

        Args:
            task: Task profile name (``routing.TASK_PROFILES``) whose
                chain to follow; ``model`` overrides the chain with a
                single explicit model.
            tool / user_id / device_id / session_id: telemetry
                attribution — opaque labels from the API layer.
        """
        chain = [model] if model else resolve_chain(task, self._settings)
        context = CallContext(
            task=task,
            tool=tool,
            user_id=user_id,
            device_id=device_id,
            session_id=session_id,
        )
        started = time.monotonic()
        failures: list[tuple[str, str]] = []

        for model_id in chain:
            provider = resolve_provider(model_id)
            if provider is None:  # resolve_chain already guards this
                failures.append((model_id, "unresolvable"))
                continue
            client = self._clients.get(provider)
            if client is None:
                failures.append((model_id, "no_client"))
                logger.warning(
                    "pool.provider_missing",
                    model=model_id,
                    provider=provider,
                    task=task,
                )
                continue
            try:
                response = await client.chat(
                    messages,
                    model=model_id,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_json=response_json,
                    context=context,
                )
            except LLMError as error:
                # Every deliberate client failure — rate-limited, timed
                # out, auth-dead, bad response, or a documented
                # switch-model status (503 service unavailable, 404
                # model gone, 413 too large) — fails over to the next
                # model. Rate-limited models cost zero extra requests
                # (ring admission control fails before the network);
                # 503/404/413 raise before any retry is wasted.
                failures.append((model_id, error.code))
                logger.warning(
                    "pool.model_failed_over",
                    task=task,
                    model=model_id,
                    provider=provider,
                    error_code=error.code,
                    message=str(error),
                )
                continue
            self.tracker.record_call(
                UsageEvent(
                    timestamp=time.time(),
                    task=task,
                    status=ATTEMPT_OK,
                    latency_ms=(time.monotonic() - started) * 1000.0,
                    provider=provider,
                    model=response.model,
                    key=response.key,
                    tool=tool,
                    user_id=user_id,
                    device_id=device_id,
                    session_id=session_id,
                    attempts=response.attempts,
                    tokens_in=(response.usage or {}).get("prompt_tokens"),
                    tokens_out=(response.usage or {}).get("completion_tokens"),
                    models_tried=tuple(f"{m} ({code})" for m, code in failures),
                )
            )
            return response

        status = self._aggregate_status(failures)
        self.tracker.record_call(
            UsageEvent(
                timestamp=time.time(),
                task=task,
                status=status,
                latency_ms=(time.monotonic() - started) * 1000.0,
                provider=resolve_provider(chain[-1]) or "(unknown)",
                model=chain[-1],
                key=None,
                tool=tool,
                user_id=user_id,
                device_id=device_id,
                session_id=session_id,
                models_tried=tuple(f"{m} ({code})" for m, code in failures),
                error_code=status,
            )
        )
        raise LLMError(
            f"all models failed for task {task!r}",
            details={
                "task": task,
                "models": [
                    {"model": model_id, "error": code} for model_id, code in failures
                ],
            },
        )

    # ------------------------------------------------------------------
    # Decision calls (the SR decision system, System One protocol)
    # ------------------------------------------------------------------

    async def decide(
        self,
        state: str | dict[str, Any],
        questions: dict[str, dict[str, Any]],
        *,
        task: str = "intent_routing",
        model: str | None = None,
        tool: str | None = None,
        user_id: str | None = None,
        device_id: str | None = None,
        session_id: str | None = None,
    ) -> DecisionResponse:
        """One logical decision call: typed questions about a state.

        The chain (``intent_routing`` → the configured SR decision
        model) is single-model and single-key by design; an unresolvable
        or unconfigured decision model raises :class:`LLMError` so the
        caller's heuristic floor takes over.
        """
        chain = [model] if model else resolve_chain(task, self._settings)
        context = CallContext(
            task=task,
            tool=tool,
            user_id=user_id,
            device_id=device_id,
            session_id=session_id,
        )
        started = time.monotonic()
        failures: list[tuple[str, str]] = []

        for model_id in chain:
            provider = resolve_provider(model_id)
            if provider != "sr":
                failures.append((model_id, "not_decision_model"))
                continue
            if self._sr_client is None:
                failures.append((model_id, "no_client"))
                logger.warning(
                    "pool.sr_client_missing",
                    model=model_id,
                    task=task,
                )
                continue
            try:
                response = await self._sr_client.decide(
                    state, questions, model=model_id, context=context
                )
            except LLMError as error:
                failures.append((model_id, error.code))
                logger.warning(
                    "pool.decision_failed_over",
                    task=task,
                    model=model_id,
                    error_code=error.code,
                    message=str(error),
                )
                continue
            self.tracker.record_call(
                UsageEvent(
                    timestamp=time.time(),
                    task=task,
                    status=ATTEMPT_OK,
                    latency_ms=(time.monotonic() - started) * 1000.0,
                    provider="sr",
                    model=response.model,
                    key=None,
                    tool=tool,
                    user_id=user_id,
                    device_id=device_id,
                    session_id=session_id,
                    attempts=response.attempts,
                    tokens_in=(response.usage or {}).get("input_tokens"),
                    tokens_out=(response.usage or {}).get("output_tokens"),
                    models_tried=tuple(f"{m} ({code})" for m, code in failures),
                )
            )
            return response

        status = self._aggregate_status(failures)
        self.tracker.record_call(
            UsageEvent(
                timestamp=time.time(),
                task=task,
                status=status,
                latency_ms=(time.monotonic() - started) * 1000.0,
                provider="sr",
                model=chain[-1],
                key=None,
                tool=tool,
                user_id=user_id,
                device_id=device_id,
                session_id=session_id,
                models_tried=tuple(f"{m} ({code})" for m, code in failures),
                error_code=status,
            )
        )
        raise LLMError(
            f"decision call failed for task {task!r}",
            details={
                "task": task,
                "models": [
                    {"model": model_id, "error": code} for model_id, code in failures
                ],
            },
        )

    @staticmethod
    def _aggregate_status(failures: list[tuple[str, str]]) -> str:
        codes = {code for _, code in failures}
        for code, status in (
            ("llm_rate_limited", "rate_limited"),
            ("llm_timeout", "timeout"),
            ("llm_auth_error", "auth_error"),
            ("no_client", "unavailable"),
        ):
            if codes == {code}:
                return status
        return "error"


def make_llm_stack(
    settings: Settings,
    *,
    http_client: Any | None = None,
) -> LLMStack:
    """Tracker + rings + decision client + pool from settings (the app
    factory's wiring).

    Missing providers are *not* errors: each provider is built only when
    its credentials exist, so a local environment with just a Groq key
    still gets a working (partial) pool; a chain model whose provider is
    absent simply fails over and is reported as ``unavailable`` in
    telemetry. No credentials at all yields a stack with an empty pool.

    Every task chain is resolved here — the fail-fast contract
    (Agent-LLM.md §4: "unknown ids fail at startup"): a typo in an
    ``LLM_CHAIN_*`` override raises :class:`ConfigurationError` at boot
    rather than a bare ``ValueError`` at the first chat message (which
    is not an ``LLMError``, so it would bypass failover and the API
    exception handlers and 500 every turn with no boot-time signal).
    """
    from src.core.exceptions import ConfigurationError
    from src.agent.llm.routing import TASK_PROFILES

    for profile in TASK_PROFILES.values():
        try:
            resolve_chain(profile.name, settings)
        except ValueError as error:
            raise ConfigurationError(
                f"Invalid LLM chain for task {profile.name!r}: {error}",
                details={"task": profile.name},
            ) from error

    tracker = UsageTracker(
        max_events=settings.llm_telemetry_max_events,
        max_dimension_values=settings.llm_telemetry_max_dimension_values,
    )
    rings = KeyRingSet.from_settings(settings, tracker=tracker)

    clients: dict[str, LLMClient] = {}

    def _secret(field: str) -> str | None:
        value = getattr(settings, field)
        if value is None:
            return None
        return value.get_secret_value()

    gemini_ring = rings.get("gemini")
    groq_ring = rings.get("groq")
    if gemini_ring is not None and gemini_ring.size > 0:
        clients["gemini"] = LLMClient(
            provider="gemini",
            base_url=settings.gemini_base_url,
            default_model=settings.gemini_primary_model,
            settings=settings,
            key_ring=gemini_ring,
            tracker=tracker,
            http_client=http_client,
        )
    elif (key := _secret("gemini_api_key")):
        clients["gemini"] = LLMClient(
            provider="gemini",
            base_url=settings.gemini_base_url,
            api_key=key,
            default_model=settings.gemini_primary_model,
            settings=settings,
            tracker=tracker,
            http_client=http_client,
        )
    if groq_ring is not None and groq_ring.size > 0:
        clients["groq"] = LLMClient(
            provider="groq",
            base_url=settings.groq_base_url,
            default_model=settings.groq_model,
            settings=settings,
            key_ring=groq_ring,
            tracker=tracker,
            http_client=http_client,
        )
    elif (key := _secret("groq_api_key")):
        clients["groq"] = LLMClient(
            provider="groq",
            base_url=settings.groq_base_url,
            api_key=key,
            default_model=settings.groq_model,
            settings=settings,
            tracker=tracker,
            http_client=http_client,
        )

    # The SR decision system: native System One client, built whenever
    # the deployment is configured (single key by design, §4 Layer 1).
    sr_client: SystemOneClient | None = None
    sr_key = _secret("sr_api_key")
    if sr_key and settings.sr_base_url:
        sr_client = SystemOneClient(
            base_url=settings.sr_base_url,
            api_key=sr_key,
            default_model=settings.sr_router_model,
            settings=settings,
            http_client=http_client,
            tracker=tracker,
        )

    pool = LLMPool(
        clients=clients,
        rings=rings,
        tracker=tracker,
        settings=settings,
        sr_client=sr_client,
    ) if (clients or sr_client) else None
    logger.info(
        "llm.stack_ready",
        providers=sorted(clients),
        gemini_keys=gemini_ring.size if gemini_ring else 0,
        groq_keys=groq_ring.size if groq_ring else 0,
        sr_decision=bool(sr_client),
        pool=bool(clients or sr_client),
    )
    return LLMStack(
        tracker=tracker, rings=rings, pool=pool, sr_client=sr_client
    )


__all__ = ["LLMPool", "LLMStack", "make_llm_stack"]
