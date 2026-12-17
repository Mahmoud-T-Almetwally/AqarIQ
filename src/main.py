"""App factory + lifespan — the composition root of the single Render service.

One service, two roles (Project-Description §1): this FastAPI app serves
the API, and the same process will host the in-process ETL consumer
(§3) started from this lifespan. Free-tier realities drive the wiring:

* ``/health`` is **static** — no database, Redis, or AMQP calls (§1) — so
  UptimeRobot's 5-minute pings never wake Neon (a 5-min DB ping would
  burn ~180 CU-hrs against the 100 CU-hr cap) and never touch Upstash.
  A cold Render boot answers 200 before any infrastructure answers.
* Infrastructure connects at startup but a boot never *depends* on it:
  Redis is an optimization (§4 Tier 4), and Neon is *supposed* to sleep —
  an unreachable probe logs a warning and the app continues degraded,
  which is exactly the graceful-degradation story the platform is built
  on (§1: cached listings keep serving when compute is capped).
* Shutdown disposes in reverse startup order so pooled connections are
  returned cleanly across Render's daily restarts.

State contract (later phases read these from API dependencies):

* ``app.state.settings`` — the resolved :class:`Settings`;
* ``app.state.redis`` — :class:`RedisClient` or ``None`` (no URL);
* ``app.state.db_engine`` — :class:`AsyncEngine` or ``None``;
* ``app.state.db_session_factory`` — ``async_sessionmaker`` or ``None``;
* ``app.state.llm_tracker`` — :class:`UsageTracker` (always present);
* ``app.state.llm_rings`` — :class:`KeyRingSet` (always present);
* ``app.state.llm_pool`` — :class:`LLMPool` or ``None`` (no credentials);
* ``app.state.chat_rate_limiter`` — :class:`ChatRateLimiter`;
* ``app.state.query_embedder`` — :class:`QueryEmbedder` or ``None``;
* ``app.state.storage`` — :class:`StorageClient` or ``None``.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.agent.llm.pool import LLMStack, make_llm_stack
from src.agent.llm.telemetry import RedisUsageStore, telemetry_flush_loop
from src.agent.tools.semantic_search import QueryEmbedder
from src.api.internal import router as internal_router
from src.api.router import api_router
from src.core.config import Settings, get_settings
from src.core.exceptions import register_exception_handlers
from src.core.logging import (
    RequestContextMiddleware,
    get_logger,
    setup_logging,
)
from src.core.rate_limit import ChatRateLimiter
from src.db.session import (
    create_db_engine,
    create_session_factory,
    dispose_engine,
    ping_database,
)
from src.services.redis_client import RedisClient, make_redis_client
from src.services.storage_client import StorageClient, make_storage_client

logger = get_logger(__name__)

# Startup DB probe cap: Neon's worst-case cold start is ~1.5 s; anything
# slower than this is logged as degraded and left to per-request retry
# (the engine's pool_pre_ping handles a later recovery transparently).
_DB_STARTUP_PING_TIMEOUT_SECONDS = 3.0


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Connect Redis and the DB pool at startup; dispose at shutdown.

    Failures follow two different policies on purpose:

    * *configuration bugs* (missing/malformed URL) propagate — the
      process must not boot green on a broken config;
    * *environmental failures* (Neon asleep, Upstash blip, cold-start
      race) only log — the platform expects to run degraded, and
      ``/health`` must stay 200 so keep-alive keeps the service warm.

    The LLM stack (tracker + key rings + failover pool, Agent-LLM.md)
    boots unconditionally — telemetry and rings work without any
    provider credentials — while Redis, when configured, restores the
    persisted daily quota counters and receives a flush every
    ``llm_telemetry_flush_seconds`` plus one final flush on shutdown.
    """
    settings: Settings = app.state.settings
    logger.info(
        "app.starting",
        environment=settings.environment.value,
        version=settings.app_version,
    )

    # ── Redis (fast, never sleeps) — front of every hot read ──────────
    redis_client: RedisClient | None = None
    if settings.redis_url:
        redis_client = make_redis_client(settings)
        if await redis_client.ping():
            logger.info("app.redis_ready")
        else:
            logger.warning("app.redis_unreachable_cache_degraded")
    else:
        logger.info("app.redis_skipped_no_url")
    app.state.redis = redis_client

    # ── Database (engine creation is lazy; probe warms one connection) ─
    db_engine = None
    db_session_factory = None
    if settings.database_url:
        db_engine = create_db_engine(settings)
        db_session_factory = create_session_factory(db_engine)
        try:
            db_ready = await asyncio.wait_for(
                ping_database(db_engine),
                timeout=_DB_STARTUP_PING_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            db_ready = False
        if db_ready:
            logger.info("app.db_ready")
        else:
            logger.warning("app.db_unreachable_continuing_degraded")
    else:
        logger.info("app.db_skipped_no_url")
    app.state.db_engine = db_engine
    app.state.db_session_factory = db_session_factory

    # ── LLM stack: tracker, key rings, failover pool (Agent-LLM.md) ──
    # Boots without credentials (telemetry/rings still serve the usage
    # API); missing providers are a warning, not a boot failure — the
    # same graceful-degradation posture as the infrastructure above.
    # llm_telemetry_enabled gates only the Redis persistence below.
    stack: LLMStack | None = None
    flush_task: asyncio.Task[None] | None = None
    usage_store: RedisUsageStore | None = None
    stack = make_llm_stack(settings)
    app.state.llm_tracker = stack.tracker
    app.state.llm_rings = stack.rings
    app.state.llm_pool = stack.pool
    if redis_client is not None and settings.llm_telemetry_enabled:
        usage_store = RedisUsageStore(redis_client)
        restored = await usage_store.restore(stack.tracker)
        if restored:
            logger.info("app.llm_usage_restored", entries=restored)
        flush_task = asyncio.create_task(
            telemetry_flush_loop(
                usage_store,
                stack.tracker,
                settings.llm_telemetry_flush_seconds,
            )
        )
        logger.info(
            "app.llm_telemetry_flush_loop_started",
            interval_seconds=settings.llm_telemetry_flush_seconds,
        )

    # ── Agent layer: chat limiter, query embedder, lake client ─────
    # The chat rate limiter exists even without Redis (in-memory
    # fallback enforces the same fixed windows, core/rate_limit.py).
    app.state.chat_rate_limiter = ChatRateLimiter(settings, redis=redis_client)

    # Query-side embedding (semantic search); None without credentials.
    app.state.query_embedder = QueryEmbedder.from_settings(settings)

    # Object-lake client for chat attachments; unconfigured storage
    # leaves chat uploads on the local fallback (dev) and logs once.
    storage_client: StorageClient | None = None
    if (
        settings.s3_endpoint_url
        and settings.s3_bucket
        and settings.s3_access_key_id
        and settings.s3_secret_access_key
    ):
        try:
            storage_client = make_storage_client(settings)
        except Exception as error:  # noqa: BLE001 - degraded, not fatal
            logger.warning("app.storage_unavailable", error=str(error)[:200])
    else:
        logger.info("app.storage_skipped_not_configured")
    app.state.storage = storage_client

    # Deferred with the pivot (see docs/Project-Description.md §"Data
    # strategy"): the in-process RabbitMQ consumer (etl/consumer.py)
    # would start here, after Redis and DB are wired — it returns with
    # a future local re-crawl, not the static dataset.

    yield

    # ── Shutdown: reverse startup order ────────────────────────────────
    if getattr(app.state, "query_embedder", None) is not None:
        await app.state.query_embedder.aclose()
    app.state.query_embedder = None
    app.state.chat_rate_limiter = None
    app.state.storage = None
    if flush_task is not None:
        flush_task.cancel()
        await asyncio.gather(flush_task, return_exceptions=True)
    if usage_store is not None and stack is not None:
        # Final flush so a graceful deploy keeps the day counters exact
        # up to the second; degrades silently when Redis is already gone.
        try:
            await usage_store.flush(stack.tracker)
        except Exception as error:  # noqa: BLE001 - shutdown must proceed
            logger.warning("app.llm_usage_flush_failed", error=str(error))
    if stack is not None:
        await stack.aclose()
    app.state.llm_tracker = None
    app.state.llm_rings = None
    app.state.llm_pool = None

    if db_engine is not None:
        await dispose_engine(db_engine)
        logger.info("app.db_disposed")
    app.state.db_engine = None
    app.state.db_session_factory = None

    if redis_client is not None:
        await redis_client.aclose()
        logger.info("app.redis_closed")
    app.state.redis = None

    logger.info("app.stopped")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application; all heavy lifting lives in the lifespan.

    Entrypoint (Render): ``uvicorn src.main:create_app --factory``.
    Deliberately no module-level ``app``: settings resolution must not
    run at import time, or a broken local ``.env`` would break imports
    (tests, Alembic, tooling) that never asked for an application.
    """
    if settings is None:
        settings = get_settings()
    setup_logging(level=settings.log_level, json_logs=settings.log_json_resolved)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        lifespan=lifespan,
    )
    app.state.settings = settings

    # ── Middleware (order = outside-in) ──────────────────────────────────
    # CORS outermost so browser preflights never see an un-CORS-ed error
    # response; request-id context next, so access logs and the error
    # envelope share the correlation id.
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "Authorization", "X-Request-ID",
                            "X-Internal-Secret", "X-Device-ID"],
            expose_headers=["X-Request-ID"],
            max_age=600,
        )
    app.add_middleware(RequestContextMiddleware)

    # ── Errors: the uniform envelope (§5) ───────────────────────────────
    register_exception_handlers(app, debug=settings.debug_enabled)

    # ── Routers ──────────────────────────────────────────────────────────
    # The versioned public API (§5) and the shared-secret internal
    # surface (unlisted from the OpenAPI schema by its router flag).
    app.include_router(api_router, prefix=settings.api_v1_prefix)
    app.include_router(internal_router)

    @app.get("/health")
    async def health() -> dict[str, str]:
        """Static liveness probe — UptimeRobot-only (§1).

        Deliberately touches no infrastructure: no DB, no Redis, no AMQP,
        so a 5-minute ping cadence never keeps Neon awake or spends
        Upstash commands, and a cold boot answers 200 immediately.
        """
        return {"status": "ok"}

    return app


__all__ = ["create_app", "lifespan"]
