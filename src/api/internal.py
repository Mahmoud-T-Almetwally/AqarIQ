"""Internal endpoints — shared-secret operations for GitHub Actions (§5).

Deliberately **not** mounted under the public API router. These are the
endpoints the CI/scheduled workflows call: deep health (the real probe
that touches Neon + Upstash, unlike the static ``/health``), ETL kicks
(later phases), and cache invalidation after a re-seed. ``/health``
stays the *only* unauthenticated probe — UptimeRobot pings it every
five minutes and must never wake Neon (§1).

Auth: ``Authorization: Bearer <secret>`` or ``X-Internal-Secret:
<secret>`` (see ``deps.require_internal_secret``). When
``INTERNAL_API_SECRET`` is unset the endpoints fail closed with a
configuration error rather than opening an unauthenticated hole.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from sqlalchemy import text

from src.api.deps import InternalAuthDep
from src.api.usage import router as usage_router
from src.core.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/internal", tags=["internal"], include_in_schema=False)
router.include_router(usage_router)

# The deep probe tolerates a cold start but not a dead database: Neon's
# worst-case wake is ~1.5 s, so anything past this is a real outage.
_DB_PROBE_TIMEOUT_SECONDS = 5.0


@router.get("/health")
async def deep_health(request: Request, _: InternalAuthDep) -> dict[str, Any]:
    """The real health probe: Neon + Upstash + version, authenticated.

    Called by GitHub Actions (scheduled deep checks) — never by
    UptimeRobot, which stays on the static ``/health`` (§1).
    """
    import asyncio

    checks: dict[str, Any] = {
        "version": request.app.state.settings.app_version,
        "database": {"configured": False, "ok": None},
        "redis": {"configured": False, "ok": None},
    }

    engine = getattr(request.app.state, "db_engine", None)
    if engine is not None:
        checks["database"]["configured"] = True
        try:
            async def _probe() -> bool:
                async with engine.connect() as connection:
                    await connection.execute(text("SELECT 1"))
                return True

            checks["database"]["ok"] = bool(
                await asyncio.wait_for(_probe(), timeout=_DB_PROBE_TIMEOUT_SECONDS)
            )
        except asyncio.TimeoutError:
            checks["database"]["ok"] = False
        except Exception as error:
            logger.error("internal.deep_health_db_failed", error=str(error))
            checks["database"]["ok"] = False

    redis = getattr(request.app.state, "redis", None)
    if redis is not None:
        checks["redis"]["configured"] = True
        checks["redis"]["ok"] = await redis.ping()

    overall = all(
        part["ok"] is not False
        for part in (checks["database"], checks["redis"])
    )
    return {"status": "ok" if overall else "degraded", "checks": checks}


@router.post("/cache/clear")
async def clear_cache(request: Request, _: InternalAuthDep) -> dict[str, Any]:
    """Invalidate the *response cache* (after a re-seed).

    Redis keys are namespaced ``rea:<env>:<kind>:<version>:…``; the
    version component is designed so a *bump* is the invalidation —
    old entries expire on their own TTL. For an explicit flush this
    endpoint deletes the current environment's **data-cache** keys
    (``props:`` / ``locs:`` / ``stats:``) via SCAN — never ``FLUSH``
    (the Upstash database may be shared), and never the whole
    namespace: the rate-limit and quota buckets live there too and
    must survive a re-seed.
    """
    redis = getattr(request.app.state, "redis", None)
    if redis is None:
        return {"status": "skipped", "reason": "redis_not_configured"}
    settings = request.app.state.settings
    namespace = settings.redis_namespace
    removed = 0
    for prefix in _CACHE_KEY_PREFIXES:
        removed += await _delete_prefix(redis.raw, namespace, prefix)
    logger.info("internal.cache_cleared", namespace=namespace, removed=removed)
    return {
        "status": "ok",
        "namespace": namespace,
        "removed": removed,
        "prefixes": list(_CACHE_KEY_PREFIXES),
    }


# The response-cache key families (repository layer): every cached
# entry lives under one of these kinds. Only these are scanned — the
# same namespace also holds the ``chat:quota:*`` rate-limit buckets
# and the LLM quota counters, and wiping those as a side effect of a
# re-seed would silently reset every user's abuse windows (audit M12).
_CACHE_KEY_PREFIXES = ("props:", "locs:", "stats:")


async def _delete_prefix(raw: Any, namespace: str, prefix: str, *, batch: int = 500) -> int:
    """SCAN + unlink every key under ``namespace:prefix`` (Upstash-safe:
    no KEYS, no FLUSHDB, quota/ratelimit buckets untouched)."""
    removed = 0
    cursor: int | str = 0
    while True:
        cursor, keys = await raw.scan(
            cursor=cursor, match=f"{namespace}:{prefix}*", count=batch
        )
        if keys:
            removed += int(await raw.unlink(*keys))
        if not cursor or int(cursor) == 0:
            break
    return removed


__all__ = ["router"]
