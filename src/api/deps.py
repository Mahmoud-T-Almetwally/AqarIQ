"""FastAPI dependencies — request-scoped wiring (§5, §7).

The composition root (``main.py``) builds infrastructure once at startup
and hangs it on ``app.state``; these dependencies hand each request a
short-lived session and repository instances. The design keeps two
properties that matter for the free-tier deployment:

* **Neon stays sleepy.** A session is created per request but the engine
  pool (``pool_pre_ping``) recycles autosuspended connections
  transparently; a cold start costs 0.5–1.5 s on the *first* request
  after idle, which Redis absorbs for hot queries (§1).
* **Overriding is trivial.** Every dependency reads ``app.state`` names
  that tests (and later the agent tools) can swap with
  ``app.dependency_overrides`` — no global singletons anywhere.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Header, Request
from fastapi.security.utils import get_authorization_scheme_param
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.agent.llm.pool import LLMPool
from src.agent.tools.semantic_search import QueryEmbedder
from src.core.config import Settings, get_settings
from src.core.exceptions import ConfigurationError, DatabaseError, PermissionDeniedError
from src.core.rate_limit import ChatRateLimiter
from src.core.security import ChatIdentity, resolve_chat_identity
from src.db.repositories.locations import LocationsRepository
from src.db.repositories.market_stats import MarketStatsRepository
from src.db.repositories.properties import PropertiesRepository
from src.services.redis_client import RedisClient
from src.services.storage_client import StorageClient


def get_request_settings(request: Request) -> Settings:
    """The settings instance the app booted with (never re-resolved)."""
    settings: Settings | None = getattr(request.app.state, "settings", None)
    if settings is None:  # pragma: no cover - defensive; factory always sets it
        settings = get_settings()
    return settings


SettingsDep = Annotated[Settings, Depends(get_request_settings)]


def get_session_factory(request: Request) -> async_sessionmaker[AsyncSession]:
    factory = getattr(request.app.state, "db_session_factory", None)
    if factory is None:
        from src.core.exceptions import DatabaseError

        raise DatabaseError(
            "Database is not configured on this instance.",
            details={"hint": "set DATABASE_URL"},
        )
    return factory


async def get_session(
    factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_session_factory)],
) -> AsyncIterator[AsyncSession]:
    """One session per request; rollback on any escape (the request is
    read-only, so a commit is never needed)."""
    async with factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


SessionDep = Annotated[AsyncSession, Depends(get_session)]


def get_redis(request: Request) -> RedisClient | None:
    """The cache, or ``None`` when not configured — repositories degrade."""
    return getattr(request.app.state, "redis", None)


RedisDep = Annotated[RedisClient | None, Depends(get_redis)]


def get_cache_version(request: Request) -> str:
    """Cache version key: bump to invalidate every cached response (a
    re-seed sets it via the ``CACHE_VERSION`` env var)."""
    settings: Settings = request.app.state.settings
    return settings.cache_version


CacheVersionDep = Annotated[str, Depends(get_cache_version)]


# ---------------------------------------------------------------------------
# Repositories
# ---------------------------------------------------------------------------


def make_properties_repo(
    session: SessionDep,
    redis: RedisDep,
    cache_version: CacheVersionDep,
) -> PropertiesRepository:
    return PropertiesRepository(session, redis=redis, cache_version=cache_version)


def make_locations_repo(
    session: SessionDep,
    redis: RedisDep,
    cache_version: CacheVersionDep,
) -> LocationsRepository:
    return LocationsRepository(session, redis=redis, cache_version=cache_version)


def make_stats_repo(
    session: SessionDep,
    redis: RedisDep,
    cache_version: CacheVersionDep,
) -> MarketStatsRepository:
    return MarketStatsRepository(session, redis=redis, cache_version=cache_version)


PropertiesRepoDep = Annotated[PropertiesRepository, Depends(make_properties_repo)]
LocationsRepoDep = Annotated[LocationsRepository, Depends(make_locations_repo)]
StatsRepoDep = Annotated[MarketStatsRepository, Depends(make_stats_repo)]


# ---------------------------------------------------------------------------
# Chat / agent layer (§4)
# ---------------------------------------------------------------------------


@dataclass
class ChatDeps:
    """Everything one chat request needs, resolved once.

    A dataclass (not a pile of separate dependencies) because the chat
    handlers share the whole bundle — identity, limiter, LLM pool,
    embedder, storage, session factory — and passing eight Annotated
    parameters per endpoint would hide the wiring the tests need to
    override in one place.
    """

    settings: Settings
    identity: ChatIdentity
    limiter: ChatRateLimiter
    session_factory: async_sessionmaker[AsyncSession]
    pool: LLMPool | None
    query_embedder: QueryEmbedder | None
    redis: RedisClient | None
    storage: StorageClient | None


async def get_chat_deps(request: Request) -> ChatDeps:
    """Resolve the chat bundle from app.state (tests override this).

    Raises the standard 503 DatabaseError when no database is
    configured — the chat surface is persistence-backed (sessions,
    messages), so a database-less deployment cannot serve it, unlike
    the (hypothetically) cache-only read paths.
    """
    settings: Settings = request.app.state.settings
    factory = getattr(request.app.state, "db_session_factory", None)
    if factory is None:
        raise DatabaseError(
            "Chat is unavailable (database not configured).",
            details={"hint": "set DATABASE_URL"},
        )
    identity = resolve_chat_identity(
        request, pepper_secret=settings.secret_key
    )
    return ChatDeps(
        settings=settings,
        identity=identity,
        limiter=get_chat_rate_limiter(request),
        session_factory=factory,
        pool=getattr(request.app.state, "llm_pool", None),
        query_embedder=get_query_embedder(request),
        redis=getattr(request.app.state, "redis", None),
        storage=getattr(request.app.state, "storage", None),
    )


def get_chat_rate_limiter(request: Request | None = None) -> ChatRateLimiter:
    """The app's chat limiter (built lazily once; Redis optional)."""
    if request is not None:
        limiter = getattr(request.app.state, "chat_rate_limiter", None)
        if limiter is not None:
            return limiter
    from src.core.rate_limit import ChatRateLimiter as _Limiter

    return _Limiter(
        get_request_settings(request) if request is not None else get_settings(),
        redis=getattr(request.app.state, "redis", None)
        if request is not None
        else None,
    )


def get_query_embedder(request: Request | None = None) -> QueryEmbedder | None:
    """The shared query embedder (None when no Gemini credentials)."""
    if request is None:
        return None
    return getattr(request.app.state, "query_embedder", None)


def resolve_identity(request: Request) -> ChatIdentity:
    """Request identity for endpoints that need only the label."""
    settings: Settings = request.app.state.settings
    return resolve_chat_identity(request, pepper_secret=settings.secret_key)


ChatDepsDep = Annotated[ChatDeps, Depends(get_chat_deps)]


# ---------------------------------------------------------------------------
# Internal endpoints (shared secret, §5)
# ---------------------------------------------------------------------------

_AUTH_SCHEMES = {"bearer", "x-internal-secret"}


async def require_internal_secret(
    request: Request,
    settings: SettingsDep,
    authorization: Annotated[
        str | None, Header(include_in_schema=False)
    ] = None,
    x_internal_secret: Annotated[
        str | None, Header(include_in_schema=False)
    ] = None,
) -> None:
    """Shared-secret guard for ``/internal/*`` (GitHub Actions, deep
    health checks — §5).

    Two accepted transports, both constant-time compared:

    * ``Authorization: Bearer <secret>`` (standard clients);
    * ``X-Internal-Secret: <secret>`` (curl one-liners in workflows).

    The 403 (not 401) is deliberate: there is no login flow to provoke,
    and a distinct code keeps auth failures out of the not-authenticated
    analytics bucket.
    """
    configured = settings.internal_api_secret
    secret_value = (
        configured.get_secret_value().strip() if configured is not None else ""
    )
    if not secret_value:
        raise ConfigurationError(
            "INTERNAL_API_SECRET is not configured; internal endpoints "
            "are disabled.",
        )

    presented: str | None = None
    if authorization is not None:
        scheme, param = get_authorization_scheme_param(authorization)
        if scheme.lower() in _AUTH_SCHEMES and param:
            presented = param.strip()
    if presented is None and x_internal_secret is not None:
        presented = x_internal_secret.strip()

    if presented is None or not _secrets_equal(presented, secret_value):
        raise PermissionDeniedError("Invalid or missing internal secret.")


InternalAuthDep = Annotated[None, Depends(require_internal_secret)]


def _secrets_equal(presented: str, expected: str) -> bool:
    """Constant-time comparison (``hmac.compare_digest`` accepts str)."""
    import hmac

    return hmac.compare_digest(presented.encode(), expected.encode())


__all__ = [
    "CacheVersionDep",
    "ChatDeps",
    "ChatDepsDep",
    "InternalAuthDep",
    "LocationsRepoDep",
    "PropertiesRepoDep",
    "RedisDep",
    "SessionDep",
    "SettingsDep",
    "StatsRepoDep",
    "get_cache_version",
    "get_chat_deps",
    "get_query_embedder",
    "get_redis",
    "get_request_settings",
    "get_session",
    "get_session_factory",
    "make_locations_repo",
    "make_properties_repo",
    "make_stats_repo",
    "require_internal_secret",
    "resolve_identity",
]
