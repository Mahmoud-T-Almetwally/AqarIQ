"""Smoke check: core + service + storage layers wired together, outside pytest.

Simulates what the app factory (src/main.py) will do: load settings,
configure logging, exercise the service factories against fakes, show the
rate-limit fail-fast path, and render the Alembic chain offline. No
network, no broker, no database.

Run from the repo root: PYTHONPATH=. python scripts/smoke_core.py
"""

from __future__ import annotations

import asyncio
import logging
import os

import httpx2
from fakeredis import FakeAsyncRedis

from src.core import (
    ConfigurationError,
    Settings,
    get_logger,
    setup_logging,
)
from src.services import (
    RateLimitRegistry,
    make_llm_clients,
    make_mq_client,
    make_redis_client,
)


def core_smoke(settings: Settings, logger) -> None:
    logger.info(
        "smoke.startup",
        app=settings.app_name,
        version=settings.app_version,
        environment=settings.environment.value,
        debug=settings.debug_enabled,
    )
    print("safe_summary:", settings.safe_summary())

    # Production fail-fast: a production environment without secrets must
    # refuse to construct, listing everything that is missing.
    try:
        Settings(_env_file=None, environment="production")
    except ConfigurationError as error:
        print("production validation OK ->", error.message[:110], "…")

    # Environment-driven formatting: JSON mode renders JSON lines.
    json_like = Settings(_env_file=None, environment="local", log_json=True)
    setup_logging(level=json_like.log_level, json_logs=True)
    logging.getLogger("smoke.foreign").info(
        "foreign logger line goes through the same processors"
    )
    logger.info("smoke.json_mode")


async def services_smoke(settings: Settings, logger) -> None:
    # ── Redis wrapper over fakeredis ────────────────────────────────────
    redis = make_redis_client(settings, client=FakeAsyncRedis(decode_responses=True))
    await redis.set_json("smoke", {"phase": "services"})
    assert await redis.get_json("smoke") == {"phase": "services"}
    count = await redis.incr_with_ttl("smoke:counter", ttl_seconds=60)
    print(f"redis OK: cached value read back, counter at {count}")
    await redis.aclose()

    # ── Rate-limit aware LLM client (mock transport) ───────────────────
    registry = RateLimitRegistry()
    llm_settings = Settings(
        _env_file=None,
        environment=settings.environment.value,
        gemini_api_key="smoke-key",
        groq_api_key="smoke-key",
        sr_api_key="smoke-key",
        sr_base_url="https://sr.test/v1",
    )

    async def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={"choices": [{"message": {"content": "smoke answer"}}]},
            headers={"x-ratelimit-remaining-requests": "0",
                     "x-ratelimit-reset-requests": "45s"},
        )

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    clients = make_llm_clients(llm_settings, registry=registry, http_client=http)
    answer = await clients["gemini"].chat([{"role": "user", "content": "hi"}])
    print(f"llm OK: answered {answer.content!r}; remaining={answer.provider}:0")
    # Quota hit zero on the response → next call must fail fast locally.
    try:
        await clients["gemini"].chat([{"role": "user", "content": "again"}])
        raise SystemExit("fail-fast did not trigger")
    except Exception as error:  # LLMRateLimitError
        print(f"llm fail-fast OK -> {type(error).__name__}: {error}")
    await http.aclose()

    # ── MQ client against a closed connection (reconnect refused) ──────
    mq = make_mq_client(settings)
    try:
        await mq.is_healthy()
        print("mq OK: health probe returned (no broker configured)")
    except Exception as error:
        print(f"mq degraded as designed -> {type(error).__name__}")


def storage_smoke(settings: Settings) -> None:
    from sqlalchemy import text
    from src.db import (
        Base,
        create_db_engine,
        create_session_factory,
        dispose_engine,
        session_scope,
    )

    tables = sorted(Base.metadata.tables)
    print(f"models OK: {len(tables)} tables -> {', '.join(tables)}")

    # Alembic chain rendered offline: the exact SQL a fresh Neon branch
    # would run (extensions → core → chat → market_stats + HNSW).
    os.environ["DATABASE_URL"] = (
        "postgresql://smoke:smoke@ep-smoke-pooler.eu-central-1.aws.neon.tech/db"
    )
    try:
        import io
        from contextlib import redirect_stdout

        from alembic import command
        from alembic.config import Config

        buffer = io.StringIO()
        with redirect_stdout(buffer):
            command.upgrade(Config("alembic.ini"), "head", sql=True)
        sql = buffer.getvalue()
        markers = [
            'CREATE EXTENSION IF NOT EXISTS "postgis"',
            'CREATE EXTENSION IF NOT EXISTS "vector"',
            "USING hnsw (embedding halfvec_cosine_ops)",
            "GENERATED ALWAYS AS (to_tsvector('simple', title_normalized))",
        ]
        missing = [m for m in markers if m not in sql]
        print(f"alembic OK: chain 0001→head renders ({len(sql.splitlines())} SQL lines)"
              + (f"; MISSING {missing}" if missing else ""))
    finally:
        os.environ.pop("DATABASE_URL", None)

    # Session discipline over sqlite (the real code path, async).
    async def _session_roundtrip() -> None:
        engine = create_db_engine(settings, url="sqlite+aiosqlite://")
        factory = create_session_factory(engine)
        try:
            async with engine.begin() as connection:
                await connection.execute(text(
                    "CREATE TABLE widget (id INTEGER PRIMARY KEY, name TEXT)"
                ))
            async with session_scope(factory) as session:
                await session.execute(
                    text("INSERT INTO widget (name) VALUES ('storage-smoke')")
                )
            async with session_scope(factory) as session:
                name = (await session.execute(
                    text("SELECT name FROM widget")
                )).scalar_one()
            print(f"session OK: committed and read back {name!r}")
        finally:
            await dispose_engine(engine)

    asyncio.run(_session_roundtrip())


async def app_smoke(settings: Settings) -> None:
    """The real app factory: boot the lifespan, answer /health, shut down.

    Local settings carry no URLs, so this exercises the graceful boot:
    static 200 from /health with both pools skipped — exactly what a
    cold CI instance or a UptimeRobot ping sees.
    """
    from httpx2 import ASGITransport, AsyncClient

    from src.main import create_app, lifespan

    app = create_app(settings)
    async with lifespan(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(
            transport=transport, base_url="http://smoke"
        ) as client:
            response = await client.get("/health")
        wiring = {
            "redis": "wired" if app.state.redis is not None else "skipped",
            "db": "wired" if app.state.db_engine is not None else "skipped",
        }
    cleared = (
        app.state.redis is None and app.state.db_engine is None
    )
    print(
        f"app OK: /health -> {response.status_code} {response.json()}; "
        f"redis={wiring['redis']}, db={wiring['db']}, "
        f"state_cleared_on_shutdown={cleared}"
    )


def main() -> None:
    # Deterministic local defaults: a developer's .env may point at their
    # own infrastructure (or hold experimental values); the smoke run
    # exercises code paths, not the developer's environment.
    settings = Settings(_env_file=None)
    setup_logging(level=settings.log_level, json_logs=settings.log_json_resolved)
    logger = get_logger("smoke")
    core_smoke(settings, logger)
    asyncio.run(services_smoke(settings, logger))
    storage_smoke(settings)
    asyncio.run(app_smoke(settings))
    asyncio.run(api_smoke())
    asyncio.run(chat_smoke())


async def api_smoke() -> None:
    """The API surface, offline: routes, OpenAPI, validation, auth, cache.

    Repositories are overridden with in-memory fakes (the same technique
    as tests/unit/api) — CI proves the wiring without any database;
    scripts/verify_api_live.py is the tier that runs the real SQL.
    """
    from httpx2 import ASGITransport, AsyncClient

    from src.api.deps import (
        make_locations_repo,
        make_properties_repo,
        make_stats_repo,
    )
    from src.main import create_app

    class _FakeProps:
        async def search(self, filters):
            return ([{
                "id": 1, "property_type": "apartment", "title": "smoke",
                "size_m2": "100", "bedrooms": 2, "bathrooms": 1,
                "price_egp": "1000000", "price_per_m2": "10000",
                "amenities": [], "markers": [], "listing_count": 1,
                "image_urls": [], "location": {"id": 1, "governorate": "Cairo",
                "city": "New Cairo", "compound": None, "name_normalized": "new_cairo"},
            }], 1)

        async def count(self, filters):
            return 1

        async def map_search(self, filters):
            return ([{
                "type": "Feature", "id": 1,
                "geometry": {"type": "Point", "coordinates": [31.4, 30.0]},
                "properties": {"id": 1, "property_type": "apartment"},
            }], 1)

        async def facets(self, filters):
            return {"property_type": [("apartment", 1)]}

        async def price_stats(self, filters):
            return {"count": 1, "min_price": "1000000", "max_price": "1000000"}

        async def get_detail(self, property_id, *, include_inactive=False):
            from src.core.exceptions import NotFoundError

            if property_id != 1:
                raise NotFoundError(f"Property {property_id} not found.")
            return {
                "id": 1, "property_type": "apartment", "title": "smoke",
                "size_m2": "100", "bedrooms": 2, "bathrooms": 1,
                "price_egp": "1000000", "price_per_m2": "10000",
                "amenities": [], "markers": [], "listing_count": 1,
                "image_urls": [], "location": {"id": 1, "governorate": "Cairo",
                "city": "New Cairo", "compound": None, "name_normalized": "new_cairo"},
                "description": "smoke unit", "floor_plan_urls": [],
                "master_plan_url": None, "listings": [],
            }

        async def developer_autocomplete(self, prefix):
            return [{"developer_name": "Smoke Dev", "property_count": 1}]

        async def platform_counts(self):
            return [{"platform": "nawy", "listing_count": 1}]

    class _FakeLocs:
        async def tree(self):
            return {"governorates": [], "total_properties": 0}

        async def get(self, location_id):
            from src.core.exceptions import NotFoundError

            raise NotFoundError("not found")

        async def boundary(self, location_id):
            from src.core.exceptions import NotFoundError

            raise NotFoundError("not found")

        async def autocomplete(self, query, *, limit=10):
            return []

    class _FakeStats:
        async def series(self, **kwargs):
            return []

        async def summary(self, **kwargs):
            return []

    app = create_app(Settings(
        _env_file=None, environment="test", internal_api_secret="smoke-secret",
    ))
    app.dependency_overrides[make_properties_repo] = lambda: _FakeProps()
    app.dependency_overrides[make_locations_repo] = lambda: _FakeLocs()
    app.dependency_overrides[make_stats_repo] = lambda: _FakeStats()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://smoke") as client:
        ok = 0
        # search + Arabic normalization + GeoJSON map + facets + detail
        r = await client.get("/api/v1/properties", params=[("q", "شقة ١٠ مليون")])
        assert r.status_code == 200 and r.json()["pagination"]["total"] == 1
        ok += 1
        r = await client.get("/api/v1/properties/map")
        assert r.json()["type"] == "FeatureCollection"
        ok += 1
        r = await client.get("/api/v1/properties/facets")
        assert r.json()["total"] == 1
        ok += 1
        r = await client.get("/api/v1/properties/1")
        assert r.json()["id"] == 1
        ok += 1
        # validation envelope + auth
        r = await client.get("/api/v1/properties", params=[("property_type", "x")])
        assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"
        ok += 1
        r = await client.get("/internal/health")
        assert r.status_code == 403
        ok += 1
        r = await client.get("/internal/health",
                             headers={"Authorization": "Bearer smoke-secret"})
        assert r.status_code == 200 and r.json()["status"] == "ok"
        ok += 1
        # OpenAPI lists every public route
        spec = (await client.get("/openapi.json")).json()
        assert len(spec["paths"]) >= 14, f"expected >= 14 paths, got {len(spec['paths'])}"
        ok += 1
    print(f"api OK: {ok} offline checks (search, map, facets, detail, "
          f"validation, auth, openapi) against fake repositories")


async def chat_smoke() -> None:
    """The agent chat surface, offline: sessions, SSE turns, quotas.

    Same technique as tests/unit/api/test_chat_api.py — the chat
    dependency bundle replaced by an in-memory fake (no database, no
    LLM), which proves the wiring: quota counters, SSE framing, the
    survey state machine and the download gate all answer without
    infrastructure.
    """
    import uuid as _uuid
    from datetime import datetime as _dt, timezone as _tz
    from typing import Any as _Any

    from src.api.deps import ChatDeps, get_chat_deps
    from src.core.exceptions import NotFoundError as _NotFoundError
    from src.core.rate_limit import ChatRateLimiter as _Limiter
    from src.core.security import ChatIdentity as _Identity
    from src.main import create_app as _create_app

    class _Repo:
        def __init__(self) -> None:
            self.sessions: dict[str, dict[_Any, _Any]] = {}
            self.messages: list[dict[_Any, _Any]] = []
            self.reports: dict[int, dict[_Any, _Any]] = {}
            self.mid = 1
            self.rid = 1

        async def create_session(self, *, user_key, state=None):
            sid = str(_uuid.uuid4())
            now = _dt.now(_tz.utc)
            self.sessions[sid] = {
                "id": sid, "created_at": now, "last_active_at": now,
                "user_key": user_key, "state": state,
            }
            return dict(self.sessions[sid])

        async def get_session(self, session_id, *, user_key):
            row = self.sessions.get(str(session_id))
            if row is None or row["user_key"] not in ("", user_key):
                raise _NotFoundError("Chat session not found.")
            return dict(row)

        async def list_sessions(self, *, user_key, limit=20):
            return [
                dict(s) for s in self.sessions.values()
                if s["user_key"] == user_key
            ][:limit]

        async def add_message(self, session_id, *, role, content,
                              blocks=None, attached_files=None):
            mid = self.mid
            self.mid += 1
            self.messages.append({
                "id": mid, "session_id": str(session_id), "role": role,
                "content": content, "blocks": blocks,
                "attached_files": attached_files,
                "created_at": _dt.now(_tz.utc),
            })
            return mid

        async def list_messages(self, session_id, *, limit=50,
                                before_id=None):
            return [
                m for m in self.messages
                if m["session_id"] == str(session_id)
            ][:limit]

        async def save_state_snapshot(self, session_id, snapshot):
            row = self.sessions.get(str(session_id))
            if row is not None:
                row["state"] = snapshot

        async def touch_session(self, session_id):
            row = self.sessions.get(str(session_id))
            if row is not None:
                row["last_active_at"] = "now"

        async def count_session_attachments(self, session_id):
            return sum(
                len(m.get("attached_files") or [])
                for m in self.messages
                if m["session_id"] == str(session_id)
            )

        async def create_report(self, *, session_id, user_key, title,
                                markdown, context=None):
            rid = self.rid
            self.rid += 1
            self.reports[rid] = {
                "id": rid, "session_id": str(session_id),
                "user_key": user_key, "title": title, "content": markdown,
                "context": context, "created_at": _dt.now(_tz.utc),
            }
            return rid

        async def get_report(self, report_id, *, user_key):
            row = self.reports.get(report_id)
            if row is None or row["user_key"] != user_key:
                raise _NotFoundError("Report not found.")
            return dict(row)

    class _Factory:
        def __init__(self, repo):
            self.repo = repo

        def __call__(self):
            return self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

    repo = _Repo()
    settings = Settings(_env_file=None, environment="test")
    from fakeredis import FakeAsyncRedis as _FakeRedis
    from src.services.redis_client import make_redis_client as _make_redis

    redis = _make_redis(settings, client=_FakeRedis(decode_responses=True))

    def _deps() -> ChatDeps:
        return ChatDeps(
            settings=settings,
            identity=_Identity("smoke-user", None, None),
            limiter=_Limiter(settings, redis=redis),
            session_factory=_Factory(repo),  # type: ignore[arg-type]
            pool=None,
            query_embedder=None,
            redis=redis,
            storage=None,
        )

    app = _create_app(settings)
    app.dependency_overrides[get_chat_deps] = _deps
    import src.api.chat as _chat_module
    import src.agent.tools.db_search as _db_search_module

    class _FakeSearchRepo:
        def __init__(self, *args, **kwargs):
            pass

        async def search(self, filters):
            return (
                [{
                    "id": 1, "property_type": "apartment",
                    "title": "smoke unit", "size_m2": "100",
                    "bedrooms": 2, "bathrooms": 1,
                    "price_egp": "1000000", "price_per_m2": "10000",
                    "image_urls": [], "amenities": [], "listing_count": 1,
                    "location": {"id": 1, "governorate": "Cairo",
                                 "city": "New Cairo", "compound": None,
                                 "name_normalized": "new_cairo"},
                }],
                7,
            )

    _chat_module.ChatRepository = lambda session: repo  # type: ignore[assignment]
    _db_search_module.PropertiesRepository = _FakeSearchRepo  # type: ignore[assignment]

    from httpx2 import ASGITransport as _ASGI, AsyncClient as _AClient

    transport = _ASGI(app=app)
    async with _AClient(transport=transport, base_url="http://smoke") as client:
        ok = 0
        API = "/api/v1/chat"
        # empty session, then one with a first message (chitchat turn)
        r = await client.post(f"{API}/sessions", json={})
        assert r.status_code == 200
        sid = r.json()["session"]["id"]
        ok += 1
        r = await client.post(
            f"{API}/sessions", json={"message": "hello", "stream": False}
        )
        assert r.json()["envelope"]["blocks"]
        ok += 1
        # a criteria-less search produces a survey; the state machine
        r = await client.post(
            f"{API}/sessions",
            json={"message": "عايز وحدة", "stream": False},
        )
        sid2 = r.json()["session"]["id"]
        info = (await client.get(f"{API}/sessions/{sid2}")).json()
        assert info["has_pending_survey"] is True
        ok += 1
        r = await client.post(
            f"{API}/sessions/{sid2}/survey",
            json={"survey_id": "sq_1", "answers": {"budget_max_egp": 5_000_000}},
        )
        assert r.status_code == 200
        ok += 1
        # SSE: a streamed turn answers the full event sequence
        r = await client.post(
            f"{API}/sessions/{sid}/messages",
            json={"message": "شقق في القاهرة الجديدة", "stream": True},
        )
        assert r.status_code == 200
        names = [
            line[7:]
            for line in r.text.splitlines()
            if line.startswith("event: ")
        ]
        assert names[0] == "message_start" and names[-1] == "done"
        ok += 1
        # (framing content is asserted by name sequence here; the full
        # event-payload contract lives in tests/unit/api/test_chat_api.py)
        # quota visibility (a read)
        r = await client.get(f"{API}/quota")
        assert set(r.json()["remaining"]) >= {"messages", "sessions"}
        ok += 1
        # rate limit: hour cap trips and answers 429 + Retry-After
        limited = Settings(
            _env_file=None, environment="test",
            rate_limit_messages_per_hour=1, rate_limit_messages_per_day=5,
        )
        strict_limiter = _Limiter(limited)

        def _strict_deps() -> ChatDeps:
            return ChatDeps(
                settings=limited,
                identity=_Identity("smoke-strict", None, None),
                limiter=strict_limiter,
                session_factory=_Factory(repo),  # type: ignore[arg-type]
                pool=None,
                query_embedder=None,
                redis=None,
                storage=None,
            )

        app.dependency_overrides[get_chat_deps] = _strict_deps
        r = await client.post(f"{API}/sessions", json={})
        sid3 = r.json()["session"]["id"]
        r = await client.post(
            f"{API}/sessions/{sid3}/messages",
            json={"message": "first", "stream": False},
        )
        assert r.status_code == 200
        r = await client.post(
            f"{API}/sessions/{sid3}/messages",
            json={"message": "second", "stream": False},
        )
        assert (
            r.status_code == 429
            and "Retry-After" in r.headers
            and r.json()["error"]["code"] == "rate_limited"
        )
        ok += 1
        # report download gate: foreign owner is a 404
        rid = await repo.create_report(
            session_id=sid3, user_key="someone-else", title="t", markdown="m"
        )
        r = await client.get(f"{API}/reports/{rid}/download")
        assert r.status_code == 404
        ok += 1
    print(
        f"chat OK: {ok} offline checks (sessions, first-turn, survey "
        f"state machine, SSE framing, quota read, 429+Retry-After, "
        f"report ownership) against the fake chat bundle"
    )


if __name__ == "__main__":
    main()
