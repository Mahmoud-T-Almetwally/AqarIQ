"""Tests for src/db/session.py — engine kwargs + session semantics.

Engine building (pooler detection, pool sizing, timeout wiring) is tested
purely; commit/rollback semantics run the real code path against an
in-memory SQLite engine (aiosqlite) — no Postgres needed.
"""

from __future__ import annotations

import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url

from src.core.exceptions import ConfigurationError
from src.db.session import (
    create_db_engine,
    create_session_factory,
    dispose_engine,
    engine_kwargs,
    ping_database,
    session_scope,
)

POOLER_URL = (
    "postgresql+asyncpg://u:p@ep-demo-pooler."
    "eu-central-1.aws.neon.tech/neondb"
)
DIRECT_URL = "postgresql+asyncpg://u:p@ep-demo.eu-central-1.aws.neon.tech/neondb"


@pytest.fixture
def settings(make_settings):
    return make_settings(
        db_pool_size=7,
        db_max_overflow=3,
        db_pool_timeout_seconds=11,
        db_statement_timeout_ms=2500,
    )


class TestEngineKwargs:
    def test_pooler_url_disables_statement_cache(self, settings):
        kwargs = engine_kwargs(make_url(POOLER_URL), settings)
        assert kwargs["connect_args"] == {"ssl": "require", "statement_cache_size": 0}

    def test_direct_url_keeps_statement_cache(self, settings):
        kwargs = engine_kwargs(make_url(DIRECT_URL), settings)
        assert "statement_cache_size" not in kwargs["connect_args"]

    def test_pool_sizes_from_settings(self, settings):
        kwargs = engine_kwargs(make_url(DIRECT_URL), settings)
        assert kwargs["pool_size"] == 7
        assert kwargs["max_overflow"] == 3
        assert kwargs["pool_timeout"] == 11
        assert kwargs["pool_pre_ping"] is True  # Neon autosuspend guard

    def test_sqlite_test_path_has_no_pool_args(self, settings):
        kwargs = engine_kwargs(make_url("sqlite+aiosqlite://"), settings)
        assert "pool_size" not in kwargs
        assert "connect_args" not in kwargs

    def test_legacy_postgres_scheme_gets_pool_and_ssl(self, settings):
        """``postgres://`` URLs (Neon's copy button) must not silently
        skip the pool/pre-ping/ssl kwargs — their backend name is
        ``postgres``, not ``postgresql``."""
        kwargs = engine_kwargs(
            make_url("postgres://u:p@ep-x.neon.tech/db"), settings
        )
        assert kwargs["pool_pre_ping"] is True
        assert kwargs["connect_args"]["ssl"] == "require"

    def test_sslmode_query_translated_to_asyncpg_ssl(self, settings):
        """asyncpg has no ``sslmode`` connect kwarg — the URL parameter
        is mirrored into ``ssl`` (and stripped from the URL, below)."""
        kwargs = engine_kwargs(
            make_url("postgresql://u:p@h/db?sslmode=require"), settings
        )
        assert kwargs["connect_args"]["ssl"] == "require"
        kwargs = engine_kwargs(
            make_url("postgresql://u:p@h/db?sslmode=disable"), settings
        )
        assert kwargs["connect_args"]["ssl"] == "disable"

    def test_sslmode_prefer_maps_to_unencrypted(self, settings):
        kwargs = engine_kwargs(
            make_url("postgresql://u:p@h/db?sslmode=prefer"), settings
        )
        assert kwargs["connect_args"]["ssl"] is None

    def test_loopback_url_without_sslmode_disables_ssl(self, settings):
        """The live-verify CI failure: a plain-TCP Postgres on localhost
        (GitHub service container) answers ``N`` to the SSLRequest, and
        forced ``ssl='require'`` turns that into ``ConnectionError: ...
        rejected SSL upgrade``. Loopback URLs must default to no SSL."""
        for host in ("localhost", "127.0.0.1", "[::1]"):
            kwargs = engine_kwargs(
                make_url(f"postgresql+asyncpg://u:p@{host}:5432/db"), settings
            )
            assert kwargs["connect_args"]["ssl"] == "disable", host

    def test_explicit_sslmode_wins_over_loopback_default(self, settings):
        """An explicit ``sslmode`` beats the loopback heuristic — e.g. a
        TLS-terminating proxy in front of a localhost port."""
        kwargs = engine_kwargs(
            make_url("postgresql://u:p@localhost:5432/db?sslmode=require"),
            settings,
        )
        assert kwargs["connect_args"]["ssl"] == "require"

    def test_remote_host_without_sslmode_still_requires_tls(self, settings):
        # The Neon default is untouched: no sslmode + non-loopback host.
        kwargs = engine_kwargs(
            make_url("postgresql://u:p@ep-x.neon.tech/db"), settings
        )
        assert kwargs["connect_args"]["ssl"] == "require"

    def test_create_db_engine_honors_explicit_sslmode(
        self, settings, monkeypatch
    ):
        """Ordering regression: ``create_db_engine`` used to strip the
        URL's ``sslmode`` (via ``_translate_sslmode``) *before*
        ``engine_kwargs`` read it, so every explicit mode — even
        ``sslmode=disable`` — fell into the ``require`` default and the
        parameter could never change anything. Capture what the builder
        actually passes to ``create_async_engine``."""
        captured = {}

        def fake_engine(url, **kwargs):
            captured["url"] = url
            captured["kwargs"] = kwargs
            return type(
                "FakeEngine", (), {"sync_engine": property(lambda self: None)}
            )()

        monkeypatch.setattr(
            "src.db.session.create_async_engine", fake_engine
        )
        monkeypatch.setattr(
            "src.db.session.event.listens_for",
            lambda target, identifier: (lambda fn: fn),
        )
        create_db_engine(
            settings, url="postgresql+asyncpg://u:p@h/db?sslmode=disable"
        )
        # kwargs computed from the *unstripped* URL → ssl honored ...
        assert captured["kwargs"]["connect_args"]["ssl"] == "disable"
        # ... and the URL handed to create_async_engine is stripped, so
        # sslmode never reaches asyncpg.connect() as a keyword.
        assert "sslmode" not in captured["url"].query

    def test_translate_sslmode_strips_query_parameter(self):
        """SQLAlchemy forwards every URL query param to connect();
        sslmode must be removed so asyncpg never sees the keyword."""
        from src.db.session import _translate_sslmode

        url = make_url("postgres://u:p@h/db?sslmode=require&application_name=x")
        translated = _translate_sslmode(url)
        assert "sslmode" not in translated.query
        assert translated.query["application_name"] == "x"

    def test_translate_sslmode_noop_without_parameter(self):
        from src.db.session import _translate_sslmode

        url = make_url("postgres://u:p@h/db")
        assert _translate_sslmode(url) is url


class TestCreateDbEngine:
    def test_missing_url_raises_configuration_error(self, make_settings):
        with pytest.raises(ConfigurationError, match="DATABASE_URL"):
            create_db_engine(make_settings())

    def test_garbage_url_raises_configuration_error(self, settings):
        with pytest.raises(ConfigurationError, match="valid connection"):
            create_db_engine(settings, url="not a url at all")

    def test_statement_timeout_registered_for_postgres(
        self, settings, monkeypatch
    ):
        registered = {}
        monkeypatch.setattr(
            "src.db.session.event.listens_for",
            lambda target, identifier: (lambda fn: registered.update(
                target=target, identifier=identifier, fn=fn
            ) or fn),
        )
        create_db_engine(settings, url=DIRECT_URL)
        assert registered["identifier"] == "begin"
        # The hook emits the configured timeout as SET LOCAL.
        executed = {}
        registered["fn"](type("Conn", (), {
            "exec_driver_sql": staticmethod(
                lambda sql: executed.update(sql=sql)
            ),
        })())
        assert executed["sql"] == "SET LOCAL statement_timeout = 2500"

    def test_sqlite_engine_gets_no_timeout_hook(self, settings, monkeypatch):
        registered = {}
        monkeypatch.setattr(
            "src.db.session.event.listens_for",
            lambda target, identifier: (lambda fn: registered.update(
                identifier=identifier, fn=fn
            ) or fn),
        )
        engine = create_db_engine(settings, url="sqlite+aiosqlite://")
        assert engine.dialect.name == "sqlite"
        # The postgres-only "begin" listener must not be registered.
        assert registered == {}


class TestSessionSemantics:
    @pytest.fixture
    async def engine(self, settings):
        engine = create_db_engine(settings, url="sqlite+aiosqlite://")
        async with engine.begin() as connection:
            await connection.execute(text(
                "CREATE TABLE widget (id INTEGER PRIMARY KEY, name TEXT)"
            ))
        yield engine
        await dispose_engine(engine)

    @pytest.fixture
    def factory(self, engine):
        return create_session_factory(engine)

    async def test_session_scope_commits(self, factory):
        async with session_scope(factory) as session:
            await session.execute(
                text("INSERT INTO widget (name) VALUES ('merge')")
            )
        async with session_scope(factory) as session:
            rows = (await session.execute(text("SELECT name FROM widget"))).all()
        assert rows == [("merge",)]

    async def test_session_scope_rolls_back_on_exception(self, factory):
        with pytest.raises(RuntimeError, match="stage failed"):
            async with session_scope(factory) as session:
                await session.execute(
                    text("INSERT INTO widget (name) VALUES ('doomed')")
                )
                raise RuntimeError("stage failed")
        async with session_scope(factory) as session:
            count = (await session.execute(
                text("SELECT count(*) FROM widget")
            )).scalar_one()
        assert count == 0

    async def test_rollback_on_commit_failure_is_atomic(self, factory):
        # A failing INSERT (constraint) rolls back the WHOLE unit of work;
        # no partial state survives.
        async with session_scope(factory) as session:
            await session.execute(
                text("CREATE UNIQUE INDEX uq_widget_name ON widget (name)")
            )
        with pytest.raises(Exception):
            async with session_scope(factory) as session:
                await session.execute(
                    text("INSERT INTO widget (name) VALUES ('x')")
                )
                await session.execute(  # duplicate name → IntegrityError
                    text("INSERT INTO widget (id, name) VALUES (99, 'x')")
                )
        async with session_scope(factory) as session:
            count = (await session.execute(
                text("SELECT count(*) FROM widget")
            )).scalar_one()
        assert count == 0

    def test_expire_on_commit_disabled(self, factory):
        # ORM objects must stay usable after the scope commits (API reads);
        # async_sessionmaker exposes its kwargs directly.
        assert factory.kw["expire_on_commit"] is False
        assert factory.kw["autoflush"] is False

    async def test_ping_database_true_when_alive(self, engine):
        assert await ping_database(engine) is True

    async def test_ping_database_false_when_unreachable(self, settings):
        # A path that cannot exist: sqlite refuses to open it.
        engine = create_db_engine(
            settings, url="sqlite+aiosqlite:////nonexistent-dir/widget.db"
        )
        assert await ping_database(engine) is False
        await dispose_engine(engine)
