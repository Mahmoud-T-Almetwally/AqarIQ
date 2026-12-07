"""Regression tests for the attached_files JSONB null bug (2026-12-06).

Production failure being guarded against:

    CheckViolationError: new row for relation "chat_messages" violates
    check constraint "ck_chat_messages_attached_files_limit"

Root cause: the ``chat_messages`` JSONB columns were declared without
``none_as_null=True``, so SQLAlchemy's asyncpg dialect serialized Python
``None`` to the JSON literal 'null' — a *scalar*, not SQL NULL — and the
check constraint (``attached_files IS NULL OR jsonb_typeof(...) =
'array'``) rejected every no-attachment message. The HTTP-level tests
run over a fake repository and could never see it; these tests exercise
the real ORM bind path.

Two layers:

1. **Dialect-level** — the bind processors of the actual mapped columns
   are checked against the asyncpg dialect: ``None`` must bind SQL NULL
   (not the JSON string 'null'), real values must serialize normally.
   This is exactly the code path production takes (asyncpg driver, no
   local JSON serializer), so it fails even without a Postgres server.
2. **Engine-level** — the ORM insert/select round-trip runs against
   sqlite (the repo's unit-test stand-in) *plus a re-created check
   constraint* enforcing the same predicate sqlite can express, proving
   ``None`` round-trips as a true NULL and the per-message cap bound
   still rejects > MAX_CHAT_ATTACHMENTS entries.
"""

from __future__ import annotations

import uuid

import pytest
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from src.core.config import MAX_CHAT_ATTACHMENTS
from src.db.models import ChatMessage, ChatSession
from src.db.repositories.chat import ChatRepository


class TestJsonbNullBindsAsSqlNull:
    """The asyncpg bind path: Python None must mean SQL NULL."""

    def test_attached_files_none_binds_sql_null(self):
        from sqlalchemy.dialects.postgresql import asyncpg

        dialect = asyncpg.dialect()
        column = ChatMessage.__table__.c.attached_files
        processor = column.type.bind_processor(dialect)
        assert processor is not None, "asyncpg always installs a JSON binder"
        # The bug: this returned the JSON string 'null' (a jsonb scalar).
        assert processor(None) is None

    def test_blocks_none_binds_sql_null(self):
        from sqlalchemy.dialects.postgresql import asyncpg

        dialect = asyncpg.dialect()
        column = ChatMessage.__table__.c.blocks
        processor = column.type.bind_processor(dialect)
        assert processor is not None
        assert processor(None) is None

    def test_state_none_binds_sql_null(self):
        from sqlalchemy.dialects.postgresql import asyncpg

        dialect = asyncpg.dialect()
        column = ChatSession.__table__.c.state
        processor = column.type.bind_processor(dialect)
        assert processor is not None
        assert processor(None) is None

    def test_real_values_still_serialize(self):
        """none_as_null must not change the non-None path."""
        from sqlalchemy.dialects.postgresql import asyncpg

        dialect = asyncpg.dialect()
        column = ChatMessage.__table__.c.attached_files
        processor = column.type.bind_processor(dialect)
        payload = [{"key": "chat/u1/abc.png.gz", "ext": ".png"}]
        assert processor(payload) is not None
        assert "abc.png.gz" in processor(payload)

    def test_constraint_text_matches_policy(self):
        """The DB constraint is the MAX_CHAT_ATTACHMENTS constant — the
        one-source-of-truth rule (config owns the cap; models embed it)."""
        from sqlalchemy.schema import CreateTable
        from sqlalchemy.dialects.postgresql import asyncpg

        dialect = asyncpg.dialect()
        compiled = str(CreateTable(ChatMessage.__table__).compile(dialect=dialect))
        assert str(MAX_CHAT_ATTACHMENTS) in compiled


@pytest.fixture
async def chat_db():
    """sqlite engine + the chat tables + the cap constraint.

    ``jsonb_typeof``/``jsonb_array_length`` are Postgres-only, so the
    model's CheckConstraint (which sqlite cannot render) is replaced at
    DDL time by the same predicate in sqlite's ``json_*`` terms: NULL
    passes, arrays of ≤ cap pass, JSON 'null' scalars and long arrays
    are rejected.
    """
    engine = create_async_engine("sqlite+aiosqlite://")

    @event.listens_for(engine.sync_engine, "connect")
    def _register_jsonb_functions(dbapi_connection, _record):
        """sqlite shims for the Postgres jsonb_* functions the
        repository's count query uses (the AsBinary pattern from
        test_repositories.py — query semantics are dialect-independent,
        the functions are not)."""
        import json as _json

        def _jsonb_array_length(value):
            if value is None:
                return None
            parsed = _json.loads(value)
            if isinstance(parsed, list):
                return len(parsed)
            raise ValueError("cannot extract elements from a scalar")

        def _jsonb_typeof(value):
            if value is None:
                return None
            parsed = _json.loads(value)
            if isinstance(parsed, dict):
                return "object"
            if isinstance(parsed, list):
                return "array"
            if isinstance(parsed, bool):
                return "boolean"
            if isinstance(parsed, str):
                return "string"
            if isinstance(parsed, (int, float)):
                return "number"
            return "null"

        dbapi_connection.create_function("jsonb_array_length", 1, _jsonb_array_length)
        dbapi_connection.create_function("jsonb_typeof", 1, _jsonb_typeof)

    def _create_tables(sync_conn) -> None:
        # A clean sqlite-renderable rendering of the chat tables: the
        # model's own CheckConstraint uses jsonb_typeof (Postgres-only),
        # so the shadow trigger below re-asserts the same predicate in
        # sqlite terms instead.
        from sqlalchemy import (
            Column,
            ForeignKey,
            Integer,
            MetaData,
            String,
            Table as SATable,
            Text,
        )
        from sqlalchemy.types import DateTime

        clean_metadata = MetaData()
        sessions_table = SATable(
            "chat_sessions",
            clean_metadata,
            Column("id", ChatSession.__table__.c.id.type, primary_key=True),
            Column(
                "created_at",
                DateTime(timezone=True),
                server_default=text("CURRENT_TIMESTAMP"),
                nullable=False,
            ),
            Column(
                "last_active_at",
                DateTime(timezone=True),
                server_default=text("CURRENT_TIMESTAMP"),
                nullable=False,
            ),
            Column("user_key", String(64), server_default=text("''"), nullable=False),
            Column("state", ChatSession.__table__.c.state.type),
        )
        messages_table = SATable(
            "chat_messages",
            clean_metadata,
            Column("id", Integer, primary_key=True),
            Column(
                "session_id",
                ChatSession.__table__.c.id.type,
                ForeignKey("chat_sessions.id"),
                nullable=False,
            ),
            Column("role", String(16)),
            Column("content", Text),
            Column("attached_files", ChatMessage.__table__.c.attached_files.type),
            Column("blocks", ChatMessage.__table__.c.blocks.type),
            Column(
                "created_at",
                DateTime(timezone=True),
                server_default=text("CURRENT_TIMESTAMP"),
                nullable=False,
            ),
        )
        sessions_table.create(sync_conn)
        messages_table.create(sync_conn)

    async with engine.begin() as connection:
        await connection.execute(text("PRAGMA foreign_keys = ON"))
        await connection.run_sync(_create_tables)
        # sqlite rendering of ck_chat_messages_attached_files_limit:
        # NULL passes; a JSON 'null' scalar fails json_type = 'array'
        # exactly the way jsonb_typeof != 'array' fails on Postgres.
        await connection.execute(
            text(
                "CREATE TRIGGER chat_messages_attached_files_limit\n"
                "BEFORE INSERT ON chat_messages\n"
                "FOR EACH ROW BEGIN\n"
                "  SELECT RAISE(ABORT, 'ck_chat_messages_attached_files_limit')\n"
                "  WHERE NEW.attached_files IS NOT NULL AND (\n"
                "    json_type(NEW.attached_files) IS NOT 'array'\n"
                f"    OR json_array_length(NEW.attached_files) > {MAX_CHAT_ATTACHMENTS}\n"
                "  );\n"
                "END"
            )
        )
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield factory
    await engine.dispose()


class TestOrmRoundTrip:
    """The repository path over a real engine + the cap constraint."""

    async def test_no_attachment_message_persists_with_sql_null(
        self, chat_db
    ):
        """The exact production scenario: a plain chat message with no
        attachments must insert cleanly and read back as SQL NULL."""
        async with chat_db() as session:
            repo = ChatRepository(session)
            await repo.create_session(user_key="u1")
            row = (
                await session.execute(
                    text("SELECT id FROM chat_sessions LIMIT 1")
                )
            ).first()
            real_session_id = uuid.UUID(str(row[0]))

        async with chat_db() as session:
            repo = ChatRepository(session)
            message_id = await repo.add_message(
                session_id=real_session_id,
                role="user",
                content="hello",
                blocks=None,
                attached_files=None,
            )
            assert message_id > 0
            # The stored value is a true SQL NULL, not the JSON 'null'
            # scalar (which would come back as the Python None from a
            # *different* storage class and break the count query below).
            raw = (
                await session.execute(
                    text(
                        "SELECT attached_files, blocks FROM chat_messages"
                        " WHERE id = :id"
                    ),
                    {"id": message_id},
                )
            ).first()
            assert raw is not None
            assert raw[0] is None, (
                "attached_files stored as SQL NULL; JSON 'null' scalar "
                "reproduces the check-constraint violation"
            )
            assert raw[1] is None

    async def test_attachment_descriptor_persists_and_counts(
        self, chat_db
    ):
        """A resolved attachment descriptor round-trips and the per-chat
        cap counts it."""
        async with chat_db() as session:
            repo = ChatRepository(session)
            await repo.create_session(user_key="u1")
            row = (
                await session.execute(text("SELECT id FROM chat_sessions LIMIT 1"))
            ).first()
            session_id = uuid.UUID(str(row[0]))
            await repo.add_message(
                session_id=session_id,
                role="user",
                content="what do you think of this layout?",
                attached_files=[
                    {
                        "key": "chat/u1/abc123.png.gz",
                        "ext": ".png",
                        "size_bytes": None,
                        "compressed": True,
                    }
                ],
            )
            count = await repo.count_session_attachments(session_id)
            assert count == 1
            # Mixed turns: a no-attachment assistant turn must not
            # disturb the count (the JSON 'null' row used to make
            # jsonb_array_length raise on Postgres).
            await repo.add_message(
                session_id=session_id,
                role="assistant",
                content="Here's what I found.",
                blocks=[{"type": "text", "md": "Here's what I found."}],
                attached_files=None,
            )
            assert await repo.count_session_attachments(session_id) == 1

    async def test_message_cap_enforced_by_constraint(self, chat_db):
        """MAX_CHAT_ATTACHMENTS + 1 descriptors must be rejected by the
        constraint itself (the DB is the last line of defense)."""
        from src.core.exceptions import DatabaseError

        async with chat_db() as session:
            repo = ChatRepository(session)
            await repo.create_session(user_key="u1")
            row = (
                await session.execute(text("SELECT id FROM chat_sessions LIMIT 1"))
            ).first()
            session_id = uuid.UUID(str(row[0]))

            # The repository maps the constraint violation to its own
            # DatabaseError (same as the production log showed).
            with pytest.raises(DatabaseError):
                await repo.add_message(
                    session_id=session_id,
                    role="user",
                    content="too many",
                    attached_files=[
                        {"key": f"chat/u1/f{i}.png.gz", "ext": ".png"}
                        for i in range(MAX_CHAT_ATTACHMENTS + 1)
                    ],
                )

    async def test_json_null_scalar_rejected_by_constraint(self, chat_db):
        """The literal production failure mode: a JSON 'null' *scalar*
        (what none_as_null=False used to bind) violates the constraint —
        proving the guard is the bind fix, not a loosened constraint."""
        from sqlalchemy.exc import IntegrityError

        async with chat_db() as session:
            # A session row for the INSERT…SELECT to reference.
            repo = ChatRepository(session)
            await repo.create_session(user_key="u1")
            with pytest.raises(IntegrityError):
                await session.execute(
                    text(
                        "INSERT INTO chat_messages"
                        " (session_id, role, content, attached_files)"
                        " SELECT id, 'user', 'scalar', json('null')"
                        " FROM chat_sessions LIMIT 1"
                    )
                )
            await session.rollback()
            # The fixed bind (SQL NULL) is accepted.
            await session.execute(
                text(
                    "INSERT INTO chat_messages"
                    " (session_id, role, content, attached_files)"
                    " SELECT id, 'user', 'sql null', NULL"
                    " FROM chat_sessions LIMIT 1"
                )
            )
            await session.commit()


__all__ = [
    "TestJsonbNullBindsAsSqlNull",
    "TestOrmRoundTrip",
]
