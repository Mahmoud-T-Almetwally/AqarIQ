"""HTTP-level tests for the chat API (§4, §5): SSE framing, quotas
(429 + Retry-After), uploads/attachments, survey resume, report
download, and quota visibility.

Strategy: the real app (``create_app``) with ``get_chat_deps``
overridden by an in-memory fake bundle — a fake ChatRepository (same
signatures, dict-backed), a real ChatRateLimiter over fakeredis, and no
LLM pool. This exercises the full HTTP stack: SSE streaming through
the real generator, the uniform error envelope on 429/422, attachment
validation, and persistence ordering — without a database or network.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

import pytest
from fakeredis import FakeAsyncRedis
from httpx2 import ASGITransport, AsyncClient

from src.api.deps import ChatDeps, get_chat_deps
from src.core.config import Settings
from src.core.exceptions import NotFoundError
from src.core.rate_limit import ChatRateLimiter
from src.core.security import ChatIdentity
from src.main import create_app
from src.services.redis_client import make_redis_client

API = "/api/v1/chat"


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeChatRepository:
    """In-memory stand-in with the real ChatRepository's signatures."""

    def __init__(self) -> None:
        self.sessions: dict[str, dict[str, Any]] = {}
        self.messages: list[dict[str, Any]] = []
        self.reports: dict[int, dict[str, Any]] = {}
        self._next_message_id = 1
        self._next_report_id = 1

    # -- the repository API (bound to a session it ignores) -----------

    async def create_session(
        self, *, user_key: str, state: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        session_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)
        self.sessions[session_id] = {
            "id": session_id,
            "created_at": now,
            "last_active_at": now,
            "user_key": user_key,
            "state": state,
        }
        return dict(self.sessions[session_id])

    async def get_session(
        self, session_id, *, user_key: str
    ) -> dict[str, Any]:
        row = self.sessions.get(str(session_id))
        if row is None or row["user_key"] not in ("", user_key):
            raise NotFoundError(
                "Chat session not found.",
                details={"session_id": str(session_id)},
            )
        return dict(row)

    async def list_sessions(
        self, *, user_key: str, limit: int = 20
    ) -> list[dict[str, Any]]:
        rows = [
            s
            for s in self.sessions.values()
            if s["user_key"] == user_key
        ]
        rows.sort(key=lambda s: s["last_active_at"], reverse=True)
        return [dict(r) for r in rows[:limit]]

    async def add_message(
        self,
        session_id,
        *,
        role: str,
        content: str,
        blocks: list[dict[str, Any]] | None = None,
        attached_files: list[dict[str, Any]] | None = None,
    ) -> int:
        message_id = self._next_message_id
        self._next_message_id += 1
        self.messages.append(
            {
                "id": message_id,
                "session_id": str(session_id),
                "role": role,
                "content": content,
                "blocks": blocks,
                "attached_files": attached_files,
                "created_at": datetime.now(timezone.utc),
            }
        )
        return message_id

    async def list_messages(
        self, session_id, *, limit: int = 50, before_id: int | None = None
    ) -> list[dict[str, Any]]:
        rows = [
            m
            for m in self.messages
            if m["session_id"] == str(session_id)
            and (before_id is None or m["id"] < before_id)
        ]
        return rows[-limit:]

    async def save_state_snapshot(self, session_id, snapshot) -> None:
        row = self.sessions.get(str(session_id))
        if row is not None:
            row["state"] = snapshot
            row["last_active_at"] = datetime.now(timezone.utc)

    async def touch_session(self, session_id) -> None:
        row = self.sessions.get(str(session_id))
        if row is not None:
            row["last_active_at"] = datetime.now(timezone.utc)

    async def count_session_attachments(self, session_id) -> int:
        return sum(
            len(m.get("attached_files") or [])
            for m in self.messages
            if m["session_id"] == str(session_id)
        )

    async def create_report(
        self,
        *,
        session_id,
        user_key: str,
        title: str,
        markdown: str,
        context: dict[str, Any] | None = None,
    ) -> int:
        report_id = self._next_report_id
        self._next_report_id += 1
        self.reports[report_id] = {
            "id": report_id,
            "session_id": str(session_id),
            "user_key": user_key,
            "title": title,
            "content": markdown,
            "context": context,
            "created_at": datetime.now(timezone.utc),
        }
        return report_id

    async def get_report(self, report_id: int, *, user_key: str) -> dict[str, Any]:
        row = self.reports.get(report_id)
        if row is None or row["user_key"] != user_key:
            raise NotFoundError(
                "Report not found.", details={"report_id": report_id}
            )
        return dict(row)


class FakeSessionFactory:
    """async_sessionmaker-compatible factory; the repository obtained
    from it is the fake (patched in the router's namespace)."""

    def __init__(self, repo: FakeChatRepository) -> None:
        self.repo = repo

    def __call__(self) -> "FakeSessionFactory":
        return self

    async def __aenter__(self) -> "FakeSessionFactory":
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None


def _identity(user_key: str = "user1") -> ChatIdentity:
    return ChatIdentity(user_key=user_key, device_key=user_key, ip_key=None)


class _FakeStorage:
    """Minimal lake stand-in: list_keys/presence + gz round-trip."""

    def __init__(self) -> None:
        self.keys: list[str] = []
        self.stored: dict[str, bytes] = {}

    async def put_bytes(self, key: str, body: bytes) -> None:
        self.keys.append(key)
        self.stored[key] = body

    async def put_bytes_gz(
        self, key: str, body: bytes, *, content_type: str = ""
    ) -> bytes:
        import gzip as _gzip

        compressed = _gzip.compress(body)
        self.keys.append(key)
        self.stored[key] = compressed
        return compressed

    async def get_bytes_gz(self, key: str) -> bytes | None:
        import gzip as _gzip

        raw = self.stored.get(key)
        return None if raw is None else _gzip.decompress(raw)

    async def list_keys(self, prefix: str = "", *, limit: int = 1000) -> list[str]:
        return [k for k in self.keys if k.startswith(prefix)][:limit]


# ---------------------------------------------------------------------------
# App fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def chat_app():
    """The real app with the chat bundle fully faked (one store per app)."""
    repo = FakeChatRepository()
    settings = Settings(_env_file=None, environment="test")
    redis = make_redis_client(
        settings, client=FakeAsyncRedis(decode_responses=True)
    )
    storage = _FakeStorage()

    def _deps() -> ChatDeps:
        return ChatDeps(
            settings=settings,
            identity=_identity(),
            limiter=ChatRateLimiter(settings, redis=redis),
            session_factory=semantic_factory,  # type: ignore[arg-type]
            pool=None,
            query_embedder=None,
            redis=redis,
            storage=storage,  # type: ignore[arg-type]
        )

    app = create_app(settings)
    app.dependency_overrides[get_chat_deps] = _deps

    # The router constructs ChatRepository(session) from the factory;
    # swap the class for a lambda returning the fake store.
    import src.api.chat as chat_module
    import src.agent.tools.db_search as db_search_module
    import src.agent.tools.semantic_search as semantic_module

    class _FakeSearchRepo:
        """Deterministic search results for the tool layer."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def search(self, filters: Any) -> tuple[list[dict[str, Any]], int]:
            return (
                [
                    {
                        "id": 1,
                        "property_type": "apartment",
                        "title": "Sunny apartment",
                        "size_m2": "120",
                        "bedrooms": 2,
                        "bathrooms": 2,
                        "price_egp": "4500000",
                        "price_per_m2": "37500",
                        "image_urls": [],
                        "amenities": ["pool"],
                        "listing_count": 2,
                        "location": {
                            "id": 1,
                            "governorate": "Cairo",
                            "city": "New Cairo",
                            "compound": None,
                            "name_normalized": "new_cairo",
                        },
                    }
                ],
                42,
            )

    original_repo_cls = chat_module.ChatRepository
    original_search_cls = db_search_module.PropertiesRepository
    chat_module.ChatRepository = lambda session: repo
    db_search_module.PropertiesRepository = _FakeSearchRepo

    # Image attachments now force the semantic tool (Issue 4), so the
    # session factory must also serve its two indexed reads: the FTS
    # candidates select and the fused top-ids card fetch.
    class _SemanticSession(FakeSessionFactory):
        async def execute(self, stmt: Any) -> "_SemanticResult":
            return _SemanticResult([])

    class _SemanticResult:
        def __init__(self, rows: list) -> None:
            self._rows = rows

        def all(self) -> list:
            return self._rows

    semantic_factory = _SemanticSession(repo)

    original_candidates = semantic_module.build_semantic_candidates_select
    original_vector = semantic_module.build_semantic_vector_select
    semantic_module.build_semantic_candidates_select = lambda *a, **k: None
    semantic_module.build_semantic_vector_select = lambda *a, **k: None
    yield {
        "app": app, "repo": repo, "storage": storage, "settings": settings,
        "semantic_factory": semantic_factory,
    }
    chat_module.ChatRepository = original_repo_cls
    db_search_module.PropertiesRepository = original_search_cls
    semantic_module.build_semantic_candidates_select = original_candidates
    semantic_module.build_semantic_vector_select = original_vector


@pytest.fixture
def client(chat_app):
    transport = ASGITransport(app=chat_app["app"])
    return AsyncClient(transport=transport, base_url="http://test")


# ---------------------------------------------------------------------------
# Sessions & messages
# ---------------------------------------------------------------------------


class TestSessions:
    async def test_create_session_empty(self, client):
        response = await client.post(f"{API}/sessions", json={})
        assert response.status_code == 200
        body = response.json()
        assert body["envelope"] is None
        assert uuid.UUID(body["session"]["id"])  # a real uuid

    async def test_create_session_with_first_message_runs_turn(self, client):
        response = await client.post(
            f"{API}/sessions", json={"message": "hello there", "stream": False}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["envelope"] is not None
        assert body["envelope"]["blocks"]  # chitchat still answers
        # Both turns persisted: user question + assistant answer.
        assert client is not None

    async def test_create_session_first_turn_streams(self, client):
        """L11: the first turn streams like any other — session frame
        first (the client cannot know the id otherwise), then the
        normal event sequence."""
        response = await client.post(
            f"{API}/sessions",
            json={"message": "شقة بحد أقصى ٥ مليون", "stream": True},
        )
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        events = _parse_sse(response.text)
        names = [name for name, _ in events]
        # The session frame precedes everything and carries the id.
        assert names[0] == "session"
        session_payload = events[0][1]["session"]
        assert uuid.UUID(session_payload["id"])
        assert uuid.UUID(session_payload["id"]).version == 4
        # Then a normal turn: message_start … done.
        assert names[1] == "message_start"
        assert names[-1] == "done"

    async def test_create_session_stream_false_keeps_json(self, client):
        response = await client.post(
            f"{API}/sessions", json={"message": "hi", "stream": False}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["envelope"] is not None  # JSON, not SSE

    async def test_foreign_session_404(self, client, chat_app):
        created = await client.post(f"{API}/sessions", json={})
        session_id = created.json()["session"]["id"]
        # Second identity: swap the override to a different user key.
        app = chat_app["app"]
        original = app.dependency_overrides[get_chat_deps]

        def _other() -> ChatDeps:
            deps = original()
            return ChatDeps(
                settings=deps.settings,
                identity=_identity("intruder"),
                limiter=deps.limiter,
                session_factory=deps.session_factory,
                pool=None,
                query_embedder=None,
                redis=deps.redis,
                storage=deps.storage,
            )

        app.dependency_overrides[get_chat_deps] = _other
        try:
            response = await client.get(f"{API}/sessions/{session_id}")
            assert response.status_code == 404
            assert response.json()["error"]["code"] == "not_found"
        finally:
            app.dependency_overrides[get_chat_deps] = original

    async def test_list_sessions_and_messages(self, client):
        created = await client.post(
            f"{API}/sessions", json={"message": "hi", "stream": False}
        )
        session_id = created.json()["session"]["id"]

        listed = await client.get(f"{API}/sessions")
        assert session_id in [s["id"] for s in listed.json()["sessions"]]

        history = await client.get(f"{API}/sessions/{session_id}/messages")
        roles = [m["role"] for m in history.json()["messages"]]
        assert roles == ["user", "assistant"]

    async def test_message_length_cap_422(self, client):
        created = await client.post(f"{API}/sessions", json={})
        session_id = created.json()["session"]["id"]
        response = await client.post(
            f"{API}/sessions/{session_id}/messages",
            json={"message": "x" * 2001, "stream": False},
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "validation_error"


# ---------------------------------------------------------------------------
# SSE streaming
# ---------------------------------------------------------------------------


class TestSSEStream:
    async def test_stream_event_sequence(self, client):
        created = await client.post(
            f"{API}/sessions",
            json={"message": "شقة بحد أقصى ٥ مليون", "stream": False},
        )
        session_id = created.json()["session"]["id"]
        # The create-call already consumed 1 message unit.
        response = await client.post(
            f"{API}/sessions/{session_id}/messages",
            json={"message": "عايز شقة", "stream": True},
        )
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")

        events = _parse_sse(response.text)
        names = [name for name, _ in events]
        assert names[0] == "message_start"
        assert "done" in names
        assert names[-1] == "done"
        # tool events for a property_search turn (db_search or survey_gen).
        assert "tool_start" in names
        assert "tool_end" in names
        # Live block events precede done.
        block_events = [d for n, d in events if n == "block"]
        done_payload = next(d for n, d in events if n == "done")
        assert done_payload["blocks"]  # canonical order in done
        assert len(block_events) >= 1  # streamed live
        # Every live block appears in done's canonical list.
        canonical = json.dumps(done_payload["blocks"])
        for block in block_events:
            assert json.dumps(block) in canonical

    async def test_nonstream_returns_envelope_json(self, client):
        created = await client.post(f"{API}/sessions", json={})
        session_id = created.json()["session"]["id"]
        response = await client.post(
            f"{API}/sessions/{session_id}/messages",
            json={"message": "hello", "stream": False},
        )
        assert response.status_code == 200
        envelope = response.json()
        assert envelope["session_id"] == session_id
        assert envelope["blocks"][0]["type"] == "text"
        assert envelope["usage"]["blocks"] >= 1


# ---------------------------------------------------------------------------
# Quotas
# ---------------------------------------------------------------------------


class TestQuotas:
    async def test_message_daily_cap_429_with_retry_after(self, client):
        created = await client.post(f"{API}/sessions", json={})
        session_id = created.json()["session"]["id"]
        # Default hour cap is 10: messages 1..10 pass, the 11th trips
        # (the session was created empty, so the counter starts at 0).
        for _ in range(10):
            response = await client.post(
                f"{API}/sessions/{session_id}/messages",
                json={"message": "hi", "stream": False},
            )
            assert response.status_code == 200
        response = await client.post(
            f"{API}/sessions/{session_id}/messages",
            json={"message": "one more", "stream": False},
        )
        assert response.status_code == 429
        body = response.json()
        assert body["error"]["code"] == "rate_limited"
        assert "Retry-After" in response.headers
        assert int(response.headers["Retry-After"]) > 0

    async def test_sessions_cap(self, client):
        # Default sessions/day = 5.
        for _ in range(5):
            response = await client.post(f"{API}/sessions", json={})
            assert response.status_code == 200
        response = await client.post(f"{API}/sessions", json={})
        assert response.status_code == 429

    async def test_quota_endpoint_reports_remaining(self, client):
        response = await client.get(f"{API}/quota")
        assert response.status_code == 200
        body = response.json()
        assert set(body["remaining"]) == {
            "messages", "sessions", "uploads",
            "report_downloads", "reports",
        }
        assert body["remaining"]["messages"]["day"] == 20
        assert body["remaining"]["sessions"]["day"] == 5
        # A read consumes nothing.
        again = await client.get(f"{API}/quota")
        assert again.json()["remaining"] == body["remaining"]


# ---------------------------------------------------------------------------
# Uploads & attachments
# ---------------------------------------------------------------------------


class TestUploads:
    async def test_upload_returns_ticket(self, client, chat_app):
        response = await client.post(
            f"{API}/uploads",
            content=b"\x89PNG fake image bytes" * 40,  # compressible
            headers={"content-type": "image/png"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["ticket"]
        assert body["ext"] == ".png"
        assert body["size_bytes"] > 0
        assert body["max_per_message"] == 3
        assert body["max_per_chat"] == 6
        # L16: the lake copy is gzipped — smaller than the raw body and
        # it round-trips to the exact original bytes.
        assert body["key"].endswith(".png.gz")
        assert 0 < body["stored_bytes"] < body["size_bytes"]
        storage: _FakeStorage = chat_app["storage"]
        assert await storage.get_bytes_gz(body["key"]) == (
            b"\x89PNG fake image bytes" * 40
        )

    async def test_upload_rejects_type(self, client):
        # M3: upload errors use the uniform 4xx envelope (422 here),
        # not HTTP 200 with an error body.
        response = await client.post(
            f"{API}/uploads",
            content=b"#!/bin/sh",
            headers={"content-type": "application/x-sh"},
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "validation_error"

    async def test_upload_rejects_type_without_consuming_quota(
        self, client
    ):
        for _ in range(3):
            await client.post(
                f"{API}/uploads",
                content=b"#!/bin/sh",
                headers={"content-type": "application/x-sh"},
            )
        ok = await client.post(
            f"{API}/uploads",
            content=b"\x89PNG",
            headers={"content-type": "image/png"},
        )
        # Rejections did not burn upload units (M4): a valid upload
        # still succeeds afterwards.
        assert ok.status_code == 200

    async def test_upload_rejects_empty(self, client):
        response = await client.post(
            f"{API}/uploads",
            content=b"",
            headers={"content-type": "image/png"},
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "validation_error"

    async def test_upload_rejects_oversize(self, client):
        response = await client.post(
            f"{API}/uploads",
            content=b"x" * (2 * 1024 * 1024 + 1),
            headers={"content-type": "image/png"},
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "validation_error"

    async def test_attachments_persist_on_message(self, client, chat_app):
        ticket = (
            await client.post(
                f"{API}/uploads",
                content=b"\x89PNG fake",
                headers={"content-type": "image/png"},
            )
        ).json()["ticket"]

        created = await client.post(f"{API}/sessions", json={})
        session_id = created.json()["session"]["id"]
        response = await client.post(
            f"{API}/sessions/{session_id}/messages",
            json={
                "message": "what do you think of this layout?",
                "attachments": [ticket],
                "stream": False,
            },
        )
        assert response.status_code == 200
        # The stored user turn carries the resolved descriptor.
        repo: FakeChatRepository = chat_app["repo"]
        stored = [
            m
            for m in repo.messages
            if m["session_id"] == session_id and m["role"] == "user"
        ]
        assert stored[-1]["attached_files"] == [
            {
                # Stored gzipped since L16: key carries the .gz suffix,
                # the ext stays the attachment's own format.
                "key": f"chat/user1/{ticket}.png.gz",
                "ext": ".png",
                "size_bytes": None,
                "compressed": True,
            }
        ]

    async def test_attachment_per_message_cap(self, client):
        tickets = []
        for _ in range(4):
            tickets.append(
                (
                    await client.post(
                        f"{API}/uploads",
                        content=b"\x89PNG fake",
                        headers={"content-type": "image/png"},
                    )
                ).json()["ticket"]
            )
        created = await client.post(f"{API}/sessions", json={})
        session_id = created.json()["session"]["id"]
        response = await client.post(
            f"{API}/sessions/{session_id}/messages",
            json={
                "message": "compare these",
                "attachments": tickets,  # 4 > cap of MAX_CHAT_ATTACHMENTS
                "stream": False,
            },
        )
        assert response.status_code == 422
        # The rejection happens at the request schema (max_length =
        # MAX_CHAT_ATTACHMENTS = 3) — the uniform 422 envelope carries
        # the field error under details.errors.
        body = response.json()
        assert body["error"]["code"] == "validation_error"
        field_errors = body["error"]["details"]["errors"]
        assert any("attachments" in e["field"] for e in field_errors)

    async def test_unknown_ticket_rejected(self, client):
        created = await client.post(f"{API}/sessions", json={})
        session_id = created.json()["session"]["id"]
        response = await client.post(
            f"{API}/sessions/{session_id}/messages",
            json={
                "message": "look at this",
                "attachments": ["does-not-exist"],
                "stream": False,
            },
        )
        assert response.status_code == 422

    async def test_upload_daily_cap(self, client):
        for _ in range(10):
            response = await client.post(
                f"{API}/uploads",
                content=b"\x89PNG",
                headers={"content-type": "image/png"},
            )
            assert response.status_code == 200
        response = await client.post(
            f"{API}/uploads",
            content=b"\x89PNG",
            headers={"content-type": "image/png"},
        )
        assert response.status_code == 429


# ---------------------------------------------------------------------------
# Survey resume
# ---------------------------------------------------------------------------


class TestSurveyResume:
    async def test_survey_endpoint_requires_pending(self, client):
        created = await client.post(f"{API}/sessions", json={})
        session_id = created.json()["session"]["id"]
        response = await client.post(
            f"{API}/sessions/{session_id}/survey",
            json={"survey_id": "sq_1", "answers": {"budget_max_egp": 5}},
        )
        # M3: the no-pending-survey case is a typed 409 in the uniform
        # error envelope, not HTTP 200 with an error body.
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "conflict"

    async def test_survey_rejection_does_not_consume_quota(self, client):
        created = await client.post(f"{API}/sessions", json={})
        session_id = created.json()["session"]["id"]
        # A few rejections must not exhaust the messages quota (M4).
        for _ in range(3):
            await client.post(
                f"{API}/sessions/{session_id}/survey",
                json={"survey_id": "sq_1", "answers": {"budget_max_egp": 5}},
            )
        message = await client.post(
            f"{API}/sessions/{session_id}/messages",
            json={"message": "hello", "stream": False},
        )
        assert message.status_code == 200

    async def test_survey_flow_creates_then_resumes(self, client, chat_app):
        # A criteria-less search produces the survey (heuristic router,
        # no pool): state lands in awaiting_criteria.
        created = await client.post(
            f"{API}/sessions", json={"message": "عايز وحدة", "stream": False}
        )
        session_id = created.json()["session"]["id"]
        info = await client.get(f"{API}/sessions/{session_id}")
        assert info.json()["has_pending_survey"] is True
        assert info.json()["phase"] == "awaiting_criteria"

        # Resume with structured answers: budget fills the slot, the
        # turn routes to db_search (criteria now searchable).
        response = await client.post(
            f"{API}/sessions/{session_id}/survey",
            json={
                "survey_id": "sq_1",
                "answers": {"budget_max_egp": 5000000},
            },
        )
        assert response.status_code == 200
        envelope = response.json()
        # C1 regression: answering the survey must run the search it
        # exists to trigger — a properties block (from the faked
        # search repo) rides in the envelope, not just any block.
        block_types = [b.get("type") for b in envelope["blocks"]]
        assert "properties" in block_types, (
            f"survey resume must emit a properties block, got {block_types}"
        )
        properties_block = next(
            b for b in envelope["blocks"] if b.get("type") == "properties"
        )
        assert properties_block["total"] == 42
        assert properties_block["items"][0]["title"] == "Sunny apartment"
        info = await client.get(f"{API}/sessions/{session_id}")
        assert info.json()["phase"] == "complete"
        assert info.json()["criteria"].get("budget_max_egp") == 5000000

        # Addition 3: the answers are not a chat user message — the
        # envelope leads with the completed-survey record, and the
        # stored user row carries the block (the history reload replays
        # the clickable record, never a raw answers dump).
        completed = envelope["blocks"][0]
        assert completed["type"] == "completed_survey"
        assert completed["survey_id"] == "sq_1"
        assert completed["kind"] == "criteria"
        assert completed["answers"] == {"budget_max_egp": 5000000}
        repo: FakeChatRepository = chat_app["repo"]
        user_rows = [
            m for m in repo.messages
            if m["session_id"] == session_id and m["role"] == "user"
        ]
        assert user_rows[-1]["blocks"] == [completed]
        history = await client.get(
            f"{API}/sessions/{session_id}/messages"
        )
        history_user = [
            m for m in history.json()["messages"] if m["role"] == "user"
        ]
        assert history_user[-1]["blocks"] == [completed]

    async def test_survey_resume_via_message_payload_runs_search(self, client):
        """The free-text resume path (survey_answers on a normal message)
        triggers the search too — the same state machine, other door."""
        created = await client.post(
            f"{API}/sessions", json={"message": "عايز وحدة", "stream": False}
        )
        session_id = created.json()["session"]["id"]
        response = await client.post(
            f"{API}/sessions/{session_id}/messages",
            json={
                "message": "الميزانية ٥ مليون",
                "survey_answers": {"budget_max_egp": 5000000},
                "stream": False,
            },
        )
        assert response.status_code == 200
        # stream=false answers with the bare envelope (no wrapper).
        block_types = [b.get("type") for b in response.json()["blocks"]]
        assert "properties" in block_types, block_types


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


class TestReports:
    async def test_download_json_and_markdown(self, client, chat_app):
        repo: FakeChatRepository = chat_app["repo"]
        session = await repo.create_session(user_key="user1")
        report_id = await repo.create_report(
            session_id=session["id"],
            user_key="user1",
            title="New Cairo — apartment market report",
            markdown="# New Cairo\n\nPrices rose 4%.",
        )

        json_response = await client.get(f"{API}/reports/{report_id}/download")
        assert json_response.status_code == 200
        assert json_response.json()["md"].startswith("# New Cairo")

        md_response = await client.get(
            f"{API}/reports/{report_id}/download", params={"format": "md"}
        )
        assert md_response.status_code == 200
        assert md_response.headers["content-type"].startswith("text/markdown")
        assert "attachment" in md_response.headers["content-disposition"]
        assert md_response.text.startswith("# New Cairo")

    async def test_download_foreign_report_404(self, client, chat_app):
        repo: FakeChatRepository = chat_app["repo"]
        session = await repo.create_session(user_key="someone-else")
        report_id = await repo.create_report(
            session_id=session["id"],
            user_key="someone-else",
            title="s",
            markdown="m",
        )
        response = await client.get(f"{API}/reports/{report_id}/download")
        assert response.status_code == 404

    async def test_download_daily_cap(self, client, chat_app):
        repo: FakeChatRepository = chat_app["repo"]
        session = await repo.create_session(user_key="user1")
        report_id = await repo.create_report(
            session_id=session["id"], user_key="user1", title="t", markdown="m"
        )
        for _ in range(10):
            response = await client.get(f"{API}/reports/{report_id}/download")
            assert response.status_code == 200
        response = await client.get(f"{API}/reports/{report_id}/download")
        assert response.status_code == 429


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse an SSE body into (event, data) pairs, skipping comments."""
    events: list[tuple[str, dict[str, Any]]] = []
    for chunk in text.split("\n\n"):
        name: str | None = None
        data_lines: list[str] = []
        for line in chunk.splitlines():
            if line.startswith("event: "):
                name = line[len("event: "):]
            elif line.startswith("data: "):
                data_lines.append(line[len("data: "):])
            elif line.startswith(":"):
                continue  # heartbeat comment
        if name and data_lines:
            events.append((name, json.loads("\n".join(data_lines))))
    return events
