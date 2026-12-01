"""Chat repository — sessions, messages and reports (§2 chat tables).

The persistence half of the agent layer: everything the chat API stores
and re-reads goes through here, so the API layer stays stateless.

Design notes:

* **Commits are explicit and rare.** The read API never writes; chat
  does (sessions, messages, reports). Each write method commits in its
  own short transaction — the graph and the SSE stream orchestrate,
  the repository persists atomically per logical record.
* **State snapshots are opaque.** ``chat_sessions.state`` stores the
  agent state's JSON snapshot verbatim (versioned by the state module
  itself); the repository never interprets it — resume logic belongs
  to :mod:`src.agent.state`.
* **Soft failure for reads.** A history read on a broken session
  returns empty, not an error: a refreshed browser must always be able
  to rebuild the UI, even mid-outage (the messages are in Postgres,
  not Redis — Neon being asleep just means the first read waits out
  the cold start).
* **user_key discipline.** Session creation accepts the hashed identity
  from :mod:`src.core.security` and nothing else; queries filter by it
  so one user can never read another's sessions or reports.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.exceptions import DatabaseError, NotFoundError
from src.core.logging import get_logger
from src.db.models import ChatMessage, ChatReport, ChatSession

logger = get_logger(__name__)


class ChatRepository:
    """Reads/writes over the chat aggregate (sessions/messages/reports)."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    async def create_session(
        self, *, user_key: str, state: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """One new conversation; returns the session row as a dict."""
        session = ChatSession(id=uuid4(), user_key=user_key[:64], state=state)
        self._session.add(session)
        await self._commit("create_session")
        return self._session_dict(session, user_key=user_key)

    async def get_session(
        self, session_id: UUID, *, user_key: str
    ) -> dict[str, Any]:
        """One session, ownership-checked (a foreign session id is a
        404, not a 403 — existence must not leak across users)."""
        row = await self._get_session_row(session_id)
        if row is None or not self._owned(row, user_key):
            raise NotFoundError(
                "Chat session not found.",
                details={"session_id": str(session_id)},
            )
        return self._session_dict(row, user_key=user_key)

    async def touch_session(self, session_id: UUID) -> None:
        """Bump ``last_active_at`` (best effort; never fails a turn)."""
        try:
            await self._session.execute(
                update(ChatSession)
                .where(ChatSession.id == session_id)
                .values(last_active_at=func.now())
            )
            await self._session.commit()
        except SQLAlchemyError as error:
            await self._session.rollback()
            logger.warning(
                "chat.touch_session_failed", error=str(error)[:200]
            )

    async def save_state_snapshot(
        self, session_id: UUID, snapshot: dict[str, Any]
    ) -> None:
        """Persist the agent state snapshot (the resume contract)."""
        try:
            await self._session.execute(
                update(ChatSession)
                .where(ChatSession.id == session_id)
                .values(state=snapshot, last_active_at=func.now())
            )
            await self._session.commit()
        except SQLAlchemyError as error:
            await self._session.rollback()
            raise self._database_error("save_state_snapshot", error) from error

    async def list_sessions(
        self, *, user_key: str, limit: int = 20
    ) -> list[dict[str, Any]]:
        """The user's sessions, newest activity first."""
        try:
            rows = (
                await self._session.execute(
                    select(ChatSession)
                    .where(ChatSession.user_key == user_key)
                    .order_by(ChatSession.last_active_at.desc())
                    .limit(limit)
                )
            ).all()
        except SQLAlchemyError:
            await self._session.rollback()
            return []
        return [self._session_dict(r[0], user_key=user_key) for r in rows]

    # ------------------------------------------------------------------
    # Messages
    # ------------------------------------------------------------------

    async def add_message(
        self,
        session_id: UUID,
        *,
        role: str,
        content: str,
        blocks: list[dict[str, Any]] | None = None,
        attached_files: list[dict[str, Any]] | None = None,
    ) -> int:
        """Append one turn; returns the new message id."""
        message = ChatMessage(
            session_id=session_id,
            role=role,
            content=content[:20000],
            blocks=blocks,
            attached_files=attached_files,
        )
        self._session.add(message)
        await self._commit("add_message")
        return int(message.id or 0)

    async def list_messages(
        self, session_id: UUID, *, limit: int = 50, before_id: int | None = None
    ) -> list[dict[str, Any]]:
        """A session's messages (ascending), for UI reload; blocks ride
        along so artifacts replay without tool re-runs."""
        try:
            stmt = (
                select(ChatMessage)
                .where(ChatMessage.session_id == session_id)
                .order_by(ChatMessage.id.desc())
                .limit(limit)
            )
            if before_id is not None:
                stmt = stmt.where(ChatMessage.id < before_id)
            rows = (await self._session.execute(stmt)).all()
        except SQLAlchemyError as error:
            await self._session.rollback()
            logger.warning(
                "chat.list_messages_failed", error=str(error)[:200]
            )
            return []
        messages = [self._message_dict(r[0]) for r in reversed(rows)]
        return messages

    async def count_session_attachments(self, session_id: UUID) -> int:
        """How many attachments the session already carries (the
        per-chat cap, enforced at message time).

        Counts the array lengths of every ``attached_files`` JSONB in
        one aggregate read — cheaper than loading messages, and correct
        even when several turns each attach a file.
        """
        try:
            row = await self._session.execute(
                select(
                    func.coalesce(
                        func.sum(
                            func.jsonb_array_length(
                                ChatMessage.attached_files
                            )
                        ),
                        0,
                    )
                ).where(
                    ChatMessage.session_id == session_id,
                    ChatMessage.attached_files.isnot(None),
                )
            )
            return int(row.scalar() or 0)
        except SQLAlchemyError as error:
            await self._session.rollback()
            # An unreadable count must not brick messaging: report 0
            # (the per-message cap and the uploads quota still bound).
            logger.warning(
                "chat.count_attachments_failed", error=str(error)[:200]
            )
            return 0

    # ------------------------------------------------------------------
    # Reports
    # ------------------------------------------------------------------

    async def create_report(
        self,
        *,
        session_id: UUID | str,
        user_key: str,
        title: str,
        markdown: str,
        context: dict[str, Any] | None = None,
    ) -> int:
        """Persist one generated report; returns its id (download key)."""
        report = ChatReport(
            session_id=UUID(str(session_id)),
            user_key=user_key[:64],
            title=title[:200],
            content=markdown,
            context=context,
        )
        self._session.add(report)
        await self._commit("create_report")
        return int(report.id or 0)

    async def get_report(
        self, report_id: int, *, user_key: str
    ) -> dict[str, Any]:
        """One report, ownership-checked (the download endpoint)."""
        try:
            row = (
                await self._session.execute(
                    select(ChatReport).where(ChatReport.id == report_id)
                )
            ).first()
        except SQLAlchemyError as error:
            await self._session.rollback()
            raise self._database_error("get_report", error) from error
        if row is None or row[0].user_key != user_key:
            raise NotFoundError(
                "Report not found.",
                details={"report_id": report_id},
            )
        report = row[0]
        return {
            "id": report.id,
            "session_id": str(report.session_id),
            "title": report.title,
            "content": report.content,
            "context": report.context,
            "created_at": report.created_at,
        }

    async def prune_expired_reports(self) -> int:
        """Delete reports past their retention bound (maintenance)."""
        try:
            result = await self._session.execute(
                delete(ChatReport).where(
                    ChatReport.expires_at.isnot(None),
                    ChatReport.expires_at < func.now(),
                )
            )
            await self._session.commit()
            return int(getattr(result, "rowcount", 0) or 0)
        except SQLAlchemyError as error:
            await self._session.rollback()
            raise self._database_error("prune_expired_reports", error) from error

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _get_session_row(self, session_id: UUID) -> ChatSession | None:
        try:
            row = (
                await self._session.execute(
                    select(ChatSession).where(ChatSession.id == session_id)
                )
            ).first()
            return row[0] if row else None
        except SQLAlchemyError as error:
            await self._session.rollback()
            raise self._database_error("get_session", error) from error

    @staticmethod
    def _owned(row: ChatSession, user_key: str) -> bool:
        # Pre-0006 rows carry '' (unknown owner) and stay accessible to
        # any presenter of the unguessable UUID; everything newer is
        # hard-owned by its creator's hashed identity.
        return row.user_key in ("", user_key)

    @staticmethod
    def _session_dict(row: ChatSession, *, user_key: str) -> dict[str, Any]:
        return {
            "id": str(row.id),
            "created_at": row.created_at,
            "last_active_at": row.last_active_at,
            "state": row.state,
            "user_key": user_key,
        }

    @staticmethod
    def _message_dict(row: ChatMessage) -> dict[str, Any]:
        return {
            "id": row.id,
            "session_id": str(row.session_id),
            "role": row.role,
            "content": row.content,
            "blocks": row.blocks,
            "attached_files": row.attached_files,
            "created_at": row.created_at,
        }

    async def _commit(self, operation: str) -> None:
        try:
            await self._session.commit()
        except SQLAlchemyError as error:
            await self._session.rollback()
            raise self._database_error(operation, error) from error

    def _database_error(self, operation: str, error: Exception) -> DatabaseError:
        logger.error(
            "repo.chat_query_failed",
            operation=operation,
            error=str(error)[:300],
            error_type=type(error).__name__,
        )
        return DatabaseError(
            f"Chat store operation failed ({operation}).",
            details={"operation": operation},
        )


__all__ = ["ChatRepository"]
