"""Chat router — the agent's HTTP + SSE surface (§4, §5).

Endpoints (under ``/api/v1/chat``):

====================================== =====================================
Endpoint                               Purpose
====================================== =====================================
``POST /chat/sessions``                Start a conversation (optional first
                                       message; sessions quota applies)
``GET  /chat/sessions``                The caller's sessions
``GET  /chat/sessions/{id}``           Session info + state summary
``GET  /chat/sessions/{id}/messages``  History with blocks (UI reload)
``POST /chat/sessions/{id}/messages``  One turn — SSE stream or JSON
``POST /chat/sessions/{id}/survey``    Survey answers → resume the graph
``POST /chat/uploads``                 Attachment upload → lake ticket ids
``GET  /chat/reports/{id}/download``   Report download (quota-checked)
``GET  /chat/quota``                   Remaining budgets for this caller
====================================== =====================================

**SSE protocol** (``text/event-stream``, direct from Render — §4: never
proxied through Vercel). Events arrive live as the turn progresses:
``message_start`` → ``tool_start``/``tool_end`` (per tool, with duration
and status) → ``block`` (per envelope block, the moment it is ready) →
``done`` (the authoritative full envelope) | ``error``. Comment
heartbeats keep proxies from idling the stream during slow turns. Live
``block`` events show progress in arrival order; ``done`` carries the
canonical block order (artifacts first, the synthesis text last,
below the generated blocks) — the frontend renders live and
re-renders from ``done``.

**Quotas** (``core/rate_limit.py``): every repeatable action is metered
per user (hashed identity from ``core/security.py``) — messages
(10/hour, 20/day), sessions (5/day), uploads (10/day), report
downloads (10/day), report generation (3/day, the deep-synthesis
budget, enforced by the graph's pre-tool gate). 429 responses carry
``Retry-After`` and the action's limits.

**Attachments**: uploads return lake-backed ticket ids; a message may
reference at most ``chat_max_attachments_per_message`` of them and a
session at most ``chat_max_attachments_per_chat``. Valid tickets are
resolved to their lake keys and stored on the message row
(``attached_files``) — raw URLs never enter the payload (§2).

**Persistence discipline**: the user message is stored *before* the
graph runs (a crash mid-turn loses the answer, never the question), and
the assistant message + blocks + state snapshot are stored after —
``done`` means persisted.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from datetime import datetime, timezone
from typing import Annotated, Any, AsyncIterator, Callable

from fastapi import APIRouter, Query, Request
from fastapi.responses import PlainTextResponse, StreamingResponse

from src.agent.blocks import (
    ChatEnvelope,
    CompletedSurveyBlock,
    EVENT_DONE,
    EVENT_ERROR,
    EVENT_MESSAGE_START,
    UsageBlock,
    sse_frame,
)
from src.agent.graph import AgentGraph
from src.agent.guardrails import Guardrails
from src.agent.intent import IntentRouter
from src.agent.state import AgentState
from src.agent.tools.base import ToolContext
from src.agent.tools.survey_gen import apply_survey_answers
from src.api.chat_schemas import (
    CreateSessionRequest,
    SendMessageRequest,
    SurveyAnswersRequest,
)
from src.api.deps import ChatDeps, ChatDepsDep
from src.core.exceptions import (
    ConflictError,
    REAError,
    InvalidInputError,
)
from src.core.logging import get_logger
from src.core.security import ChatIdentity
from src.db.repositories.chat import ChatRepository

logger = get_logger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])


def _build_graph(
    deps: ChatDeps,
    identity: ChatIdentity,
    on_event: Callable[[str, dict[str, Any]], Any] | None,
) -> AgentGraph:
    async def pre_tool_hook(tool_name: str) -> None:
        """Quota gate for expensive tools (the reports generation cap)."""
        await deps.limiter.check_and_increment("reports", identity.user_key)

    async def refund_tool_hook(tool_name: str) -> None:
        """Refund the generation unit when the tool *failed* (L12): a
        pool-less or all-models-spent report_gen must not consume the
        3/day budget the user never received a report for."""
        try:
            await deps.limiter.refund("reports", identity.user_key)
        except Exception as error:  # noqa: BLE001 - refund is best-effort
            logger.warning("chat.report_refund_failed", error=str(error))

    return AgentGraph(
        intent_router=IntentRouter(deps.pool),
        guardrails=Guardrails(deps.pool),
        on_event=on_event,
        pre_tool_hook=pre_tool_hook,
        refund_tool_hook=refund_tool_hook,
    )


def _tool_context(
    deps: ChatDeps,
    session_id: str,
    identity: ChatIdentity,
    attachments: list[dict[str, Any]] | None = None,
) -> ToolContext:
    return ToolContext(
        session_factory=deps.session_factory,
        settings=deps.settings,
        pool=deps.pool,
        redis=deps.redis,
        cache_version=deps.settings.cache_version,
        session_id=session_id,
        user_id=identity.user_key,
        device_id=identity.device_key,
        shared={
            "query_embedder": deps.query_embedder,
            "storage": deps.storage,
            # The turn's resolved attachment descriptors — the semantic
            # search tool reads them to embed image attachments inline.
            "attachments": attachments or [],
        },
    )


async def _load_state(
    deps: ChatDeps, session_id: str, identity: ChatIdentity
) -> AgentState:
    """Ownership-checked state load (foreign ids are a 404)."""
    async with deps.session_factory() as session:
        repo = ChatRepository(session)
        row = await repo.get_session(
            uuid.UUID(session_id), user_key=identity.user_key
        )
        return AgentState.from_snapshot(session_id, row.get("state"))


def _validate_message_length(message: str, deps: ChatDeps) -> None:
    """Reject over-length messages with the standard 422 envelope (the
    schema allows 4000 chars of transport; the policy cap is tighter)."""
    limit = deps.settings.chat_message_max_length
    if len(message) > limit:
        raise InvalidInputError(
            f"Message too long ({len(message)} > {limit} characters).",
            details={"limit": limit, "received": len(message)},
        )


# ---------------------------------------------------------------------------
# Attachments: ticket registry (uploads validated & resolved at use time)
# ---------------------------------------------------------------------------

# Local-dev stand-in for the object lake (no S3 configured): keeps the
# upload flow complete without credentials; never used in production.
# The value stores the *raw* body so the RAG path can re-read it (the
# semantic tool reads via ``get_bytes_gz``-shaped keys; the local keys
# carry no .gz suffix and the reader handles both).
_LOCAL_UPLOADS: dict[str, dict[str, Any]] = {}
_LOCAL_UPLOADS_MAX = 1000  # bounded dev-only fallback (L10)

_EXT_FOR_CONTENT_TYPE = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "application/pdf": ".pdf",
}


async def _resolve_attachments(
    deps: ChatDeps,
    identity: ChatIdentity,
    tickets: list[str],
    session_id: uuid.UUID,
) -> list[dict[str, Any]]:
    """Upload tickets → constrained attached_files descriptors.

    Enforces, in order: the per-message cap, ticket validity (uploaded
    by this user), and the per-session cap (counted from stored turns).
    Raises :class:`ValidationError` with the offending bound so the
    client gets an actionable 422, not a silent drop.
    """
    settings = deps.settings
    if len(tickets) > settings.chat_max_attachments_per_message:
        raise InvalidInputError(
            "Too many attachments for one message.",
            details={
                "limit": settings.chat_max_attachments_per_message,
                "received": len(tickets),
            },
        )

    async with deps.session_factory() as session:
        repo = ChatRepository(session)
        already = await repo.count_session_attachments(session_id)

    resolved: list[dict[str, Any]] = []
    for ticket in tickets:
        if ticket in _LOCAL_UPLOADS:
            entry = _LOCAL_UPLOADS[ticket]
            resolved.append(
                {
                    "key": f"local://{ticket}{entry['ext']}",
                    "ext": entry["ext"],
                    "size_bytes": entry["size"],
                    "compressed": False,  # local fallback stores raw bytes
                }
            )
            continue
        # Lake-backed ticket: the key embeds the uploader's hashed id —
        # recompute and verify existence instead of trusting the id.
        prefix = f"chat/{identity.user_key}/{ticket}"
        if deps.storage is None:
            raise InvalidInputError(
                "Unknown attachment ticket.", details={"ticket": ticket}
            )
        matches = await deps.storage.list_keys(prefix=prefix, limit=2)
        if not matches:
            raise InvalidInputError(
                "Unknown attachment ticket.", details={"ticket": ticket}
            )
        key = matches[0]
        # Uploads are stored gzipped (L16) — the key is
        # ``…{ticket}{ext}.gz``; the attachment's own ext sits before
        # the .gz suffix.
        stem, _, last = key.rpartition(".")
        ext_from_key = stem.rsplit(".", 1)[-1] if last == "gz" else last
        resolved.append(
            {
                "key": key,
                "ext": "." + ext_from_key,
                "size_bytes": None,  # HEAD per file: not worth a call
                "compressed": True,  # lake objects are gzipped (L16)
            }
        )

    if already + len(resolved) > settings.chat_max_attachments_per_chat:
        raise InvalidInputError(
            "Attachment limit for this conversation reached.",
            details={
                "limit": settings.chat_max_attachments_per_chat,
                "already_attached": already,
            },
        )
    return resolved


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------


@router.post("/sessions")
async def create_session(
    payload: CreateSessionRequest, deps: ChatDepsDep
) -> Any:
    """Start a conversation; with a first message, run the first turn.

    ``stream=true`` (default): SSE — a ``session`` frame first (the id
    the client cannot know otherwise), then the live event protocol.
    ``stream=false``: session + complete envelope as JSON.
    """
    identity = deps.identity
    await deps.limiter.check_and_increment("sessions", identity.user_key)

    async with deps.session_factory() as session:
        repo = ChatRepository(session)
        created = await repo.create_session(user_key=identity.user_key)

    session_id = created["id"]
    if payload.message:
        _validate_message_length(payload.message, deps)
        # A first message consumes the message quota like any turn, and
        # is stored like any turn (crash-safe ordering, same as
        # send_message: the question persists before the graph runs).
        await deps.limiter.check_and_increment("messages", identity.user_key)
        attachments = (
            await _resolve_attachments(
                deps, identity, payload.attachments, uuid.UUID(session_id)
            )
            if payload.attachments
            else None
        )
        async with deps.session_factory() as session:
            repo = ChatRepository(session)
            await repo.add_message(
                uuid.UUID(session_id),
                role="user",
                content=payload.message,
                attached_files=attachments,
            )
        if payload.stream:
            # L11: the first turn streams like any other. The session
            # frame goes first so the client learns the id before the
            # turn's events arrive (it cannot know it otherwise).
            message = payload.message

            async def _first_turn_stream() -> AsyncIterator[str]:
                yield sse_frame(
                    "session", {"session": _public_session(created)}
                )
                async for frame in _turn_stream(
                    deps, session_id, identity, message,
                    survey_answers=None, attachments=attachments,
                ):
                    yield frame

            return StreamingResponse(
                _first_turn_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )
        envelope = await _run_turn(
            deps, session_id, identity, payload.message,
            survey_answers=None, attachments=attachments,
        )
        return {
            "session": _public_session(created),
            "envelope": json.loads(envelope.model_dump_json()),
        }
    return {"session": _public_session(created), "envelope": None}


@router.get("/sessions")
async def list_sessions(deps: ChatDepsDep) -> dict[str, Any]:
    """The caller's sessions (ownership by hashed identity)."""
    async with deps.session_factory() as session:
        repo = ChatRepository(session)
        sessions = await repo.list_sessions(user_key=deps.identity.user_key)
    return {"sessions": [_public_session(s) for s in sessions]}


@router.get("/sessions/{session_id}")
async def get_session(session_id: uuid.UUID, deps: ChatDepsDep) -> dict[str, Any]:
    async with deps.session_factory() as session:
        repo = ChatRepository(session)
        row = await repo.get_session(
            session_id, user_key=deps.identity.user_key
        )
    state = AgentState.from_snapshot(str(session_id), row.get("state"))
    return {
        "session": _public_session(row),
        "phase": state.phase,
        "criteria": state.criteria.model_dump(exclude_defaults=True),
        "has_pending_survey": state.pending_survey is not None,
    }


@router.get("/sessions/{session_id}/messages")
async def list_messages(
    session_id: uuid.UUID,
    deps: ChatDepsDep,
    # Bounded (N8): an unbounded page could walk the whole transcript in
    # one request; 200 messages ≈ 100 turns, far past any real session.
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> dict[str, Any]:
    """History with blocks — the UI reload path (artifacts replay from
    storage, tools never re-run)."""
    async with deps.session_factory() as session:
        repo = ChatRepository(session)
        # Ownership check first (404 on foreign ids).
        await repo.get_session(session_id, user_key=deps.identity.user_key)
        messages = await repo.list_messages(session_id, limit=limit)
    return {"messages": messages}


# ---------------------------------------------------------------------------
# The turn (SSE or JSON)
# ---------------------------------------------------------------------------


@router.post("/sessions/{session_id}/messages")
async def send_message(
    session_id: uuid.UUID,
    payload: SendMessageRequest,
    deps: ChatDepsDep,
) -> Any:
    """One chat turn.

    ``stream=true`` (default): ``text/event-stream`` with the live event
    protocol. ``stream=false``: the complete envelope as JSON.
    """
    identity = deps.identity
    # Validate before metering (M4): an over-length message must not
    # burn a messages unit for a turn that never executes.
    _validate_message_length(payload.message, deps)
    await deps.limiter.check_and_increment("messages", identity.user_key)

    # Ownership + existence, then the question stored before the turn
    # runs (crash-safe ordering: lose the answer, never the question).
    await _load_state(deps, str(session_id), identity)
    attachments = (
        await _resolve_attachments(
            deps, identity, payload.attachments, session_id
        )
        if payload.attachments
        else None
    )
    async with deps.session_factory() as session:
        repo = ChatRepository(session)
        await repo.add_message(
            session_id,
            role="user",
            content=payload.message,
            attached_files=attachments,
        )

    if payload.stream:
        return StreamingResponse(
            _turn_stream(
                deps, str(session_id), identity, payload.message,
                payload.survey_answers, attachments=attachments,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    envelope = await _run_turn(
        deps,
        str(session_id),
        identity,
        payload.message,
        survey_answers=payload.survey_answers,
        attachments=attachments,
    )
    return json.loads(envelope.model_dump_json())


@router.post("/sessions/{session_id}/survey")
async def submit_survey(
    session_id: uuid.UUID,
    payload: SurveyAnswersRequest,
    deps: ChatDepsDep,
) -> Any:
    """Resume the graph with structured survey answers — the survey
    block's "one extra round-trip" (§4), metered as a message turn.

    Serves both state machines: the criteria survey (resumes into a
    property search) and the report tool's questionnaire (resumes into
    the report generate leg).

    The answers are NOT displayed as a chat user message (Addition 3):
    they go straight to the model, and the user message row carries a
    compact ``completed_survey`` block instead — a clickable record of
    the choices the chat stack can expand."""
    identity = deps.identity

    # Ownership/phase check first (M4): a session with no pending
    # survey must not consume a messages unit.
    state = await _load_state(deps, str(session_id), identity)
    if state.pending_survey is None and state.pending_report_survey is None:
        raise ConflictError(
            "No pending survey for this session.",
            details={"session_id": str(session_id)},
        )

    await deps.limiter.check_and_increment("messages", identity.user_key)

    # Which state machine is answering (the block's header copy + the
    # answer-mapping below).
    is_report_questionnaire = state.pending_report_survey is not None
    pending = (
        state.pending_report_survey
        if is_report_questionnaire
        else state.pending_survey
    ) or {}

    # The completed-survey block rides the user message row (Addition
    # 3): the history reload replays it, never a raw answers dump.
    completed = CompletedSurveyBlock(
        survey_id=str(payload.survey_id or pending.get("id") or "sq"),
        kind="report" if is_report_questionnaire else "criteria",
        prompt=str(pending.get("prompt") or ""),
        answers=dict(payload.answers),
    ).model_dump()

    async with deps.session_factory() as session:
        repo = ChatRepository(session)
        await repo.add_message(
            session_id,
            role="user",
            content=json.dumps(payload.answers, ensure_ascii=False),
            blocks=[completed],
        )

    # The structured path carries its own routing: the API knows this
    # is an answer turn, so the graph skips the Jev call (intent_hint).
    # The hint names the *destination* and is computed AFTER applying
    # the answers — answering a pending survey means the user wants the
    # action it exists to trigger, so the plan resolves to db_search
    # whenever the answers make the criteria searchable, and a report
    # questionnaire always resumes into the report's generate leg.
    # _execute_turn re-applies the answers to its own freshly-loaded
    # state; applying here too is idempotent.
    if is_report_questionnaire:
        from src.agent.tools.report_gen import apply_report_answers

        apply_report_answers(state, payload.answers)
        intent_hint = "generate_report"
    else:
        apply_survey_answers(state, payload.answers)
        intent_hint = (
            "property_search"
            if state.criteria.is_minimally_searchable()
            else "chitchat"
        )
    envelope = await _execute_turn(
        deps,
        str(session_id),
        identity,
        json.dumps(payload.answers, ensure_ascii=False),
        survey_answers=payload.answers,
        on_event=None,
        intent_hint=intent_hint,
        user_blocks=[completed],
    )
    return json.loads(envelope.model_dump_json())


# ---------------------------------------------------------------------------
# Uploads & reports
# ---------------------------------------------------------------------------


@router.post("/uploads")
async def upload_attachment(
    request: Request, deps: ChatDepsDep
) -> dict[str, Any]:
    """Store one attachment in the lake; returns a ticket id.

    Bounds (settings): 2 MiB per file, extensions .jpg/.jpeg/.png/.webp/
    .pdf, per-message/per-chat caps enforced at message time. The
    uploads quota (10/day) applies per user.
    """
    identity = deps.identity
    # Validate the request before metering (M4): a rejected upload
    # must not burn one of the 10 daily units.
    settings = deps.settings
    content_type = (request.headers.get("content-type") or "").split(";")[0]
    ext = _EXT_FOR_CONTENT_TYPE.get(content_type)
    if ext is None:
        raise InvalidInputError(
            "Unsupported attachment type. Allowed: JPG, PNG, WebP, PDF.",
            details={"received_content_type": content_type or None},
        )

    # Cheap Content-Length pre-check before reading the body into
    # memory: an oversized upload is rejected without buffering it.
    declared_length = request.headers.get("content-length")
    if declared_length is not None and int(declared_length) > (
        settings.chat_max_attachment_bytes
    ):
        raise InvalidInputError(
            "Attachment too large (max 2 MiB).",
            details={"limit_bytes": settings.chat_max_attachment_bytes},
        )

    await deps.limiter.check_and_increment("uploads", identity.user_key)

    body = await request.body()
    if not body:
        raise InvalidInputError("Empty upload.")
    if len(body) > settings.chat_max_attachment_bytes:
        raise InvalidInputError(
            "Attachment too large (max 2 MiB).",
            details={"limit_bytes": settings.chat_max_attachment_bytes},
        )

    ticket = uuid.uuid4().hex[:16]
    if deps.storage is not None:
        # Gzipped on write (L16): the config comment promises "stored
        # compressed in lake", and the .gz suffix is the lake's own
        # convention (put_json_gz). get_bytes decompresses on read.
        key = f"chat/{identity.user_key}/{ticket}{ext}.gz"
        compressed = await deps.storage.put_bytes_gz(key, body, content_type=content_type)
        stored_size = len(compressed)
    else:
        # No lake configured (local dev): a process-local ticket keeps
        # the flow testable end-to-end; the message-time validator
        # accepts exactly these. The raw body is retained so the RAG
        # path (semantic_search reading attachment bytes) works
        # identically with and without the lake.
        if len(_LOCAL_UPLOADS) >= _LOCAL_UPLOADS_MAX:
            _LOCAL_UPLOADS.pop(next(iter(_LOCAL_UPLOADS)))
        _LOCAL_UPLOADS[ticket] = {
            "ext": ext,
            "size": len(body),
            "body": body,
        }
        key = f"local://{ticket}{ext}"
        stored_size = len(body)

    return {
        "ticket": ticket,
        "key": key,
        "ext": ext,
        "size_bytes": len(body),
        "stored_bytes": stored_size,
        "max_per_message": settings.chat_max_attachments_per_message,
        "max_per_chat": settings.chat_max_attachments_per_chat,
    }


@router.get("/reports/{report_id}/download")
async def download_report(
    report_id: int, deps: ChatDepsDep, format: str = "json"
) -> Any:
    """Fetch a generated report (quota-checked, ownership-checked).

    ``format=json`` (default): the full report payload for in-app
    rendering. ``format=md|txt``: the report body as a downloadable
    file (``text/markdown``) with a content-disposition filename —
    the "generated reports" download the chat UI offers.
    """
    identity = deps.identity
    # Ownership first (M4): a 404 on a foreign/unknown report must not
    # consume one of the caller's daily download units.
    async with deps.session_factory() as session:
        repo = ChatRepository(session)
        report = await repo.get_report(report_id, user_key=identity.user_key)

    await deps.limiter.check_and_increment(
        "report_downloads", identity.user_key
    )

    if format in ("md", "txt"):
        safe_title = _safe_filename(report["title"] or f"report-{report_id}")
        return PlainTextResponse(
            report["content"],
            media_type="text/markdown; charset=utf-8",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="{safe_title}.md"'
                ),
            },
        )

    return {
        "id": report["id"],
        "session_id": report["session_id"],
        "title": report["title"],
        "md": report["content"],
        "context": report["context"],
        "created_at": report["created_at"],
    }


# ---------------------------------------------------------------------------
# Quota visibility
# ---------------------------------------------------------------------------


@router.get("/quota")
async def get_quota(deps: ChatDepsDep) -> dict[str, Any]:
    """Remaining budgets for the caller (a read — consumes nothing)."""
    from src.core.rate_limit import KNOWN_ACTIONS

    identity = deps.identity
    remaining: dict[str, Any] = {}
    for action in KNOWN_ACTIONS:
        remaining[action] = await deps.limiter.remaining(
            action, identity.user_key
        )
    return {
        "user_key": identity.user_key,
        "remaining": remaining,
        "limits": {
            "messages_per_hour": deps.settings.rate_limit_messages_per_hour,
            "messages_per_day": deps.settings.rate_limit_messages_per_day,
            "sessions_per_day": deps.settings.rate_limit_sessions_per_day,
            "uploads_per_day": deps.settings.rate_limit_uploads_per_day,
            "report_downloads_per_day": (
                deps.settings.rate_limit_report_downloads_per_day
            ),
            "reports_per_day": deps.settings.rate_limit_reports_per_day,
        },
    }


# ---------------------------------------------------------------------------
# Turn execution (shared by stream and JSON paths)
# ---------------------------------------------------------------------------


async def _run_turn(
    deps: ChatDeps,
    session_id: str,
    identity: ChatIdentity,
    message: str,
    *,
    survey_answers: dict[str, Any] | None,
    attachments: list[dict[str, Any]] | None = None,
) -> ChatEnvelope:
    """Execute one turn without streaming; returns the envelope."""
    return await _execute_turn(
        deps, session_id, identity, message, survey_answers,
        on_event=None, attachments=attachments,
    )


async def _execute_turn(
    deps: ChatDeps,
    session_id: str,
    identity: ChatIdentity,
    message: str,
    survey_answers: dict[str, Any] | None,
    *,
    on_event: Callable[[str, dict[str, Any]], Any] | None,
    intent_hint: str | None = None,
    attachments: list[dict[str, Any]] | None = None,
    user_blocks: list[dict[str, Any]] | None = None,
) -> ChatEnvelope:
    """The shared turn core: load state → run graph → persist → envelope.

    ``on_event`` (the SSE path) receives every event live; the graph
    itself holds the callback, so tool and block events fire the moment
    they happen. ``attachments`` are the turn's resolved attachment
    descriptors (already persisted on the user message row) — they ride
    the tool context so the semantic-search tool can embed image files.
    ``user_blocks`` are blocks already persisted on the user message row
    (the completed-survey record, Addition 3) — they lead the envelope
    so the client renders the clickable record where the user message
    would have stood.
    """
    started = time.monotonic()
    state = await _load_state(deps, session_id, identity)
    if survey_answers:
        # Structured answers land directly in the criteria (the same
        # sanitizer the free-text path uses); a pending *report*
        # questionnaire folds them through its own programmatic mapping
        # (price_range labels → budget bounds). The phase/plan
        # transition stays the *graph's* to make; the graph rewrites the
        # intent to the destination once the answers are in.
        if state.pending_report_survey is not None:
            from src.agent.tools.report_gen import apply_report_answers

            apply_report_answers(state, survey_answers)
        else:
            apply_survey_answers(state, survey_answers)

    # The routing hint for answers names the destination and is decided
    # here (after the answers are applied) so the tool plan is exactly
    # what the answered questionnaire exists to trigger (C1): a
    # criteria survey resumes into a search when the criteria became
    # searchable; a report questionnaire always resumes into the
    # report's generate leg.
    if intent_hint is None and survey_answers:
        if state.pending_report_survey is not None:
            intent_hint = "generate_report"
        elif state.pending_survey is not None:
            intent_hint = (
                "property_search"
                if state.criteria.is_minimally_searchable()
                else "chitchat"
            )

    async def _emit(event: str, data: dict[str, Any]) -> None:
        if on_event is not None:
            await on_event(event, data)

    await _emit(EVENT_MESSAGE_START, {"session_id": session_id})

    graph = _build_graph(deps, identity, on_event=_emit)
    context = _tool_context(
        deps, session_id, identity, attachments=attachments
    )
    turn = await graph.run_turn(
        context, state, message, intent_hint=intent_hint
    )

    # Persist the assistant turn + state snapshot (done = persisted).
    async with deps.session_factory() as session:
        repo = ChatRepository(session)
        message_id = await repo.add_message(
            uuid.UUID(session_id),
            role="assistant",
            content=_text_of(turn.blocks),
            blocks=turn.blocks,
        )
        await repo.save_state_snapshot(
            uuid.UUID(session_id), state.to_snapshot()
        )
        # Bump the session's last_active_at (N9): "recently active" is a
        # turn-granular fact, not a creation-granular one — the sessions
        # list and any future reaper order by it. Best effort by design.
        await repo.touch_session(uuid.UUID(session_id))

    envelope = ChatEnvelope(
        session_id=session_id,
        message_id=message_id,
        # The completed-survey record (already on the user message row)
        # leads the turn's blocks — the client renders it as the
        # clickable stack entry where the answers' user message would
        # have stood (Addition 3).
        blocks=[*(user_blocks or []), *turn.blocks],  # type: ignore[arg-type,list-item]
        usage=UsageBlock(
            model=turn.models_used[-1] if turn.models_used else None,
            provider=turn.provider,
            ms=int((time.monotonic() - started) * 1000),
            blocks=len(user_blocks or []) + len(turn.blocks),
            tool_calls=len(turn.tool_events),
            llm_calls=turn.llm_calls,
        ),
        created_at=datetime.now(timezone.utc),
    )
    await _emit(
        EVENT_DONE, json.loads(envelope.model_dump_json())
    )
    return envelope


async def _turn_stream(
    deps: ChatDeps,
    session_id: str,
    identity: ChatIdentity,
    message: str,
    survey_answers: dict[str, Any] | None,
    attachments: list[dict[str, Any]] | None = None,
) -> AsyncIterator[str]:
    """The SSE generator: live events as they happen, heartbeats between.

    The turn runs in a task feeding an asyncio queue; this generator
    drains the queue, converting receive timeouts into heartbeat
    comments so intermediate proxies keep the connection open.
    """
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

    async def on_event(event: str, data: dict[str, Any]) -> None:
        await queue.put((event, data))

    async def runner() -> None:
        try:
            await _execute_turn(
                deps, session_id, identity, message, survey_answers,
                on_event=on_event, attachments=attachments,
            )
        except REAError as error:
            await queue.put(
                (
                    EVENT_ERROR,
                    {
                        "code": error.code,
                        "message": error.message,
                        "details": error.details,
                    },
                )
            )
        except Exception as error:  # noqa: BLE001 - the stream must close
            logger.exception("chat.stream_failed", error=str(error))
            await queue.put(
                (
                    EVENT_ERROR,
                    {"code": "internal_error", "message": "The turn failed."},
                )
            )
        finally:
            await queue.put(None)

    task = asyncio.create_task(runner())
    try:
        while True:
            try:
                item = await asyncio.wait_for(
                    queue.get(),
                    timeout=deps.settings.chat_stream_heartbeat_seconds,
                )
            except asyncio.TimeoutError:
                yield ": heartbeat\n\n"
                continue
            if item is None:
                break
            event, data = item
            yield sse_frame(event, data)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _public_session(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "created_at": row.get("created_at"),
        "last_active_at": row.get("last_active_at"),
    }


def _text_of(blocks: list[dict[str, Any]]) -> str:
    """The assistant turn's searchable text (first text block, or a
    summary line for artifact-only turns)."""
    for block in blocks:
        if block.get("type") == "text":
            return str(block.get("md", ""))[:20000]
    kinds = [str(b.get("type")) for b in blocks if b.get("type")]
    return f"[{', '.join(kinds)}]" if kinds else ""


def _safe_filename(title: str) -> str:
    """A download-safe filename: ASCII alphanumerics, dashes, no dots."""
    cleaned = "".join(
        ch if ch.isascii() and (ch.isalnum() or ch == "-") else "-"
        for ch in title
    ).strip("-")
    return cleaned[:60] or "report"


__all__ = ["router"]
