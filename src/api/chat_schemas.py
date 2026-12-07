"""Chat request schemas — the wire contracts of the agent API.

Small and strict: the chat surface is the abuse surface, so every
payload is bounded (message length, attachment count, answer count)
before it reaches the graph. Response shapes are the envelope blocks
(``src/agent/blocks.py``); these models cover only what the *client
sends*.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from src.core.config import MAX_CHAT_ATTACHMENTS


class CreateSessionRequest(BaseModel):
    """``POST /chat/sessions`` — start a conversation."""

    # Optional first message: starts the session with a full turn.
    message: str | None = Field(default=None, max_length=4000)
    # L11: the first turn streams like any other when true (default).
    # ``stream=false`` returns the complete envelope as JSON (poll-style
    # clients) — the same contract as send_message.
    stream: bool = True
    # Attachment tickets for the first message (same validation and
    # per-message cap as SendMessageRequest.attachments — a session's
    # opening turn can carry files like any other turn).
    attachments: list[str] = Field(
        default_factory=list,
        max_length=MAX_CHAT_ATTACHMENTS,
        description="Upload ticket ids from POST /chat/uploads",
    )


class SendMessageRequest(BaseModel):
    """``POST /chat/sessions/{id}/messages`` — one user turn.

    ``stream=false`` returns the complete envelope as JSON (poll-style
    clients); ``stream=true`` (the default) answers with SSE.
    """

    message: str = Field(min_length=1, max_length=4000)
    stream: bool = True
    # Structured survey answers (the survey block's resume path): key →
    # answer value, e.g. {"budget_max_egp": 5000000}.
    survey_answers: dict[str, Any] | None = Field(default=None)
    # Attachment descriptors from a prior upload (keys, not raw bytes).
    # The transport cap mirrors the DB constraint and the enforced
    # policy (MAX_CHAT_ATTACHMENTS — one constant, audit M8).
    attachments: list[str] = Field(
        default_factory=list,
        max_length=MAX_CHAT_ATTACHMENTS,
        description="Upload ticket ids from POST /chat/uploads",
    )


class SurveyAnswersRequest(BaseModel):
    """``POST /chat/sessions/{id}/survey`` — resume from a survey block."""

    survey_id: str = Field(max_length=40)
    answers: dict[str, Any] = Field(min_length=1)


__all__ = [
    "CreateSessionRequest",
    "SendMessageRequest",
    "SurveyAnswersRequest",
]
