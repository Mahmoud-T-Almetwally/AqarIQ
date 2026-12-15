"""Agent response envelope — the versioned block protocol (§5).

One message from the agent is a list of typed blocks. The SSE stream
emits each block as its own event (so a property carousel or a chart
renders the moment it is ready, not after the whole answer), and the
final ``done`` event carries the complete envelope for persistence and
for non-streaming clients.

Block types:

* ``text``     — a markdown paragraph (the conversational answer).
* ``properties`` — a carousel: a page of property cards + the total and
  the filter-set link, so the frontend can offer "show all 1,234".
* ``chart``    — a Chart.js JSON config; the frontend renders it
  natively, the server never rasterizes (§6 decision table).
* ``survey``   — interactive criteria-gathering UI (§4 survey tool).
* ``report``   — a generated market report: markdown + download link.

Money stays an exact string everywhere (the read API's rule, §5): the
properties blocks reuse the read-path card shapes verbatim so the
frontend renders one card component for both.

The envelope's ``usage`` block closes the loop with the LLM tiering
story (Agent-LLM.md): which model actually answered, how long the turn
took, and what quota the user has left.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

ENVELOPE_VERSION = 1


class TextBlock(BaseModel):
    """A markdown paragraph of the assistant's answer."""

    type: str = "text"
    md: str = Field(min_length=0, max_length=16000)


class PropertyCard(BaseModel):
    """One carousel card — the read API's card shape, reused verbatim."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    property_type: str
    title: str | None = None
    size_m2: str | None = None
    bedrooms: int | None = None
    bathrooms: int | None = None
    price_egp: str | None = None
    price_per_m2: str | None = None
    image_urls: list[str] = Field(default_factory=list)
    amenities: list[str] = Field(default_factory=list)
    compound: str | None = None
    city: str | None = None
    governorate: str | None = None
    listing_count: int = 0
    href: str | None = Field(
        default=None, description="Read-API detail URL for click-through."
    )


class PropertiesBlock(BaseModel):
    """A search-results carousel: one page of cards + the total match
    count and a link to the full filtered listing page."""

    type: str = "properties"
    title: str | None = None
    items: list[PropertyCard] = Field(default_factory=list, max_length=50)
    total: int = 0
    # Query-string form of the active filter set (ready for
    # GET /api/v1/properties?… — the "see all results" click-through).
    query: dict[str, Any] = Field(default_factory=dict)


class ChartBlock(BaseModel):
    """A Chart.js configuration (§4 chart tool): the frontend owns
    rendering; this block is pure JSON data, never an image."""

    type: str = "chart"
    lib: str = "chartjs"
    title: str | None = None
    config: dict[str, Any]


class SurveyQuestion(BaseModel):
    """One interactive survey question (§4 survey tool).

    ``kind`` selects the frontend widget; ``key`` is the criteria slot
    the answer fills; options/step/min/max are widget parameters.
    ``kind="multi"`` is the multi-select question: several options may
    be picked at once and the answer arrives as a list (e.g. narrowing
    the search to locations X, Y and Z). ``kind="text"`` is the
    free-form notes field the questionnaire always ends with — the
    course-correction channel.
    """

    key: str
    kind: str = Field(description="slider | select | multi | boolean | text")
    label: str
    options: list[str] = Field(default_factory=list)
    min_value: int | None = None
    max_value: int | None = None
    step: int | None = None
    unit: str | None = Field(
        default=None, description="Display unit (EGP, m², …)."
    )
    optional: bool = False
    # Free-text questions (kind="text"): the input's placeholder /
    # pre-fill — the session's standing notes, so the field reminds the
    # user what they already said.
    placeholder: str | None = Field(default=None, max_length=200)


class SurveyBlock(BaseModel):
    """Interactive criteria survey (§4): renders as a form; answers POST
    back and the graph resumes from ``awaiting_criteria``."""

    type: str = "survey"
    id: str = Field(description="Survey id; the resume call echoes it.")
    prompt: str
    questions: list[SurveyQuestion] = Field(min_length=1, max_length=6)


class CompletedSurveyBlock(BaseModel):
    """The record of an answered survey (Addition 3).

    Answers go straight to the model — never displayed as a chat user
    message. Instead this compact block lands in the chat stack on the
    *user* message row: a "completed survey" chip the user can click
    to expand the choices they made; the chat continues below it.
    """

    type: str = "completed_survey"
    survey_id: str = Field(description="The answered survey's id.")
    kind: str = Field(
        default="criteria",
        description="criteria | report — which state machine answered.",
    )
    prompt: str = Field(
        default="", description="The survey's prompt line (header copy)."
    )
    # {question key → answer value} — the raw, as-answered payload.
    answers: dict[str, Any] = Field(default_factory=dict)


class ReportBlock(BaseModel):
    """A generated market report: markdown now, PDF later (§4)."""

    type: str = "report"
    report_id: str | None = None
    title: str | None = None
    md: str = Field(min_length=0, max_length=60000)
    pdf_url: str | None = Field(
        default=None, description="Download link (Phase 5: WeasyPrint)."
    )


class UsageBlock(BaseModel):
    """What served the answer, and what the caller has left."""

    model: str | None = None
    provider: str | None = None
    ms: int = 0
    blocks: int = 0
    tool_calls: int = 0
    # LLM calls this turn spent (across tasks) — the honest cost signal.
    llm_calls: int = 0


class ChatEnvelope(BaseModel):
    """The complete turn response (§5): the ``done`` event's payload."""

    version: int = ENVELOPE_VERSION
    session_id: str
    message_id: int | None = None
    blocks: list[
        TextBlock
        | PropertiesBlock
        | ChartBlock
        | SurveyBlock
        | CompletedSurveyBlock
        | ReportBlock
    ] = Field(default_factory=list)
    usage: UsageBlock = Field(default_factory=UsageBlock)
    created_at: datetime | None = None


# ---------------------------------------------------------------------------
# SSE event frame helpers
# ---------------------------------------------------------------------------

# Event names on the wire. The frontend dispatches on these; they are
# part of the public contract and never renamed, only extended.
EVENT_MESSAGE_START = "message_start"
EVENT_TOOL_START = "tool_start"
EVENT_TOOL_END = "tool_end"
EVENT_BLOCK = "block"
EVENT_TEXT_DELTA = "text_delta"
EVENT_DONE = "done"
EVENT_ERROR = "error"


def sse_frame(event: str, data: Any) -> str:
    """One SSE frame: ``event: <name>\\ndata: <json>\\n\\n``.

    JSON on one line (``separators`` without spaces) — SSE forbids
    newlines inside ``data:`` fields, so multi-line payloads must ride
    as a single compact line; the frontend ``JSON.parse`` es it.
    Pydantic's jsonable encoder handles datetime/UUID payloads (the
    session frame carries ``created_at``/``last_active_at``).
    """
    import json

    from pydantic import TypeAdapter

    payload = json.dumps(
        TypeAdapter(type(data)).dump_python(data, mode="json"),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return f"event: {event}\ndata: {payload}\n\n"


__all__ = [
    "ChatEnvelope",
    "ChartBlock",
    "CompletedSurveyBlock",
    "ENVELOPE_VERSION",
    "EVENT_BLOCK",
    "EVENT_DONE",
    "EVENT_ERROR",
    "EVENT_MESSAGE_START",
    "EVENT_TEXT_DELTA",
    "EVENT_TOOL_END",
    "EVENT_TOOL_START",
    "PropertiesBlock",
    "PropertyCard",
    "ReportBlock",
    "SurveyBlock",
    "SurveyQuestion",
    "TextBlock",
    "UsageBlock",
    "sse_frame",
]
