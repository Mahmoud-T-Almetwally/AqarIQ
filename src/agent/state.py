"""Agent state — the conversation graph's single state object (§4 Layer 2).

The design mirrors LangGraph's state semantics without importing it:
one serializable dataclass, nodes return partial updates, and the API
layer persists the whole state as the ``chat_sessions.state`` JSONB
snapshot (migration 0003's stated purpose: "the graph can resume
mid-conversation across process restarts — the ``awaiting_criteria``
state machine").

Three rule families keep the state small and JSON-safe:

* **Bounded history.** The rolling window carries at most
  ``chat_history_max_messages`` turns; everything older is dropped from
  the state (the full transcript stays in ``chat_messages`` for the
  history endpoint). The state is the *working set*, not the archive.
* **Blocks are payloads, not blobs.** Tool outputs are stored as
  versioned envelope blocks (§5) — the same Pydantic models the SSE
  stream emits — so a resumed session can replay its last artifacts to
  a refreshed browser without re-running tools.
* **Criteria accumulate.** Slot values from intent extraction, survey
  answers and explicit messages all merge into ``criteria``, the one
  dict the db_search tool projects onto
  :class:`~src.db.search.PropertySearchFilters`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from pydantic import BaseModel, Field

# Roles stored in state history (chat_messages.role has the same values).
ROLE_USER = "user"
ROLE_ASSISTANT = "assistant"

# The graph's named phases — the values persisted in the state snapshot
# so a resumed session knows where the conversation stood.
PHASE_AWAITING_CRITERIA = "awaiting_criteria"
PHASE_COMPLETE = "complete"


class HistoryMessage(BaseModel):
    """One turn in the bounded working history."""

    role: str
    content: str = Field(max_length=8000)
    # Monotonic turn number; the API layer assigns from chat_messages.
    seq: int = 0


class Criteria(BaseModel):
    """Accumulated search criteria (slot-filling state).

    Values are the *structured* projection of what the user said across
    messages and surveys — budget, location words, type, rooms — kept
    loosely typed here; ``db_search`` maps them onto the validated
    filter contract and drops what does not validate.
    """

    model_config = {"extra": "allow"}  # long-tail slots without model churn

    budget_min_egp: int | None = None
    budget_max_egp: int | None = None
    property_types: list[str] = Field(default_factory=list)
    bedrooms_min: int | None = None
    bedrooms_max: int | None = None
    compounds: list[str] = Field(default_factory=list)
    cities: list[str] = Field(default_factory=lambda: list[str]())
    governorates: list[str] = Field(default_factory=list)
    resale: bool | None = None
    payment_scheme: list[str] = Field(default_factory=lambda: list[str]())

    def is_minimally_searchable(self) -> bool:
        """True when a db_search run would not be a full-table scan.

        The bar is deliberately low: one meaningful facet. Every field
        is nullable because users describe homes messily ("شيء هادي
        للعرايس") and the survey exists precisely for the messages that
        cannot cross this bar.
        """
        return bool(
            self.budget_max_egp
            or self.budget_min_egp
            or self.property_types
            or self.compounds
            or self.cities
            or self.governorates
            or self.bedrooms_min
            or self.bedrooms_max
            or self.resale is not None
            or self.payment_scheme
        )

    def coverage_fields(self) -> list[str]:
        """Which slots are set — the survey skips already-known ones."""
        base = self.model_dump(exclude_defaults=True)
        return sorted(k for k, v in base.items() if v not in (None, [], ()))

    def merge(self, updates: dict[str, Any]) -> None:
        """Slot-fill merge: lists union, scalars overwrite on new values.

        Survey answers and re-statements are additive by design — "في
        القاهرة الجديدة" after "ميزانية ٥ مليون" should narrow, not
        reset. A caller clears a slot by passing ``None`` explicitly
        through ``model_copy(update=...)`` semantics instead.
        """
        data = self.__dict__
        for key, value in updates.items():
            if key not in data and key not in self.model_fields:
                continue  # unknown slot: extra fields land via extra="allow"
            existing = data.get(key)
            if isinstance(existing, list) and isinstance(value, list):
                merged = list(existing)
                for item in value:
                    if item not in merged:
                        merged.append(item)
                data[key] = merged
            elif value is not None or key not in data:
                data[key] = value
            else:
                data[key] = value


@dataclass
class AgentState:
    """Everything the graph needs to route one message."""

    session_id: str
    history: list[HistoryMessage] = field(default_factory=list)
    criteria: Criteria = field(default_factory=Criteria)
    # Phase marker for resume: awaiting_criteria (survey pending) or
    # complete (normal conversational ground).
    phase: str = PHASE_COMPLETE
    # The pending survey's questions, replayed to refreshed clients and
    # matched against incoming answers.
    pending_survey: dict[str, Any] | None = None
    # Artifacts (charts/reports/property carousels) of the last turns,
    # bounded so a long chat cannot grow the snapshot unboundedly.
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    # Turn counter for stable history sequencing.
    seq: int = 0

    # Per-message scratch (never persisted): filled by nodes, consumed
    # by synthesis and the SSE layer.
    intent: str | None = None
    intent_confidence: float = 0.0
    tool_events: list[dict[str, Any]] = field(default_factory=list)

    def advance_seq(self) -> int:
        self.seq += 1
        return self.seq

    def push_history(self, role: str, content: str) -> HistoryMessage:
        """Append one turn, applying the rolling-window bound."""
        message = HistoryMessage(role=role, content=content[:8000], seq=self.seq)
        self.history.append(message)
        if len(self.history) > self._max_history():
            self.history = self.history[-self._max_history() :]
        return message

    @staticmethod
    def _max_history() -> int:
        # Imported lazily: config imports nothing from the agent layer,
        # but keeping the dependency direction explicit avoids cycles.
        from src.core.config import get_settings

        return get_settings().chat_history_max_messages

    def remember_artifact(self, block: dict[str, Any]) -> None:
        """Keep the newest artifact blocks for replay (bounded)."""
        self.artifacts.append(block)
        self.artifacts = self.artifacts[-6:]

    # ------------------------------------------------------------------
    # Snapshotting (chat_sessions.state JSONB)
    # ------------------------------------------------------------------

    def to_snapshot(self) -> dict[str, Any]:
        """JSON-safe state snapshot (drop per-message scratch)."""
        return {
            "version": 1,
            "session_id": self.session_id,
            "history": [m.model_dump() for m in self.history],
            "criteria": self.criteria.model_dump(),
            "phase": self.phase,
            "pending_survey": self.pending_survey,
            "artifacts": list(self.artifacts),
            "seq": self.seq,
        }

    @classmethod
    def from_snapshot(
        cls, session_id: str, snapshot: dict[str, Any] | None
    ) -> AgentState:
        """Rebuild state from a stored snapshot (tolerant of old/new shapes).

        Unknown keys are ignored and missing ones default — a state
        written by an older deploy must never brick a session.
        """
        if not snapshot:
            return cls(session_id=session_id)
        history = [
            HistoryMessage.model_validate(m)
            for m in snapshot.get("history", [])
            if isinstance(m, dict)
        ]
        criteria_raw = snapshot.get("criteria") or {}
        criteria = (
            Criteria.model_validate(criteria_raw)
            if isinstance(criteria_raw, dict)
            else Criteria()
        )
        return cls(
            session_id=session_id,
            history=history,
            criteria=criteria,
            phase=snapshot.get("phase") or PHASE_COMPLETE,
            pending_survey=snapshot.get("pending_survey"),
            artifacts=[
                a for a in snapshot.get("artifacts", []) if isinstance(a, dict)
            ],
            seq=int(snapshot.get("seq") or 0),
        )

    def as_dict(self) -> dict[str, Any]:
        """Full debug/test view (includes scratch)."""
        payload = asdict(self)
        payload["criteria"] = self.criteria.model_dump()
        return payload


__all__ = [
    "AgentState",
    "Criteria",
    "HistoryMessage",
    "PHASE_AWAITING_CRITERIA",
    "PHASE_COMPLETE",
    "ROLE_ASSISTANT",
    "ROLE_USER",
]
