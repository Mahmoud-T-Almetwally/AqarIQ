"""The vLLM-SR decision client — the System One protocol, natively.

The SR decision system (vLLM Semantic Router, "Decision 3.0" models
like ``vllm-sr/d3-ultra``) is **not** a chat model: it answers *typed
questions* about a *state* in one request, with a calibrated
probability for every option. Speaking to it through an
OpenAI-compatible ``/chat/completions`` wrapper — what this project
did before the rewrite — throws away the protocol's guarantees and
was one of the technical issues motivating the rewrite. This module
speaks the native surface:

``POST {base_url}/v1/systemone`` with:

.. code-block:: json

    {
      "model": "vllm-sr/d3-ultra",
      "state": {"ticket": "…", "history": "…"},
      "questions": {
        "intent":  {"type": "choice", "instructions": "…",
                    "criteria": {"property_search": "…", "chitchat": "…"}},
        "urgent":  {"type": "noul", "instructions": "…"},
        "tone":    {"type": "score", "instructions": "…",
                    "criteria": ["calm", "annoyed", "furious"]}
      }
    }

and answers of the shape ``{id: {type, choice|noul|score,
probabilities, confidence, legend}}`` plus ``usage``. Question types
(reference: docs.vllm.ai "Structured Decisions Models" +
vllm-sr.ai/docs/model-runtime/reference/http-api):

* **choice** — ``criteria`` maps option key → description (2–255
  options on D3); the answer carries the picked key, the full
  probability distribution, and a calibrated confidence.
* **noul** — a yes/no question (``criteria`` may describe
  true/false); the answer's ``noul`` field is the yes-probability.
* **score** — ``criteria`` is an ordered list of level names (2–10);
  the answer's ``score`` is the expected 0-indexed level.

Protocol limits enforced client-side (the request must respect them
before the network is spent):

* **state ≤ 32,000 characters** (state-once D3 request bound; the
  caller sends the last message plus a compact criteria summary,
  never the full history);
* **≤ 64 questions per request** (we use ~6);
* choice 2–255 options, score 2–10 levels.

Error handling per the System One HTTP reference:

* **422** ``invalid_question`` — the response names the offending
  question; the documented behavior is to retry once *without* it,
  which is exactly what this client does (a bad question must never
  sink the whole routing call);
* **429 / 529** ``overloaded`` — honor ``Retry-After`` (the reference
  documents a 1 s default) and retry once, bounded so a chat turn
  never hangs on a busy router;
* **503** ``not_ready`` — honor ``Retry-After`` (5 s documented
  default, bounded to the same cap) and retry once;
* **413** ``request_too_large`` — halve the state and retry once;
* **400 / 404 / 415 / 500 / 504** — raise immediately: these are
  configuration or model-level problems (malformed request, model not
  served, invalid model output, deadline exceeded) no retry can fix.

Callers (the intent router) treat every raise as "fall back to the
heuristic floor" — the decision layer degrades, never blocks the chat.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import httpx2

from src.core.config import Settings
from src.core.exceptions import (
    ConfigurationError,
    LLMError,
    LLMTimeoutError,
)
from src.core.logging import get_logger

if TYPE_CHECKING:  # agent-layer types, imported only for annotations
    from src.agent.llm.telemetry import CallContext, UsageTracker

logger = get_logger(__name__)

# The System One endpoint (native decision surface, not /chat/completions).
_SYSTEMONE_PATH = "/v1/systemone"

# Protocol limits (docs.vllm.ai "Structured Decisions Models" and the
# System One HTTP reference): 64 questions per request on the general
# endpoint; D3 choices 2–255 options; scores 2–10 levels. The 32K
# character state bound is the state-once request budget the router
# deployment enforces (Project-Description §4 Layer 1).
MAX_STATE_CHARS = 32_000
MAX_QUESTIONS = 64
MIN_CHOICE_OPTIONS = 2
MAX_CHOICE_OPTIONS = 255
MIN_SCORE_LEVELS = 2
MAX_SCORE_LEVELS = 10

# Documented Retry-After defaults (System One HTTP reference): 1 s for
# 429/529 "overloaded", 5 s for 503 "not_ready". The cap keeps a chat
# turn from stalling on a busy router — past it the caller's heuristic
# floor answers instead.
_DEFAULT_RETRY_AFTER_429 = 1.0
_DEFAULT_RETRY_AFTER_503 = 5.0
_RETRY_WAIT_CAP_SECONDS = 8.0


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------


def choice_question(
    instructions: str, options: dict[str, str]
) -> dict[str, Any]:
    """A choice question: option key → one-line description.

    ``options`` values describe each option (they are what the model
    scores); a ``None`` description is expressed by omitting the key
    from the criteria map's descriptions — here we require non-empty
    strings and map them directly.
    """
    if not (MIN_CHOICE_OPTIONS <= len(options) <= MAX_CHOICE_OPTIONS):
        raise ValueError(
            f"choice question needs {MIN_CHOICE_OPTIONS}-"
            f"{MAX_CHOICE_OPTIONS} options, got {len(options)}"
        )
    return {"type": "choice", "instructions": instructions, "criteria": options}


def noul_question(
    instructions: str,
    *,
    true_description: str | None = None,
    false_description: str | None = None,
) -> dict[str, Any]:
    """A yes/no question; criteria descriptions are optional."""
    criteria: dict[str, str] = {}
    if true_description:
        criteria["true"] = true_description
    if false_description:
        criteria["false"] = false_description
    question: dict[str, Any] = {"type": "noul", "instructions": instructions}
    if criteria:
        question["criteria"] = criteria
    return question


def score_question(instructions: str, levels: list[str]) -> dict[str, Any]:
    """A score question over ordered levels (worst → best is the
    caller's convention; the answer's ``score`` is 0-indexed)."""
    if not (MIN_SCORE_LEVELS <= len(levels) <= MAX_SCORE_LEVELS):
        raise ValueError(
            f"score question needs {MIN_SCORE_LEVELS}-"
            f"{MAX_SCORE_LEVELS} levels, got {len(levels)}"
        )
    return {"type": "score", "instructions": instructions, "criteria": levels}


# ---------------------------------------------------------------------------
# Responses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecisionAnswer:
    """One question's answer: the pick plus its distribution."""

    question_id: str
    type: str
    # choice: the picked option key; noul: the yes-probability;
    # score: the expected 0-indexed level.
    choice: str | None = None
    noul: float | None = None
    score: float | None = None
    probabilities: dict[str, float] = field(default_factory=dict)
    confidence: float | None = None
    legend: dict[str, str] = field(default_factory=dict)

    @property
    def yes_probability(self) -> float:
        """Noul convenience: the probability the answer is *yes*."""
        if self.noul is not None:
            return self.noul
        return float(self.probabilities.get("yes", 0.0))

    def is_yes(self, threshold: float = 0.5) -> bool:
        return self.yes_probability >= threshold


def _parse_answers(raw: dict[str, Any]) -> dict[str, DecisionAnswer]:
    answers: dict[str, DecisionAnswer] = {}
    for question_id, payload in (raw.get("answers") or {}).items():
        if not isinstance(payload, dict):
            continue
        probabilities = {
            str(key): float(value)
            for key, value in (payload.get("probabilities") or {}).items()
            if isinstance(value, (int, float))
        }
        confidence = payload.get("confidence")
        answers[str(question_id)] = DecisionAnswer(
            question_id=str(question_id),
            type=str(payload.get("type") or ""),
            choice=(
                str(payload["choice"]) if payload.get("choice") is not None else None
            ),
            noul=(
                float(payload["noul"])
                if isinstance(payload.get("noul"), (int, float))
                else None
            ),
            score=(
                float(payload["score"])
                if isinstance(payload.get("score"), (int, float))
                else None
            ),
            probabilities=probabilities,
            confidence=(
                float(confidence)
                if isinstance(confidence, (int, float))
                else None
            ),
            legend={
                str(key): str(value)
                for key, value in (payload.get("legend") or {}).items()
            },
        )
    return answers


@dataclass(frozen=True)
class DecisionResponse:
    """One completed System One decision call."""

    model: str
    answers: dict[str, DecisionAnswer]
    usage: dict[str, int] | None = None
    attempts: int = 1

    def answer(self, question_id: str) -> DecisionAnswer | None:
        return self.answers.get(question_id)

    def choice_of(self, question_id: str, default: str | None = None) -> str | None:
        answer = self.answers.get(question_id)
        if answer is None or answer.choice is None:
            return default
        return answer.choice

    def yes_probability(self, question_id: str) -> float:
        answer = self.answers.get(question_id)
        return answer.yes_probability if answer is not None else 0.0

    def expected_score(self, question_id: str, scale: float = 1.0) -> float:
        """Score answer mapped onto ``[0, scale]``.

        The protocol's ``score`` is the expected 0-indexed level; with
        ``levels`` of size n, ``score / (n - 1) * scale`` lands it on a
        normalized scale (used e.g. for ambiguity 0.0–1.0 over three
        levels).
        """
        answer = self.answers.get(question_id)
        if answer is None or answer.score is None:
            return 0.0
        span = max(1, len(answer.legend) - 1) if answer.legend else 1
        if answer.legend and span <= 1 and answer.score <= 0:
            return 0.0
        return max(0.0, min(scale, answer.score / span * scale))


# ---------------------------------------------------------------------------
# The client
# ---------------------------------------------------------------------------


class SystemOneClient:
    """Async client for one vLLM-SR deployment's System One endpoint."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        default_model: str,
        settings: Settings,
        http_client: httpx2.AsyncClient | None = None,
        tracker: UsageTracker | None = None,
    ) -> None:
        if not base_url or not base_url.startswith(("http://", "https://")):
            raise ConfigurationError(
                "SR base URL is not configured",
                details={"base_url": base_url},
            )
        if not (api_key and api_key.strip()):
            raise ConfigurationError(
                "SR API key is not configured",
                details={"missing": ["SR_API_KEY"]},
            )
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.settings = settings
        self._tracker = tracker
        self._url = f"{self.base_url}{_SYSTEMONE_PATH}"
        self._auth_headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        self._owns_client = http_client is None
        self._client = http_client or httpx2.AsyncClient(
            timeout=httpx2.Timeout(settings.llm_timeout_seconds)
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def decide(
        self,
        state: str | dict[str, Any],
        questions: dict[str, dict[str, Any]],
        *,
        model: str | None = None,
        context: CallContext | None = None,
    ) -> DecisionResponse:
        """Ask one batch of typed questions about one state.

        Args:
            state: the subject of the questions — a string or an object
                whose keys name its parts (the reference form). Objects
                are sent as JSON text; oversized states are truncated
                to the documented bound with a visible marker.
            questions: id → question (built with :func:`choice_question`
                / :func:`noul_question` / :func:`score_question`);
                at most :data:`MAX_QUESTIONS` entries.
            model: override the configured decision model.
        """
        resolved_model = model or self.default_model
        payload_state = _encode_state(state)
        if len(questions) > MAX_QUESTIONS:
            raise ValueError(
                f"System One accepts at most {MAX_QUESTIONS} questions; "
                f"got {len(questions)}"
            )

        payload: dict[str, Any] = {
            "model": resolved_model,
            "state": payload_state,
            "questions": questions,
        }
        attempts = 0
        # One bounded recovery pass per documented recoverable error:
        # 422 (drop the named question), 429/529 (wait, retry),
        # 503 (wait, retry), 413 (halve the state).
        dropped: set[str] = set()

        while True:
            attempts += 1
            try:
                response = await self._client.post(
                    self._url, json=payload, headers=self._auth_headers
                )
            except httpx2.TimeoutException as error:
                self._record_attempt(context, resolved_model, "timeout")
                raise LLMTimeoutError(
                    "SR decision call timed out",
                    details={"provider": "sr", "model": resolved_model},
                ) from error
            except httpx2.HTTPError as error:
                self._record_attempt(context, resolved_model, "error")
                raise LLMError(
                    f"SR decision endpoint unreachable: {error}",
                    details={"provider": "sr", "model": resolved_model},
                ) from error

            if response.status_code == 200:
                return self._parse_success(response, resolved_model, attempts)

            status = response.status_code
            self._record_attempt(context, resolved_model, "error")

            # ── documented recoverable paths (one pass each) ──────────
            if status == 422 and attempts == 1:
                question_id = _named_question(response)
                if question_id and question_id in payload["questions"]:
                    dropped.add(question_id)
                    payload["questions"] = {
                        qid: q
                        for qid, q in payload["questions"].items()
                        if qid != question_id
                    }
                    if not payload["questions"]:
                        raise _sr_error(
                            response, resolved_model,
                            "the only question was rejected as invalid",
                        )
                    logger.warning(
                        "sr.question_dropped",
                        question=question_id,
                        model=resolved_model,
                    )
                    continue
            if status in (429, 529) and attempts == 1:
                wait = _retry_wait(
                    response, _DEFAULT_RETRY_AFTER_429
                )
                logger.warning(
                    "sr.overloaded_wait", status=status, wait_seconds=round(wait, 1)
                )
                await asyncio.sleep(wait)
                continue
            if status == 503 and attempts == 1:
                wait = _retry_wait(
                    response, _DEFAULT_RETRY_AFTER_503
                )
                logger.warning(
                    "sr.not_ready_wait", wait_seconds=round(wait, 1)
                )
                await asyncio.sleep(wait)
                continue
            if status == 413 and attempts == 1:
                payload["state"] = _truncate_state(
                    _state_text(payload["state"]),
                    target=max(2_000, len(_state_text(payload["state"])) // 2),
                )
                logger.warning("sr.state_truncated_for_size")
                continue

            # ── everything else is a hard failure for this call ──────
            reason = _SR_REASONS.get(status, "unexpected_status")
            raise _sr_error(response, resolved_model, reason)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _record_attempt(
        self,
        context: CallContext | None,
        model: str,
        status: str,
        *,
        tokens_in: int = 0,
        tokens_out: int = 0,
    ) -> None:
        if self._tracker is None:
            return
        self._tracker.record_attempt(
            context,
            provider="sr",
            model=model,
            key=None,  # SR is single-key by design (§4 Layer 1)
            status=status,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
        )

    def _parse_success(
        self,
        response: httpx2.Response,
        model: str,
        attempts: int,
    ) -> DecisionResponse:
        try:
            data = response.json()
        except ValueError as error:
            raise LLMError(
                "SR decision endpoint returned a non-JSON body",
                details={"provider": "sr", "model": model},
            ) from error
        if not isinstance(data, dict) or not isinstance(
            data.get("answers"), dict
        ):
            raise LLMError(
                "SR decision response missing answers",
                details={"provider": "sr", "model": model},
            )
        usage = data.get("usage")
        tokens_in = 0
        tokens_out = 0
        if isinstance(usage, dict):
            tokens_in = int(usage.get("input_tokens", 0) or 0)
            tokens_out = int(usage.get("output_tokens", 0) or 0)
        self._record_attempt(
            None, model, "ok", tokens_in=tokens_in, tokens_out=tokens_out
        )
        return DecisionResponse(
            model=str(data.get("model") or model),
            answers=_parse_answers(data),
            usage={
                key: int(value)
                for key, value in (usage or {}).items()
                if isinstance(value, int)
            }
            or None,
            attempts=attempts,
        )


# ---------------------------------------------------------------------------
# Error helpers
# ---------------------------------------------------------------------------

# Status → documented error word (System One HTTP reference).
_SR_REASONS: dict[int, str] = {
    400: "invalid_request",
    404: "model_not_found",
    413: "request_too_large",
    415: "unsupported_media_type",
    422: "unsupported_surface / invalid_question",
    429: "overloaded",
    500: "invalid_model_output",
    503: "not_ready / unavailable",
    504: "systemone_deadline_exceeded",
    529: "overloaded",
}


def _sr_error(
    response: httpx2.Response, model: str, reason: str
) -> LLMError:
    body = _safe_body(response)
    return LLMError(
        f"SR decision call failed: {response.status_code} ({reason})",
        details={
            "provider": "sr",
            "model": model,
            "status": response.status_code,
            "reason": reason,
            **body,
        },
    )


def _safe_body(response: httpx2.Response) -> dict[str, Any]:
    try:
        data = response.json()
    except ValueError:
        return {"body": response.text[:300]}
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            return {
                key: str(value)[:300]
                for key, value in (
                    ("error_code", error.get("code")),
                    ("error_message", error.get("message")),
                    ("error_question", error.get("question")),
                )
                if value is not None
            }
        return {"body": str(data)[:300]}
    return {"body": str(data)[:300]}


def _named_question(response: httpx2.Response) -> str | None:
    """The question a 422 names as invalid (flat field or nested)."""
    try:
        data = response.json()
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    for key in ("question",):
        value = data.get(key)
        if isinstance(value, str):
            return value
    error = data.get("error")
    if isinstance(error, dict):
        value = error.get("question")
        if isinstance(value, str):
            return value
    return None


def _retry_wait(response: httpx2.Response, default: float) -> float:
    """Retry-After seconds (bounded), else the documented default."""
    header = response.headers.get("retry-after")
    if header is not None:
        try:
            return min(_RETRY_WAIT_CAP_SECONDS, max(0.1, float(header)))
        except ValueError:
            pass
    return min(_RETRY_WAIT_CAP_SECONDS, default)


def _encode_state(state: str | dict[str, Any]) -> str | dict[str, Any]:
    """State → the request's form, truncated to the bound.

    Object states pass through as the protocol's object form (keys name
    the parts, the reference's canonical shape); a string state — or an
    object whose encoded size exceeds the state-once bound — is sent as
    text, truncated with a visible marker.
    """
    if isinstance(state, dict):
        text = json.dumps(state, ensure_ascii=False, default=str)
        if len(text) <= MAX_STATE_CHARS:
            return state
        return _truncate_state(text, target=MAX_STATE_CHARS)
    return _truncate_state(str(state), target=MAX_STATE_CHARS)


def _state_text(state: str | dict[str, Any]) -> str:
    """The state's encoded-text length form (for truncation math)."""
    if isinstance(state, dict):
        return json.dumps(state, ensure_ascii=False, default=str)
    return str(state)


def _truncate_state(text: str, *, target: int) -> str:
    if len(text) <= target:
        return text
    marker = "…[state truncated to fit the request bound]"
    return text[: max(0, target - len(marker))] + marker


__all__ = [
    "DecisionAnswer",
    "DecisionResponse",
    "MAX_CHOICE_OPTIONS",
    "MAX_QUESTIONS",
    "MAX_SCORE_LEVELS",
    "MAX_STATE_CHARS",
    "MIN_CHOICE_OPTIONS",
    "MIN_SCORE_LEVELS",
    "SystemOneClient",
    "choice_question",
    "noul_question",
    "score_question",
]
