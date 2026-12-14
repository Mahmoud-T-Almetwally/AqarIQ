"""The agent graph — one message's journey through the loop (§4).

A hand-rolled async state machine with LangGraph's shape and none of
its weight (the free-tier deployment budget has no room for a second
orchestration framework; the graph here is deliberately linear):

.. code-block:: text

    guard ──► intent ──┬─► survey_gen ──────────────┐ (awaiting_criteria)
     (prompt-   (SR     │                            ▼
      guard      decision)│                  [turn ends: survey block]
      models)            ├─► db_search ──────────────┐
                       │ ├─► semantic_search ────────┤
                       │ ├─► data_query ─► chart_gen│
                       │ └─► report_gen (charts+md) ┘
                       │                            ▼
                       │                      synthesis ──► done

The rewrite's loop order, made explicit (the agent-loop spec):

1. **Guard first, always** — every message passes the prompt/safe
   guard models (Groq's ``llama-prompt-guard-2`` pair) before anything
   else; a blocked message answers with the guardrail text and never
   spends another LLM call (§4 guardrail posture).
2. **The decision model** — the SR decision system (vLLM-SR, System
   One) identifies the prompt's intent (chart gen, report gen,
   chatting, …) plus the missing-criteria / injection / ambiguity
   flags, and picks the chart type when a chart is coming.
3. **Task assignment** — the intent routes to an ordered tool plan,
   and every LLM hop behind it runs on its task-assigned chain (the
   decision model for routing, prompt-guard for safety, the
   Flash-Lite pair for chat, the flagship tier for reports, the small
   Groq models for structured side-tasks — :mod:`src.agent.llm.routing`).
4. **Tools execute, synthesis speaks** — tools produce blocks
   (properties carousel, charts, report file); the final
   ``chat_synthesis`` call wraps everything into the conversational
   answer (§4 Layer 4).

Rules encoded here, in one place:

* **Tool budget per message.** At most ``agent_max_tool_calls_per_message``
  executions — the graph is linear today, the cap guards tomorrow's loops.
* **Every tool emits SSE events** (start/end with duration and outcome)
  and every block is emitted the moment it exists, so the frontend
  renders progress and artifacts live rather than waiting for ``done``.
* **Failures degrade, never crash the chat.** A tool error becomes a
  text block explaining what happened and what to try instead; an LLM
  outage in synthesis falls back to a block-only answer (the artifacts
  are still delivered); the state snapshot is saved regardless.
* **Quota gates ride on a hook.** The API layer injects
  ``pre_tool_hook`` — called before each tool with the tool name, it may
  raise :class:`~src.core.exceptions.RateLimitExceededError` (the
  ``report_gen`` generation cap) which the graph converts into a
  conversational "daily limit" block, not a broken stream.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable
from collections.abc import Mapping

from src.agent.blocks import (
    ChartBlock,
    PropertiesBlock,
    ReportBlock,
    SurveyBlock,
    TextBlock,
)
from src.agent.guardrails import (
    BLOCK_RESPONSE_MD,
    BLOCK_RESPONSE_MD_AR,
    Guardrails,
)
from src.agent.intent import IntentResult, IntentRouter
from src.agent.prompts import build_synthesis_messages
from src.agent.state import (
    AgentState,
    PHASE_AWAITING_CRITERIA,
    PHASE_COMPLETE,
    ROLE_ASSISTANT,
    ROLE_USER,
)
from src.agent.tools.base import ToolContext, ToolError, run_tool
from src.agent.tools.survey_gen import apply_survey_answers, detect_language
from src.core.exceptions import LLMError, RateLimitExceededError
from src.core.logging import get_logger

logger = get_logger(__name__)

# Intent → ordered tool plan. Each entry is a tool name; arguments are
# built by the graph from the intent result and state. The chart tools
# follow the data tool (its dataset rides the shared scratch), so the
# chart is built from real queried data, never model-invented numbers.
_TOOL_PLANS: dict[str, tuple[str, ...]] = {
    "property_search": ("db_search",),
    "semantic_search": ("semantic_search",),
    "market_stats": ("data_query", "chart_gen"),
    "generate_chart": ("data_query", "chart_gen"),
    "generate_report": ("report_gen",),
    "survey_response": (),
    "chitchat": (),
}

# Per-tool quotas the API layer owns (core/rate_limit.py): the graph
# consults its ``pre_tool_hook`` before running these tools, so the
# expensive deep-synthesis budget (reports) is spent only within the
# per-user daily cap, and the refusal reads as a chat block.
QUOTA_GATED_TOOLS: dict[str, str] = {"report_gen": "reports"}

# Hook contracts the API layer provides.
PreToolHook = Callable[[str], Awaitable[None]]


@dataclass
class TurnResult:
    """One executed turn: the blocks, the events, the usage facts."""

    blocks: list[dict[str, Any]] = field(default_factory=list)
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    intent: str = "chitchat"
    intent_source: str = "heuristic"
    llm_calls: int = 0
    models_used: list[str] = field(default_factory=list)
    provider: str | None = None
    answered: bool = True


class AgentGraph:
    """The orchestrator: guard → decision → tools → synthesis."""

    def __init__(
        self,
        *,
        intent_router: IntentRouter,
        guardrails: Guardrails,
        on_event: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None,
        pre_tool_hook: PreToolHook | None = None,
        refund_tool_hook: PreToolHook | None = None,
    ) -> None:
        self._router = intent_router
        self._guardrails = guardrails
        self._on_event = on_event
        self._pre_tool_hook = pre_tool_hook
        self._refund_tool_hook = refund_tool_hook

    async def _emit(self, event: str, data: dict[str, Any]) -> None:
        if self._on_event is not None:
            await self._on_event(event, data)

    async def _emit_block(self, block: dict[str, Any]) -> None:
        """Emit one block as a live SSE ``block`` event."""
        await self._emit("block", block)

    # ------------------------------------------------------------------
    # The turn (the agent loop)
    # ------------------------------------------------------------------

    async def run_turn(
        self,
        context: ToolContext,
        state: AgentState,
        user_message: str,
        *,
        intent_hint: str | None = None,
    ) -> TurnResult:
        """Process one user message; mutates ``state`` (criteria,
        history, phase) and returns the turn's blocks and events.

        ``intent_hint`` is the API layer's structural signal when it
        already knows the routing (the structured survey-resume path):
        it short-circuits the decision call, saving one SR request per
        answered survey.
        """
        started = time.monotonic()
        result = TurnResult()
        language = detect_language(user_message)

        # ── 1. Guard: the prompt/safe guard models (loop step 1) ────
        verdict = await self._guardrails.screen_with_classifier(user_message)
        if not verdict.allowed:
            state.push_history(ROLE_USER, user_message)
            # Language-matched refusal (M5): Arabic messages get the
            # Arabic wording — a refusal the user cannot read is a dead
            # end, not a guardrail answer.
            refusal = (
                BLOCK_RESPONSE_MD_AR
                if detect_language(user_message) == "ar"
                else BLOCK_RESPONSE_MD
            )
            block = TextBlock(md=refusal).model_dump()
            state.push_history(ROLE_ASSISTANT, refusal)
            result.blocks = [block]
            await self._emit_block(block)
            return result
        message = verdict.sanitized_message or user_message

        # ── 2. Intent: the decision model (loop step 2) ─────────────
        state.push_history(ROLE_USER, message)
        if intent_hint is not None:
            intent_result = IntentResult(
                intent=intent_hint,
                criteria_updates={},
                source="hint",
            )
        else:
            intent_result = await self._router.classify(
                message,
                state.criteria,
                session_id=state.session_id,
                user_id=context.user_id,
                pending_survey=(
                    state.phase == PHASE_AWAITING_CRITERIA and bool(state.pending_survey)
                ),
            )
        result.intent_source = intent_result.source
        state.intent_confidence = 1.0 - intent_result.ambiguity

        # Survey answers resume the state machine (§4). Both entry
        # paths land here: the free-text path with intent survey_response
        # (heuristic/model routed), and the structured endpoint whose
        # intent_hint already names the destination (property_search /
        # chitchat) — in that case the API has applied the answers to
        # the criteria and the resume block only clears the survey state.
        is_survey_resume = (
            state.phase == PHASE_AWAITING_CRITERIA and state.pending_survey
        )
        if is_survey_resume and intent_result.intent == "survey_response":
            updates = apply_survey_answers(
                state, _survey_answer_payload(message, state)
            )
            if updates:
                intent_result.criteria_updates.update(updates)
            # Answering the survey implies the user wants the search.
            intent_result.intent = (
                "property_search"
                if state.criteria.is_minimally_searchable()
                else "chitchat"
            )
        if is_survey_resume:
            # Idempotent re-merge (the structured endpoint already
            # folded its answers in): scalar overwrites are stable and
            # list unions converge, so applying twice is a no-op.
            state.phase = PHASE_COMPLETE
            state.pending_survey = None

        state.criteria.merge(intent_result.criteria_updates or {})
        # The routing decision is final now (the resume block above may
        # have rewritten it from survey_response to property_search).
        result.intent = intent_result.intent
        state.intent = intent_result.intent

        # ── 3. Task assignment: intent → tool plan (loop step 3) ────
        blocks: list[dict[str, Any]] = []
        tool_outputs: list[dict[str, Any]] = []
        plan = _TOOL_PLANS.get(intent_result.intent, ())

        # Missing criteria → survey instead of a wild search (§4).
        # Covers both the decision model's explicit flag and the
        # heuristic path (which routes on keywords before slots are
        # extracted).
        if intent_result.intent == "property_search" and (
            intent_result.missing_criteria
            or not state.criteria.is_minimally_searchable()
        ):
            plan = ("survey_gen",)

        budget = int(
            getattr(context.settings, "agent_max_tool_calls_per_message", 4)
        )
        for tool_name in plan[:budget]:
            # The quota gate (reports): a refusal is a block, not an
            # exception — the chat continues below it.
            if self._pre_tool_hook is not None and (
                tool_name in QUOTA_GATED_TOOLS
            ):
                try:
                    await self._pre_tool_hook(tool_name)
                except RateLimitExceededError as error:
                    await self._emit(
                        "tool_start", {"tool": tool_name}
                    )
                    await self._emit(
                        "tool_end",
                        {"tool": tool_name, "status": "quota_exceeded", "ms": 0},
                    )
                    limit_block = TextBlock(
                        md=_quota_refusal_text(
                            tool_name, error, language=language
                        )
                    ).model_dump()
                    blocks.append(limit_block)
                    await self._emit_block(limit_block)
                    result.tool_events.append(
                        {
                            "tool": tool_name,
                            "status": "quota_exceeded",
                            "ms": 0,
                        }
                    )
                    continue

            event = await self._run_one_tool(
                context, state, tool_name, message, intent_result,
                language=language,
            )
            if event is None:
                continue
            # A quota-gated tool that failed outright refunds its unit
            # (L12): the gate charged before the run; a hard failure
            # means the user paid for nothing.
            if (
                event["data"].get("status") == "error"
                and self._refund_tool_hook is not None
                and tool_name in QUOTA_GATED_TOOLS
            ):
                await self._refund_tool_hook(tool_name)
            result.tool_events.append(event["data"])
            tool_outputs.append(event["tool_output"])
            result.llm_calls += event["llm_calls"]
            # Live block events: each artifact streams the moment it
            # exists (the frontend renders progressively; `done` carries
            # the canonical order).
            for block in event["blocks"]:
                blocks.append(block)
                await self._emit_block(block)
            if event.get("model"):
                result.models_used.append(event["model"])
                result.provider = event.get("provider")

        # ── 4. Survey turn: set the phase and finish early ─────────
        survey_block = next(
            (b for b in blocks if b.get("type") == "survey"), None
        )
        if survey_block is not None:
            state.phase = PHASE_AWAITING_CRITERIA
            state.pending_survey = survey_block
            state.remember_artifact(survey_block)
            text = _survey_lead_in(message)
            text_block = TextBlock(md=text).model_dump()
            blocks.insert(0, text_block)
            await self._emit("block", text_block)
            state.push_history(ROLE_ASSISTANT, text)
            result.blocks = blocks
            return result

        # ── 5. Synthesis (§4 Layer 4) ─────────────────────────────
        synthesis_md, llm_calls, model, provider = await self._synthesize(
            context, state, message, tool_outputs
        )
        result.llm_calls += llm_calls
        if model:
            result.models_used.append(model)
            result.provider = provider
        if synthesis_md:
            blocks.insert(0, TextBlock(md=synthesis_md).model_dump())
            state.push_history(ROLE_ASSISTANT, synthesis_md)
        else:
            # LLM unavailable: the artifacts speak for themselves.
            fallback = _artifacts_fallback_text(blocks, language=language)
            blocks.insert(0, TextBlock(md=fallback).model_dump())
            state.push_history(ROLE_ASSISTANT, fallback)

        for block in blocks:
            if block.get("type") != "text":
                state.remember_artifact(block)

        result.blocks = blocks
        result.answered = True
        logger.info(
            "agent.turn_complete",
            intent=result.intent,
            blocks=len(blocks),
            tools=len(result.tool_events),
            ms=int((time.monotonic() - started) * 1000),
        )
        return result

    # ------------------------------------------------------------------
    # Tool execution (uniform events + error wrapping)
    # ------------------------------------------------------------------

    async def _run_one_tool(
        self,
        context: ToolContext,
        state: AgentState,
        tool_name: str,
        message: str,
        intent: IntentResult,
        *,
        language: str = "en",
    ) -> dict[str, Any] | None:
        """Run one tool; returns the SSE event + its blocks + outputs,
        or ``None`` when the tool failed (failure block already built)."""
        await self._emit(
            "tool_start", {"tool": tool_name}
        )
        started = time.monotonic()
        arguments = self._tool_arguments(tool_name, message, intent)
        try:
            output = await run_tool(tool_name, context, state, arguments)
        except ToolError as error:
            logger.warning(
                "agent.tool_failed", tool=tool_name, error=str(error)
            )
            block = TextBlock(
                md=(
                    f"That request hit a snag ({error}). "
                    "Try rephrasing or widening the criteria."
                )
            ).model_dump()
            await self._emit(
                "tool_end",
                {
                    "tool": tool_name,
                    "status": "error",
                    "ms": int((time.monotonic() - started) * 1000),
                },
            )
            await self._emit_block(block)
            return {
                "data": {
                    "tool": tool_name,
                    "status": "error",
                    "ms": int((time.monotonic() - started) * 1000),
                },
                "blocks": [block],
                "tool_output": {"tool": tool_name, "result": None},
                "llm_calls": 0,
                "model": None,
                "provider": None,
            }
        except LLMError as error:
            # LLM-backed tool (report_gen without a pool, all models
            # spent): degrade to an explanatory block, keep the chat —
            # the same posture as ToolError (§5 degradation table: the
            # user hears what failed and what still works, never
            # silence).
            logger.warning(
                "agent.tool_llm_failed", tool=tool_name, code=error.code
            )
            block = TextBlock(
                md=_llm_tool_failure_text(tool_name, language=language)
            ).model_dump()
            await self._emit(
                "tool_end",
                {
                    "tool": tool_name,
                    "status": "error",
                    "ms": int((time.monotonic() - started) * 1000),
                },
            )
            await self._emit_block(block)
            return {
                "data": {
                    "tool": tool_name,
                    "status": "error",
                    "ms": int((time.monotonic() - started) * 1000),
                },
                "blocks": [block],
                "tool_output": {"tool": tool_name, "result": None},
                "llm_calls": 0,
                "model": None,
                "provider": None,
            }

        ms = int((time.monotonic() - started) * 1000)
        blocks = _blocks_from_tool_output(tool_name, output)
        # Report generation counts as one LLM call (deep_synthesis) —
        # the tool's response carried the model that wrote it.
        llm_calls = 1 if tool_name == "report_gen" else 0
        model = output.get("model") if tool_name == "report_gen" else None
        provider = output.get("provider") if tool_name == "report_gen" else None
        await self._emit(
            "tool_end", {"tool": tool_name, "status": "ok", "ms": ms}
        )
        return {
            "data": {"tool": tool_name, "status": "ok", "ms": ms},
            "blocks": blocks,
            "tool_output": {"tool": tool_name, "result": _strip_heavy(output)},
            "llm_calls": llm_calls,
            "model": model,
            "provider": provider,
        }

    def _tool_arguments(
        self, tool_name: str, message: str, intent: IntentResult
    ) -> dict[str, Any]:
        """Per-tool arguments from the intent decision + message.

        The chart tool receives the decision model's chart-type pick
        plus its data query (graph spec: "a data query + a config");
        the report tool receives the message; the search tools receive
        the message for logging/summarization.
        """
        if tool_name == "chart_gen":
            arguments: dict[str, Any] = {"message": message}
            if intent.chart_type:
                arguments["chart_type"] = intent.chart_type
                arguments["config"] = {"type": intent.chart_type}
            arguments["data_query"] = {"metric": "avg_price_per_m2"}
            if intent.chart_type == "scatter":
                arguments["data_query"] = {"metric": "price_vs_size"}
            return arguments
        if tool_name == "report_gen":
            return {"message": message}
        return {"message": message}

    # ------------------------------------------------------------------
    # Synthesis
    # ------------------------------------------------------------------

    async def _synthesize(
        self,
        context: ToolContext,
        state: AgentState,
        message: str,
        tool_outputs: list[dict[str, Any]],
    ) -> tuple[str, int, str | None, str | None]:
        """The Layer-4 conversational wrap. Returns (markdown, llm_calls,
        model, provider). Empty markdown means "synthesis unavailable" —
        the caller falls back to artifacts-only text."""
        if context.pool is None:
            return "", 0, None, None
        history = [
            {"role": m.role, "content": m.content}
            for m in state.history[:-1]  # the current message rides below
        ][-6:]
        try:
            response = await context.pool.chat(
                build_synthesis_messages(history, tool_outputs, message),
                task="chat_synthesis",
                temperature=0.4,
                max_tokens=800,
                session_id=context.session_id,
                user_id=context.user_id,
                device_id=context.device_id,
            )
        except LLMError as error:
            logger.warning(
                "agent.synthesis_failed", error_code=error.code
            )
            return "", 0, None, None
        return (response.content or "").strip(), 1, response.model, response.provider


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------


def _survey_answer_payload(
    message: str, state: AgentState
) -> dict[str, Any]:
    """Best-effort parse of a survey answer message.

    Two shapes arrive here: a JSON object (the structured endpoint's
    serialized answers, and the free-text path when a client POSTs the
    survey payload as a plain message) or natural language
    ("الميزانية ٣ مليون"), which the intent extractor slot-fills. Both
    funnel through the same sanitizer the model path uses.
    """
    import json as _json

    from src.agent.intent import _sanitize_model_criteria, extract_criteria_heuristic

    stripped = message.strip()
    if stripped.startswith("{"):
        try:
            data = _json.loads(stripped)
        except ValueError:
            data = None
        if isinstance(data, dict):
            # The structured endpoint nests under "answers"; a raw
            # answers dict is accepted too.
            answers = data.get("answers")
            if isinstance(answers, dict):
                return _sanitize_model_criteria(answers)
            return _sanitize_model_criteria(data)
    return _sanitize_model_criteria(extract_criteria_heuristic(message))


def _survey_lead_in(message: str) -> str:
    """Language-matched intro before a survey block (§4: the survey is
    the *polite* path — it should read natively, not in translation)."""
    if detect_language(message) == "ar":
        return "عشان أجهّز لك أفضل النتائج، محتاج أعرف منك شوية تفاصيل سريعة:"
    return "I'd like to narrow this down before searching — a few quick questions:"


def _quota_refusal_text(
    tool_name: str, error: RateLimitExceededError, *, language: str = "en"
) -> str:
    """Conversational wording for a per-user quota refusal (§5),
    in the user's language (M5)."""
    limit = error.details.get("limit")
    if tool_name == "report_gen":
        if language == "ar":
            return (
                f"وصلت للحد اليومي لتوليد التقارير ({limit} في اليوم)"
                if limit
                else "وصلت للحد اليومي لتوليد التقارير"
            ) + " — باقي النتائج شغالة زي الفل. جرّب بكرة، أو اطلب جراف أو بحث في الأثناء."
        return (
            "You've reached your daily report-generation limit"
            f" ({limit} per day)" if limit else
            "You've reached your daily report-generation limit"
        ) + (
            ". Your other results are unaffected — try again tomorrow, or "
            "ask for a chart or a search in the meantime."
        )
    if language == "ar":
        return "وصلت للحد اليومي للخدمة دي. جرّب تاني بكرة."
    return "You've reached the daily limit for this action. Try again tomorrow."


def _llm_tool_failure_text(tool_name: str, *, language: str = "en") -> str:
    """User-visible wording when an LLM-backed tool fails outright
    (no pool configured, or every model in its chain spent) — §5."""
    if language == "ar":
        if tool_name == "report_gen":
            return (
                "مقدرتش أجهّز التقرير دلوقتي — خدمة التحليل مش متاحة "
                "مؤقتًا. البحث والجرافات شغالين، جرّب التقرير بعد شوية."
            )
        return (
            "الطلب ده محتاج خدمة التحليل، وهي مش متاحة مؤقتًا. جرّب بعد "
            "شوية — البحث والجرافات شغالين."
        )
    if tool_name == "report_gen":
        return (
            "I couldn't generate the report right now — the analysis "
            "service is temporarily unavailable. Search and market "
            "charts still work; try the report again in a little while."
        )
    return (
        "That request needs the analysis service, which is temporarily "
        "unavailable. Try again shortly — search and charts still work."
    )


def _artifacts_fallback_text(
    blocks: list[dict[str, Any]], *, language: str = "en"
) -> str:
    """Textual lead-in when synthesis is unavailable but artifacts
    exist — in the user's language (M5)."""
    kinds = [b.get("type") for b in blocks]
    if language == "ar":
        if "properties" in kinds:
            return "دي النتائج اللي لقيتها — الوحدات المطابقة تحت."
        if "chart" in kinds:
            return "ده جراف اتجاهات السوق."
        if "report" in kinds:
            return "تقرير السوق جاهز تحت."
        return "دي النتائج."
    if "properties" in kinds:
        return "Here's what I found — the matching properties are below."
    if "chart" in kinds:
        return "Here's the market trend chart."
    if "report" in kinds:
        return "Your market report is ready below."
    return "Here's what I found."


def _blocks_from_tool_output(
    tool_name: str, output: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Tool result dict → envelope blocks (the §5 shapes)."""
    blocks: list[dict[str, Any]] = []
    if tool_name == "db_search":
        items = output.get("items") or []
        block = PropertiesBlock(
            title=None,
            items=items,  # type: ignore[arg-type]
            total=int(output.get("total") or 0),
            query=output.get("query") or {},
        )
        blocks.append(block.model_dump())
    elif tool_name == "semantic_search":
        items = output.get("items") or []
        block = PropertiesBlock(
            title=f"Semantic matches for “{output.get('query', '')}”",
            items=items,  # type: ignore[arg-type]
            total=int(output.get("total") or 0),
            query={"q": output.get("query") or ""},
        )
        blocks.append(block.model_dump())
    elif tool_name == "chart_gen":
        if not output.get("empty"):
            blocks.append(
                ChartBlock(
                    title=output.get("title"),
                    config=output.get("config") or {},
                ).model_dump()
            )
    elif tool_name == "report_gen":
        # The report's embedded charts also stream as live chart blocks
        # (interactive in-app), while the .md file keeps its fenced
        # copies (report spec: chart generation *within the file*).
        for chart in output.get("charts") or []:
            config = chart.get("config") or {}
            if config:
                blocks.append(
                    ChartBlock(
                        title=chart.get("title"),
                        config=config,
                    ).model_dump()
                )
        report_id = output.get("report_id")
        blocks.append(
            ReportBlock(
                report_id=str(report_id) if report_id is not None else None,
                title=output.get("title"),
                md=output.get("md") or "",
                pdf_url=None,
            ).model_dump()
        )
    elif tool_name == "survey_gen":
        survey = output.get("survey") or {}
        blocks.append(SurveyBlock.model_validate(survey).model_dump())
    elif tool_name in ("stats_search", "data_query"):
        # Data rides inside charts/reports/synthesis; the block is the
        # chart, not a table.
        pass
    return blocks


def _strip_heavy(output: Mapping[str, Any]) -> Mapping[str, Any]:
    """Drop oversized members before synthesis compaction (full series
    stay in the block payloads; the model gets the compact summary)."""
    if not isinstance(output, dict):
        return output
    stripped = dict(output)
    stripped.pop("series", None)
    stripped.pop("dataset", None)
    stripped.pop("charts", None)
    return stripped


__all__ = ["AgentGraph", "QUOTA_GATED_TOOLS", "TurnResult"]
