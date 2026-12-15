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
                       │ ├─► chart phase ────────────┤   plan → validate →
                       │ │    (N × chart_gen)        │   repair → execute
                       │ └─► report_gen (multi-turn) ┘
                       │      questionnaire ─────────┐ (awaiting_report_input)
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

**The error-feedback loop (the tool-call spec).** Chart calls are
model-authored JSON (``{x, y, type, filters}``), so misuse is a *data*
problem, not a crash: an invalid call's errors are sent back to the
model to fix (:meth:`AgentGraph._repair_chart_call`, at most
``agent_tool_repair_max_attempts`` rounds — the retry limit that rules
out infinite loops), and when the budget is spent a best-effort floor
substitutes defaults so the user still gets a chart. **The client
never sees a validation error**: failed calls are skipped silently and
only the synthesized, conversational answer mentions what could not
be built. The same rule holds for tool failures generally — the raw
error text is logged server-side, never shipped as a block.

**Charts are multi-call** (the multi-chart request): the planning hop
may propose up to ``agent_max_charts_per_message`` calls, and each is
validated/repaired/executed through its own
:meth:`~src.agent.tools.chart_gen.chart_gen` run — one chart block per
successful call.

**Reports are multi-turn** (the report tool spec): the first
``report_gen`` leg is always a *questionnaire* (the model picks the
filter columns; the values are produced programmatically from the
database) parked in the state as ``awaiting_report_input``; the answers
resume the graph into the generate leg (stats search + charts happen
intrinsically within the tool), and later report requests edit/
regenerate directly.

Rules encoded here, in one place:

* **Tool budget per message.** At most ``agent_max_tool_calls_per_message``
  executions — the graph is linear today, the cap guards tomorrow's loops.
* **Every tool emits SSE events** (start/end with duration and outcome)
  and every block is emitted the moment it exists, so the frontend
  renders progress and artifacts live rather than waiting for ``done``.
* **Failures degrade, never crash the chat.** A tool error becomes a
  polite text block (never the raw error); an LLM outage in synthesis
  falls back to a block-only answer (the artifacts are still
  delivered); the state snapshot is saved regardless.
* **Quota gates ride on a hook.** The API layer injects
  ``pre_tool_hook`` — called before each quota-gated tool, it may
  raise :class:`~src.core.exceptions.RateLimitExceededError` (the
  ``report_gen`` generation cap) which the graph converts into a
  conversational "daily limit" block, not a broken stream. Only the
  report tool's *generate* leg is gated — the questionnaire leg spends
  no report budget.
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
from src.agent.prompts import (
    build_chart_planning_messages,
    build_chart_repair_messages,
    build_synthesis_messages,
)
from src.agent.state import (
    AgentState,
    PHASE_AWAITING_CRITERIA,
    PHASE_AWAITING_REPORT_INPUT,
    PHASE_COMPLETE,
    ROLE_ASSISTANT,
    ROLE_USER,
)
from src.agent.tools.base import ToolContext, ToolError, run_tool
from src.agent.tools.chart_gen import parse_chart_call
from src.agent.tools.report_gen import (
    PHASE_GENERATE,
    PHASE_QUESTIONNAIRE,
    apply_report_answers,
    has_report_artifact,
)
from src.agent.tools.survey_gen import apply_survey_answers, detect_language
from src.core.exceptions import LLMError, RateLimitExceededError
from src.core.logging import get_logger

logger = get_logger(__name__)

# Intent → ordered tool plan. Chart and report tools perform their own
# queries (there is no data-query tool), so ``market_stats`` is one
# chart_gen leg with the canonical snapshot call (no time axis exists:
# the database holds a single stats snapshot), and ``generate_chart``
# expands dynamically into the multi-chart phase. The report tool's
# leg (questionnaire or generate) is resolved per turn from the state.
_TOOL_PLANS: dict[str, tuple[str, ...]] = {
    "property_search": ("db_search",),
    "semantic_search": ("semantic_search",),
    "market_stats": ("chart_gen",),
    "generate_chart": (),  # dynamic: the chart phase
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
        # Image attachments make the turn a visual query — the router
        # forces semantic_search (the only tool that embeds the photo).
        image_count = sum(
            1
            for a in (context.shared.get("attachments") or [])
            if isinstance(a, Mapping)
            and str(a.get("ext") or "").lower()
            in (".jpg", ".jpeg", ".png")
        )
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
                image_attachments=image_count,
            )
        result.intent_source = intent_result.source
        state.intent_confidence = 1.0 - intent_result.ambiguity

        # Survey answers resume the state machine (§4). Both entry
        # paths land here: the free-text path with intent survey_response
        # (heuristic/model routed), and the structured endpoint whose
        # intent_hint already names the destination (property_search /
        # generate_report) — in that case the API has applied the answers
        # to the criteria and the resume block only clears the survey state.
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

        # The report tool's questionnaire resumes the same way (the
        # multi-turn report): any message while a questionnaire is
        # pending is an answer (or a refinement) — apply it and run the
        # generate leg. Structured answers arrive as the message JSON;
        # free text goes through the same slot extraction the criteria
        # survey uses.
        report_resume = (
            state.phase == PHASE_AWAITING_REPORT_INPUT
            and bool(state.pending_report_survey)
        )
        if report_resume:
            updates = apply_report_answers(
                state, _survey_answer_payload(message, state)
            )
            if updates:
                intent_result.criteria_updates.update(updates)
            intent_result.intent = "generate_report"
            state.phase = PHASE_COMPLETE
            state.pending_report_survey = None

        state.criteria.merge(intent_result.criteria_updates or {})
        # The routing decision is final now (the resume blocks above may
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
        report_phase = self._report_phase(state, report_resume)

        if intent_result.intent == "generate_chart":
            # The multi-chart phase: plan → validate → repair → execute
            # (as many chart_gen legs as the request needs, capped).
            outcome = await self._run_chart_phase(
                context, state, message, intent_result, language=language,
                budget=budget,
            )
            blocks.extend(outcome["blocks"])
            tool_outputs.extend(outcome["tool_outputs"])
            result.tool_events.extend(outcome["tool_events"])
            result.llm_calls += outcome["llm_calls"]
            for model in outcome.get("models", []):
                result.models_used.append(model)
                result.provider = outcome.get("provider")
        else:
            for tool_name in plan[:budget]:
                # The quota gate (reports): a refusal is a block, not an
                # exception — the chat continues below it. Only the
                # report tool's *generate* leg spends report budget.
                gate = (
                    tool_name in QUOTA_GATED_TOOLS
                    and tool_name != "report_gen"
                ) or (
                    tool_name == "report_gen" and report_phase == PHASE_GENERATE
                )
                if self._pre_tool_hook is not None and gate:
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
                    language=language, report_phase=report_phase,
                )
                if event is None:
                    continue
                # A quota-gated tool that failed outright refunds its unit
                # (L12): the gate charged before the run; a hard failure
                # means the user paid for nothing.
                if (
                    event["data"].get("status") == "error"
                    and self._refund_tool_hook is not None
                    and gate
                ):
                    await self._refund_tool_hook(tool_name)
                result.tool_events.append(event["data"])
                tool_outputs.append(event["tool_output"])
                result.llm_calls += event["llm_calls"]
                # Live block events: each artifact streams the moment it
                # exists (the frontend renders progressively; `done`
                # carries the canonical order — artifacts first, then
                # the synthesis text below them).
                for block in event["blocks"]:
                    blocks.append(block)
                    await self._emit_block(block)
                if event.get("model"):
                    result.models_used.append(event["model"])
                    result.provider = event.get("provider")

        # ── 4. Survey turns: set the phase and finish early ─────────
        survey_block = next(
            (b for b in blocks if b.get("type") == "survey"), None
        )
        if survey_block is not None:
            if report_phase == PHASE_QUESTIONNAIRE and (
                intent_result.intent == "generate_report"
            ):
                # The report tool's questionnaire leg: its own phase, so
                # the resume knows which state machine to drive.
                state.phase = PHASE_AWAITING_REPORT_INPUT
                state.pending_report_survey = survey_block
                lead_in = (
                    "قبل ما أكتب التقرير، محتاج منك شوية اختيارات سريعة تحت:"
                    if language == "ar"
                    else "Before I write the report, a few quick picks below:"
                )
            else:
                state.phase = PHASE_AWAITING_CRITERIA
                state.pending_survey = survey_block
                lead_in = _survey_lead_in(message)
            state.remember_artifact(survey_block)
            text_block = TextBlock(md=lead_in).model_dump()
            blocks.insert(0, text_block)
            await self._emit("block", text_block)
            state.push_history(ROLE_ASSISTANT, lead_in)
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
            # The stack order (Addition 4): artifacts first, then the
            # model's brief message below them — a chart/report turn
            # reads as [generated block] → [commentary], matching the
            # completed-survey block's stack behavior.
            blocks.append(TextBlock(md=synthesis_md).model_dump())
            state.push_history(ROLE_ASSISTANT, synthesis_md)
        else:
            # LLM unavailable: the artifacts speak for themselves.
            fallback = _artifacts_fallback_text(blocks, language=language)
            blocks.append(TextBlock(md=fallback).model_dump())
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
    # The chart phase: plan → validate → repair → execute (multi-chart)
    # ------------------------------------------------------------------

    async def _run_chart_phase(
        self,
        context: ToolContext,
        state: AgentState,
        message: str,
        intent: IntentResult,
        *,
        language: str = "en",
        budget: int = 4,
    ) -> dict[str, Any]:
        """The multi-chart request: as many chart_gen legs as the user
        asked for, each through the validate/repair feedback loop.

        Nothing about a failed call reaches the client: successful
        charts stream their blocks; failures are skipped and folded
        into a compact synthesis note (the conversational layer owns
        the wording, never the raw validation errors).
        """
        charts_cap = min(
            int(getattr(context.settings, "agent_max_charts_per_message", 4)),
            budget,
        )
        calls = await self._plan_chart_calls(
            context, state, message, intent, charts_cap
        )

        blocks: list[dict[str, Any]] = []
        tool_outputs: list[dict[str, Any]] = []
        tool_events: list[dict[str, Any]] = []
        models: list[str] = []
        provider: str | None = None
        llm_calls = 1 if context.pool is not None else 0  # the planning hop
        skipped: list[str] = []

        for index, raw_call in enumerate(calls[:charts_cap]):
            call: Mapping[str, Any] = raw_call
            parsed = parse_chart_call(call, base_criteria=state.criteria)

            # ── the error-feedback loop (the retry budget) ──────────
            attempts = int(
                getattr(
                    context.settings, "agent_tool_repair_max_attempts", 2
                )
            )
            while not parsed.ok and attempts > 0 and context.pool is not None:
                repaired = await self._repair_chart_call(
                    context, call, parsed.errors
                )
                llm_calls += 1
                if repaired is None:
                    break
                call = repaired
                parsed = parse_chart_call(call, base_criteria=state.criteria)
                attempts -= 1

            if parsed.ok:
                spec = parsed.spec
            else:
                # Budget spent: the best-effort floor substitutes
                # defaults — the user gets a chart, not an error.
                spec = parsed.best_effort()
                logger.info(
                    "chart.call_repaired_by_floor",
                    x=spec.x,
                    y=spec.y,
                    errors=len(parsed.errors),
                )

            await self._emit(
                "tool_start", {"tool": "chart_gen", "chart": index + 1}
            )
            tool_started = time.monotonic()
            try:
                output = await run_tool(
                    "chart_gen", context, state, spec.as_dict()
                )
            except ToolError as error:
                # Execution failed (not validation): skip silently; the
                # synthesis note carries the count, never the message.
                logger.warning(
                    "chart.execution_failed", error=str(error)[:200]
                )
                skipped.append(f"chart_{index + 1}")
                await self._emit(
                    "tool_end",
                    {
                        "tool": "chart_gen",
                        "chart": index + 1,
                        "status": "skipped",
                        "ms": int((time.monotonic() - tool_started) * 1000),
                    },
                )
                tool_events.append(
                    {
                        "tool": "chart_gen",
                        "chart": index + 1,
                        "status": "skipped",
                        "ms": int((time.monotonic() - tool_started) * 1000),
                    }
                )
                continue
            except LLMError as error:
                logger.warning(
                    "chart.execution_llm_failed", code=error.code
                )
                skipped.append(f"chart_{index + 1}")
                await self._emit(
                    "tool_end",
                    {
                        "tool": "chart_gen",
                        "chart": index + 1,
                        "status": "skipped",
                        "ms": int((time.monotonic() - tool_started) * 1000),
                    },
                )
                tool_events.append(
                    {
                        "tool": "chart_gen",
                        "chart": index + 1,
                        "status": "skipped",
                        "ms": int((time.monotonic() - tool_started) * 1000),
                    }
                )
                continue

            ms = int((time.monotonic() - tool_started) * 1000)
            await self._emit(
                "tool_end",
                {
                    "tool": "chart_gen",
                    "chart": index + 1,
                    "status": "ok",
                    "ms": ms,
                },
            )
            tool_events.append(
                {"tool": "chart_gen", "chart": index + 1, "status": "ok", "ms": ms}
            )
            chart_blocks = _blocks_from_tool_output("chart_gen", output)
            for block in chart_blocks:
                blocks.append(block)
                await self._emit_block(block)
            tool_outputs.append(
                {"tool": "chart_gen", "result": _strip_heavy(output)}
            )

        if skipped:
            # Client-safe synthesis note: what the model may tell the
            # user, phrased conversationally — never the raw errors.
            tool_outputs.append(
                {
                    "tool": "chart_gen",
                    "result": {
                        "failed_charts": len(skipped),
                        "guidance": (
                            "Some requested charts could not be built; "
                            "say so plainly and suggest rephrasing or "
                            "widening the criteria."
                        ),
                    },
                }
            )
        return {
            "blocks": blocks,
            "tool_outputs": tool_outputs,
            "tool_events": tool_events,
            "llm_calls": llm_calls,
            "models": models,
            "provider": provider,
        }

    async def _plan_chart_calls(
        self,
        context: ToolContext,
        state: AgentState,
        message: str,
        intent: IntentResult,
        charts_cap: int,
    ) -> list[dict[str, Any]]:
        """Ask the model for the turn's chart calls; the deterministic
        floor answers when the model is unavailable or unusable."""
        if context.pool is not None:
            try:
                response = await context.pool.chat(
                    build_chart_planning_messages(
                        message,
                        str(state.criteria.model_dump(exclude_defaults=True)),
                        max_charts=charts_cap,
                    ),
                    task="utility_json",
                    temperature=0.0,
                    response_json=True,
                    max_tokens=800,
                    session_id=context.session_id,
                    user_id=context.user_id,
                )
                calls = _extract_chart_calls(response.json())
                if calls:
                    return calls[:charts_cap]
                logger.info("chart.planning_empty_floor")
            except LLMError as error:
                logger.warning(
                    "chart.planning_fallback", error_code=error.code
                )
            except Exception:  # noqa: BLE001 - bad JSON → floor
                logger.warning("chart.planning_bad_json")
        # The floor: the canonical snapshot leaderboard (no time axis
        # exists — single stats snapshot; see queries.VALID_PAIRS).
        return [
            {
                "x": "compound",
                "y": "avg_price_per_m2",
                "type": intent.chart_type or "hbar",
                "filters": {},
            }
        ]

    async def _repair_chart_call(
        self,
        context: ToolContext,
        call: Mapping[str, Any],
        errors: list[str],
    ) -> Mapping[str, Any] | None:
        """One error-feedback round: the invalid call plus its errors
        back to the model. ``None`` means "no repair available" — the
        caller's floor takes over."""
        if context.pool is None:
            return None
        try:
            response = await context.pool.chat(
                build_chart_repair_messages(call, errors),
                task="utility_json",
                temperature=0.0,
                response_json=True,
                max_tokens=400,
                session_id=context.session_id,
                user_id=context.user_id,
            )
        except LLMError as error:
            logger.warning("chart.repair_unavailable", error_code=error.code)
            return None
        try:
            data = response.json()
        except Exception:  # noqa: BLE001 - bad JSON → floor
            logger.warning("chart.repair_bad_json")
            return None
        if isinstance(data, Mapping) and "x" in data:
            return dict(data)
        if (
            isinstance(data, Mapping)
            and isinstance(data.get("charts"), list)
            and data["charts"]
            and isinstance(data["charts"][0], Mapping)
        ):
            return dict(data["charts"][0])
        return None

    def _report_phase(self, state: AgentState, report_resume: bool) -> str:
        """Which leg of the multi-turn report tool runs this turn:
        the questionnaire (first leg, always first) or the generate
        leg (a resumed questionnaire, or the edit path — a report
        already exists in the session)."""
        if report_resume or has_report_artifact(state):
            return PHASE_GENERATE
        return PHASE_QUESTIONNAIRE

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
        report_phase: str = PHASE_GENERATE,
    ) -> dict[str, Any] | None:
        """Run one tool; returns the SSE event + its blocks + outputs,
        or ``None`` when the tool failed (failure block already built)."""
        await self._emit(
            "tool_start", {"tool": tool_name}
        )
        started = time.monotonic()
        arguments = self._tool_arguments(
            tool_name, message, intent, report_phase=report_phase
        )
        try:
            output = await run_tool(tool_name, context, state, arguments)
        except ToolError as error:
            # A tool-level failure: the raw error is server-side
            # knowledge (logged), never client copy — the user hears a
            # polite retry hint instead (the error-feedback posture).
            logger.warning(
                "agent.tool_failed", tool=tool_name, error=str(error)
            )
            block = TextBlock(
                md=_tool_failure_text(tool_name, language=language)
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
        self,
        tool_name: str,
        message: str,
        intent: IntentResult,
        *,
        report_phase: str = PHASE_GENERATE,
    ) -> dict[str, Any]:
        """Per-tool arguments from the intent decision + message.

        ``chart_gen`` receives the canonical snapshot call (the
        ``market_stats`` turn: the chart tool performs its own query,
        with the session criteria riding as the filter base — no time
        axis exists while the database holds a single stats snapshot);
        ``report_gen`` receives the message plus its current leg; the
        search tools receive the message for logging/summarization.
        """
        if tool_name == "chart_gen":
            return {
                "x": "compound",
                "y": "avg_price_per_m2",
                "type": intent.chart_type or "hbar",
                "filters": {},
            }
        if tool_name == "report_gen":
            return {"message": message, "phase": report_phase}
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


def _extract_chart_calls(data: Any) -> list[dict[str, Any]]:
    """The planning response → a list of raw chart calls (tolerant of
    the single-call shape and a stray wrapper key)."""
    if isinstance(data, Mapping):
        if isinstance(data.get("charts"), list):
            return [dict(c) for c in data["charts"] if isinstance(c, Mapping)]
        if "x" in data:
            return [dict(data)]
    if isinstance(data, list):
        return [dict(c) for c in data if isinstance(c, Mapping)]
    return []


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
                return answers
            return data
    return _sanitize_model_criteria(extract_criteria_heuristic(message))


def _survey_lead_in(message: str) -> str:
    """Language-matched intro before a survey block (§4: the survey is
    the *polite* path — it should read natively, not in translation)."""
    if detect_language(message) == "ar":
        return "عشان أجهّز لك أفضل النتائج، محتاج أعرف منك شوية تفاصيل سريعة:"
    return "I'd like to narrow this down before searching — a few quick questions:"


def _tool_failure_text(tool_name: str, *, language: str = "en") -> str:
    """Client-safe wording for a tool failure (the raw error never
    ships — it is logged server-side, the user gets the polite
    retry hint)."""
    if language == "ar":
        return (
            "الطلب ده واجه مشكلة في التنفيذ. جرّب تعيد صياغته أو توسّع "
            "شوية في المعايير."
        )
    return (
        "That request hit a snag on my side. Try rephrasing it, or widen "
        "the criteria a little."
    )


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
            return "دي الجرافات اللي طلبتها."
        if "report" in kinds:
            return "تقرير السوق جاهز تحت."
        return "دي النتائج."
    if "properties" in kinds:
        return "Here's what I found — the matching properties are below."
    if "chart" in kinds:
        return "Here are the charts you asked for."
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
        if output.get("phase") == PHASE_QUESTIONNAIRE:
            # The multi-turn report's first leg: the questionnaire is a
            # survey block (its values were produced programmatically).
            survey = output.get("survey") or {}
            if survey:
                blocks.append(SurveyBlock.model_validate(survey).model_dump())
            return blocks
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
                # The display markdown (chart fences de-fenced): the
                # charts stream as their own live blocks beside this
                # one, so the report body must not render them again
                # (the double-render bug). Falls back to the raw md for
                # older tool results without the display form.
                md=output.get("display_md") or output.get("md") or "",
                pdf_url=None,
            ).model_dump()
        )
    elif tool_name == "survey_gen":
        survey = output.get("survey") or {}
        blocks.append(SurveyBlock.model_validate(survey).model_dump())
    elif tool_name in ("stats_search", "queries"):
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
    for key in ("series", "dataset", "charts", "config", "points", "md"):
        stripped.pop(key, None)
    return stripped


__all__ = ["AgentGraph", "QUOTA_GATED_TOOLS", "TurnResult"]
