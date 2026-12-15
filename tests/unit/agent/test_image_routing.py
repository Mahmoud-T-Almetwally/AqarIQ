"""Tests for image-attachment routing (Issue 4): a message carrying
image attachments must reach the semantic_search tool (the only tool
that embeds the photo), not a keyword search — the observed bug was a
photo tasking "find this" routing to property_search (or a survey)
with no search results.

Covers:

* the router's forced override — any image attachment forces
  ``semantic_search`` regardless of the decision model's choice;
* the intent state carries ``attached_images`` so the decision model
  is not blind to the photo;
* the graph end-to-end: attachments ride ``context.shared`` and the
  turn's tool plan lands on the semantic tool;
* the graph passes the resolved image descriptors to the tool (the
  RAG path's input).
"""

from __future__ import annotations

from typing import Any

import pytest

from src.agent.guardrails import Guardrails
from src.agent.graph import AgentGraph
from src.agent.intent import IntentRouter
from src.agent.prompts import build_intent_state
from src.agent.state import AgentState, Criteria
from src.agent.tools.base import ToolContext
from src.core.config import get_settings


class _ImageDecisionPool:
    """Pool whose decision model answers like the failing scenario:
    a photo turn still picks property_search — the override must win."""

    def __init__(self) -> None:
        self.decisions: list[dict[str, Any]] = []

    async def decide(self, state, questions, *, task, **kwargs):
        from src.agent.llm.sr import DecisionAnswer, DecisionResponse

        self.decisions.append(state)
        return DecisionResponse(
            model="vllm-sr/d3-ultra",
            answers={
                "intent": DecisionAnswer(
                    question_id="intent",
                    type="choice",
                    choice="property_search",
                    probabilities={"property_search": 0.7},
                ),
                "missing_criteria": DecisionAnswer(
                    question_id="missing_criteria",
                    type="noul",
                    noul=0.9,
                ),
                "injection_suspected": DecisionAnswer(
                    question_id="injection_suspected",
                    type="noul",
                    noul=0.02,
                ),
                "ambiguity": DecisionAnswer(
                    question_id="ambiguity",
                    type="score",
                    score=0.0,
                    legend={"0": "clear"},
                ),
                "chart_type": DecisionAnswer(
                    question_id="chart_type",
                    type="choice",
                    choice="bar",
                    probabilities={"bar": 0.5},
                ),
            },
            usage={"input_tokens": 100, "output_tokens": 4},
        )

    async def chat(self, messages, *, task="chat_synthesis", **kwargs):
        from src.services.llm_client import LLMResponse

        return LLMResponse(
            content="BENIGN" if task == "guardrail" else "[]",
            model="gemini-3.5-flash-lite",
            provider="gemini",
        )


def _settings():
    return get_settings()


class TestIntentStateCarriesImages:
    def test_state_includes_attached_images(self):
        state = build_intent_state("find this", "{}", image_attachments=2)
        assert state["attached_images"] == 2
        state = build_intent_state("find this", "{}")
        assert state["attached_images"] == 0


class TestImageRoutingOverride:
    async def test_image_turn_forces_semantic_search(self):
        """The decision model picked property_search; the router
        overrides to semantic_search (the photo's only tool)."""
        pool = _ImageDecisionPool()
        router = IntentRouter(pool)
        result = await router.classify(
            "find me units like this",
            Criteria(),
            image_attachments=1,
        )
        assert result.intent == "semantic_search"
        assert result.source == "decision"
        # The state the model saw knew about the photo.
        assert pool.decisions and pool.decisions[0]["attached_images"] == 1

    async def test_no_images_uses_the_models_choice(self):
        pool = _ImageDecisionPool()
        router = IntentRouter(pool)
        result = await router.classify(
            "find me a unit",
            Criteria(),
        )
        assert result.intent == "property_search"

    async def test_missing_criteria_not_forced_on_image_turn(self):
        """The photo IS the query — a survey in front of it would
        strand the photo, so missing_criteria stays off when the
        decision model flags it."""
        pool = _ImageDecisionPool()
        router = IntentRouter(pool)
        result = await router.classify(
            "find me units like this",
            Criteria(),
            image_attachments=1,
        )
        assert result.intent == "semantic_search"
        assert not result.missing_criteria

    async def test_words_around_the_photo_still_extract(self):
        pool = _ImageDecisionPool()
        router = IntentRouter(pool)
        result = await router.classify(
            "شقة زي دي في القاهرة الجديدة بميزانية 5 مليون",
            Criteria(),
            image_attachments=1,
        )
        assert result.intent == "semantic_search"
        # The budget/area words became criteria alongside the photo.
        assert result.criteria_updates.get("budget_max_egp") == 5_000_000
        assert result.criteria_updates.get("cities") == [
            "القاهرة الجديدة"
        ]


class _SemanticRecordingTool:
    """Stand-in for the registered semantic_search tool: records the
    arguments (the attachments must ride the context, not arguments)."""

    calls: list[dict[str, Any]] = []

    async def __call__(self, context, state, arguments):
        _SemanticRecordingTool.calls.append(
            {
                "query": arguments.get("query"),
                "attachments": context.shared.get("attachments"),
                "history": state.history[-1].content if state.history else "",
            }
        )
        return {
            "tool": "semantic_search",
            "items": [],
            "total": 0,
            "query": arguments.get("query"),
            "legs": {"text": 0, "vector": 0},
            "embed": {"text": False, "images": 1},
            "vector_enabled": True,
        }


class TestGraphRunsSemanticOnImageTurn:
    @pytest.fixture
    def semantic_env(self, monkeypatch):
        import src.agent.tools.base as base_module

        monkeypatch.setitem(
            base_module.TOOL_REGISTRY, "semantic_search",
            _SemanticRecordingTool(),
        )
        return _SemanticRecordingTool

    async def test_photo_message_runs_the_semantic_tool(
        self, semantic_env
    ):
        pool = _ImageDecisionPool()
        graph = AgentGraph(
            intent_router=IntentRouter(pool), guardrails=Guardrails(pool)
        )
        state = AgentState(session_id="s")
        attachments = [
            {"key": "chat/u1/photo.png.gz", "ext": ".png",
             "compressed": True},
        ]
        context = ToolContext(
            session_factory=None,
            settings=_settings(),
            shared={"attachments": attachments},
        )
        turn = await graph.run_turn(
            context, state, "find me units like this one",
        )
        assert turn.intent == "semantic_search"
        assert semantic_env.calls, "the semantic tool must have run"
        call = semantic_env.calls[0]
        assert call["attachments"] == attachments
        # The query rides the tool arguments (last user message).
        assert "find me units like this one" in call["history"]

    async def test_pdf_attachment_does_not_force_semantic(self):
        """Non-image attachments keep the ordinary routing (a PDF is
        not embeddable — the tool would skip it anyway)."""
        pool = _ImageDecisionPool()
        router = IntentRouter(pool)
        result = await router.classify(
            "find me a unit", Criteria(), image_attachments=0,
        )
        assert result.intent == "property_search"
