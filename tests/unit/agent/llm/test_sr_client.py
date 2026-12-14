"""Tests for the vLLM-SR System One decision client (agent/llm/sr.py).

httpx2.MockTransport drives the protocol assertions: request shape,
documented limits, and each documented error path (422 drop-question,
429/529 wait-retry, 503 not-ready, 413 state-trim, hard failures).
Sleeps are patched so retry waits cost nothing.
"""

from __future__ import annotations

import asyncio
import inspect
import json

import httpx2
import pytest

from src.agent.llm.sr import (
    MAX_QUESTIONS,
    MAX_STATE_CHARS,
    DecisionResponse,
    SystemOneClient,
    choice_question,
    noul_question,
    score_question,
)
from src.core.config import Settings
from src.core.exceptions import LLMError

BASE_URL = "https://sr.test"
MODEL = "vllm-sr/d3-ultra"


def make_settings(**overrides) -> Settings:
    return Settings(
        _env_file=None, environment="test",
        llm_max_retries=0, llm_timeout_seconds=5.0, **overrides,
    )


def ok_body(answers: dict | None = None) -> dict:
    return {
        "id": "decision-1",
        "object": "structured_decision",
        "created": 1790000000,
        "model": MODEL,
        "answers": answers
        or {
            "intent": {
                "type": "choice",
                "choice": "property_search",
                "probabilities": {"property_search": 0.9, "chitchat": 0.1},
                "confidence": 0.85,
            },
            "ambiguous": {
                "type": "noul",
                "noul": 0.25,
                "probabilities": {"yes": 0.25, "no": 0.75},
            },
        },
        "usage": {"input_tokens": 120, "output_tokens": 3},
    }


@pytest.fixture
def no_sleep(monkeypatch):
    async def _sleep(_seconds):
        return None

    monkeypatch.setattr(asyncio, "sleep", _sleep)


@pytest.fixture
def make_client():
    def _factory(
        handler,
        *,
        settings: Settings | None = None,
    ) -> tuple[SystemOneClient, list[httpx2.Request]]:
        journal: list[httpx2.Request] = []
        settings = settings or make_settings()

        async def _handler(request: httpx2.Request) -> httpx2.Response:
            journal.append(request)
            result = handler(request)
            if inspect.iscoroutine(result):
                return await result
            return result

        http = httpx2.AsyncClient(
            transport=httpx2.MockTransport(_handler),
            timeout=httpx2.Timeout(settings.llm_timeout_seconds),
        )
        client = SystemOneClient(
            base_url=BASE_URL,
            api_key="sr-key",
            default_model=MODEL,
            settings=settings,
            http_client=http,
        )
        return client, journal

    return _factory


QUESTIONS = {
    "intent": choice_question(
        "Which request?", {"a": "option a", "b": "option b"}
    ),
    "urgent": noul_question("Is it urgent?"),
    "mood": score_question("How is the mood?", ["calm", "angry"]),
}


class TestRequestProtocol:
    async def test_posts_to_systemone_with_typed_questions(
        self, make_client
    ):
        client, journal = make_client(
            lambda r: httpx2.Response(200, json=ok_body())
        )
        await client.decide({"ticket": "hello"}, QUESTIONS)
        request = journal[0]
        assert request.url.path == "/v1/systemone"
        assert request.headers["authorization"] == "Bearer sr-key"
        body = json.loads(request.content)
        assert body["model"] == MODEL
        assert body["state"] == {"ticket": "hello"}
        assert set(body["questions"]) == {"intent", "urgent", "mood"}
        assert body["questions"]["intent"]["type"] == "choice"
        assert body["questions"]["intent"]["criteria"] == {
            "a": "option a",
            "b": "option b",
        }
        assert body["questions"]["urgent"]["type"] == "noul"
        assert body["questions"]["mood"]["criteria"] == ["calm", "angry"]

    async def test_dict_state_passes_as_object_form(self, make_client):
        client, journal = make_client(
            lambda r: httpx2.Response(200, json=ok_body())
        )
        await client.decide({"a": 1, "b": "x"}, QUESTIONS)
        body = json.loads(journal[0].content)
        assert body["state"] == {"a": 1, "b": "x"}

    async def test_oversized_state_truncated_to_bound(self, make_client):
        client, journal = make_client(
            lambda r: httpx2.Response(200, json=ok_body())
        )
        huge = "x" * (MAX_STATE_CHARS + 5000)
        await client.decide(huge, QUESTIONS)
        body = json.loads(journal[0].content)
        assert len(body["state"]) <= MAX_STATE_CHARS
        assert body["state"].endswith("state truncated to fit the request bound]")

    async def test_too_many_questions_rejected_before_network(
        self, make_client
    ):
        client, journal = make_client(
            lambda r: httpx2.Response(200, json=ok_body())
        )
        many = {
            f"q{i}": noul_question(f"q{i}") for i in range(MAX_QUESTIONS + 1)
        }
        with pytest.raises(ValueError, match="64 questions"):
            await client.decide("state", many)
        assert journal == []


class TestQuestionBuilders:
    def test_choice_bounds(self):
        with pytest.raises(ValueError, match="choice question"):
            choice_question("q", {"a": "only one"})
        with pytest.raises(ValueError):
            choice_question("q", {f"o{i}": "d" for i in range(300)})

    def test_score_bounds(self):
        with pytest.raises(ValueError):
            score_question("q", ["one"])
        with pytest.raises(ValueError):
            score_question("q", [str(i) for i in range(20)])

    def test_noul_criteria_optional(self):
        question = noul_question("yes?", true_description="t")
        assert question["criteria"] == {"true": "t"}
        assert "criteria" not in noul_question("yes?")


class TestResponseParsing:
    async def test_answers_parsed_with_probabilities(self, make_client):
        client, _ = make_client(
            lambda r: httpx2.Response(200, json=ok_body())
        )
        response = await client.decide("state", QUESTIONS)
        assert isinstance(response, DecisionResponse)
        answer = response.answer("intent")
        assert answer.choice == "property_search"
        assert answer.probabilities["property_search"] == pytest.approx(0.9)
        assert answer.confidence == pytest.approx(0.85)
        assert response.choice_of("intent") == "property_search"
        assert response.yes_probability("ambiguous") == pytest.approx(0.25)

    async def test_expected_score_normalizes_over_levels(self, make_client):
        body = ok_body(
            {
                "mood": {
                    "type": "score",
                    "score": 2.0,
                    "legend": {"0": "calm", "1": "annoyed", "2": "angry"},
                    "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7},
                }
            }
        )
        client, _ = make_client(lambda r: httpx2.Response(200, json=body))
        response = await client.decide("state", QUESTIONS)
        assert response.expected_score("mood") == pytest.approx(1.0)

    async def test_missing_answers_raises(self, make_client):
        client, _ = make_client(lambda r: httpx2.Response(200, json={"ok": 1}))
        with pytest.raises(LLMError, match="missing answers"):
            await client.decide("state", QUESTIONS)


class TestDocumentedErrorPaths:
    async def test_422_drops_named_question_and_retries(
        self, make_client, no_sleep
    ):
        calls = {"n": 0}

        def handler(request):
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx2.Response(
                    422,
                    json={
                        "error": {
                            "code": "invalid_question",
                            "question": "mood",
                        }
                    },
                )
            return httpx2.Response(200, json=ok_body())

        client, journal = make_client(handler)
        response = await client.decide("state", QUESTIONS)
        assert calls["n"] == 2
        second = json.loads(journal[1].content)
        assert "mood" not in second["questions"]
        assert set(second["questions"]) == {"intent", "urgent"}
        assert response.answer("intent") is not None

    async def test_422_on_only_question_raises(self, make_client, no_sleep):
        client, _ = make_client(
            lambda r: httpx2.Response(
                422,
                json={"error": {"code": "invalid_question", "question": "q"}},
            )
        )
        with pytest.raises(LLMError, match="422"):
            await client.decide("state", {"q": noul_question("q")})

    async def test_429_waits_and_retries_once(self, make_client, no_sleep):
        calls = {"n": 0}

        def handler(request):
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx2.Response(
                    429, headers={"retry-after": "1"}
                )
            return httpx2.Response(200, json=ok_body())

        client, _ = make_client(handler)
        response = await client.decide("state", QUESTIONS)
        assert calls["n"] == 2
        assert response.answer("intent") is not None

    async def test_503_waits_and_retries_once(self, make_client, no_sleep):
        calls = {"n": 0}

        def handler(request):
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx2.Response(
                    503, headers={"retry-after": "2"}
                )
            return httpx2.Response(200, json=ok_body())

        client, _ = make_client(handler)
        await client.decide("state", QUESTIONS)
        assert calls["n"] == 2

    async def test_429_twice_raises(self, make_client, no_sleep):
        client, journal = make_client(
            lambda r: httpx2.Response(429, headers={"retry-after": "1"})
        )
        with pytest.raises(LLMError, match="overloaded"):
            await client.decide("state", QUESTIONS)
        assert len(journal) == 2

    async def test_413_halves_state_and_retries(self, make_client, no_sleep):
        calls = {"n": 0}

        def handler(request):
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx2.Response(413, json={"error": {"code": "request_too_large"}})
            return httpx2.Response(200, json=ok_body())

        client, journal = make_client(handler)
        big = "y" * 10_000
        await client.decide(big, QUESTIONS)
        second = json.loads(journal[1].content)
        assert len(second["state"]) < 5_100

    async def test_400_is_terminal(self, make_client, no_sleep):
        client, journal = make_client(
            lambda r: httpx2.Response(400, json={"error": {"code": "invalid_request"}})
        )
        with pytest.raises(LLMError, match="invalid_request"):
            await client.decide("state", QUESTIONS)
        assert len(journal) == 1

    async def test_404_model_not_found_terminal(self, make_client, no_sleep):
        client, journal = make_client(
            lambda r: httpx2.Response(404, json={"error": {"code": "model_not_found"}})
        )
        with pytest.raises(LLMError, match="model_not_found"):
            await client.decide("state", QUESTIONS)
        assert len(journal) == 1

    async def test_504_deadline_terminal(self, make_client, no_sleep):
        client, _ = make_client(
            lambda r: httpx2.Response(504, json={"error": {"code": "systemone_deadline_exceeded"}})
        )
        with pytest.raises(LLMError, match="deadline"):
            await client.decide("state", QUESTIONS)

    async def test_529_overloaded_retries(self, make_client, no_sleep):
        calls = {"n": 0}

        def handler(request):
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx2.Response(529, headers={"retry-after": "1"})
            return httpx2.Response(200, json=ok_body())

        client, _ = make_client(handler)
        await client.decide("state", QUESTIONS)
        assert calls["n"] == 2

    async def test_timeout_raises_llm_timeout(self, make_client):
        async def handler(request):
            raise httpx2.ConnectTimeout("slow")

        client, _ = make_client(handler)
        from src.core.exceptions import LLMTimeoutError

        with pytest.raises(LLMTimeoutError):
            await client.decide("state", QUESTIONS)


class TestDecisionAnswerHelpers:
    def test_yes_probability_falls_back_to_probabilities(self):
        from src.agent.llm.sr import DecisionAnswer

        answer = DecisionAnswer(
            question_id="q", type="noul", probabilities={"yes": 0.7}
        )
        assert answer.yes_probability == pytest.approx(0.7)
        assert answer.is_yes()

    def test_missing_answer_defaults(self):
        response = DecisionResponse(model="m", answers={})
        assert response.choice_of("missing", "default") == "default"
        assert response.yes_probability("missing") == 0.0
