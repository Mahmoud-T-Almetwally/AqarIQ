"""Tests for the usage telemetry API (src/api/usage.py).

Exercises the endpoints through the real app (lifespan included, so the
tracker/ring wiring is the production one) with fakeredis where Redis
matters: restore-at-boot and flush-at-shutdown.
"""

from __future__ import annotations

import pytest
from fakeredis import FakeAsyncRedis
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src.agent.llm.telemetry import ATTEMPT_OK, CallContext
from src.main import create_app, lifespan
from src.services.redis_client import make_redis_client

SECRET = "internal-secret"
AUTH = {"X-Internal-Secret": SECRET}


@pytest.fixture
def app(make_settings):
    return create_app(
        make_settings(internal_api_secret=SecretStr(SECRET))
    )


@pytest.fixture
def client(app):
    with TestClient(app) as test_client:
        yield test_client


class TestAuth:
    def test_requires_internal_secret(self, client):
        response = client.get("/internal/usage")
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "permission_denied"

    def test_wrong_secret_rejected(self, client):
        response = client.get(
            "/internal/usage", headers={"X-Internal-Secret": "nope"}
        )
        assert response.status_code == 403

    def test_bearer_scheme_accepted(self, client):
        response = client.get(
            "/internal/usage", headers={"Authorization": f"Bearer {SECRET}"}
        )
        assert response.status_code == 200


class TestSummary:
    def test_summary_shape(self, client):
        response = client.get("/internal/usage", headers=AUTH)
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["window"] == "hour"
        assert body["totals"]["requests"] == 0
        for key in (
            "by_model", "by_provider", "by_key", "by_status", "by_task",
            "by_tool", "by_user", "by_device", "by_session",
        ):
            assert key in body
        # Both provider rings are reported, even with zero keys.
        rings = {ring["provider"]: ring for ring in body["key_rings"]}
        assert set(rings) == {"gemini", "groq"}

    def test_window_parameter(self, client):
        for window in ("minute", "hour", "day"):
            response = client.get(
                f"/internal/usage?window={window}", headers=AUTH
            )
            assert response.json()["window"] == window

    def test_invalid_window_is_422(self, client):
        response = client.get("/internal/usage?window=week", headers=AUTH)
        assert response.status_code == 422

    def test_summary_reflects_recorded_usage(self, app, client):
        app.state.llm_tracker.record_attempt(
            CallContext(task="chat_synthesis", tool="chart_gen", user_id="u-1"),
            provider="gemini",
            model="gemini-3.5-flash-lite",
            key="gemini-1",
            status=ATTEMPT_OK,
            tokens_in=100,
            tokens_out=25,
        )
        body = client.get("/internal/usage", headers=AUTH).json()
        assert body["totals"]["requests"] == 1
        assert body["totals"]["tokens_in"] == 100
        models = {row["value"] for row in body["by_model"]}
        assert models == {"gemini-3.5-flash-lite"}

    def test_disabled_when_tracker_missing(self, app, client):
        app.state.llm_tracker = None
        response = client.get("/internal/usage", headers=AUTH)
        assert response.status_code == 200
        assert response.json()["status"] == "disabled"


class TestCatalogAndProfiles:
    def test_catalog_lists_both_providers(self, client):
        body = client.get("/internal/usage/catalog", headers=AUTH).json()
        catalog = body["catalog"]
        assert len(catalog["gemini"]) == 8
        assert len(catalog["groq"]) == 6
        gpt_oss = next(
            q for q in catalog["groq"] if q["model"] == "openai/gpt-oss-120b"
        )
        assert gpt_oss["limits"] == {
            "rpm": 30, "tpm": 8_000, "rpd": 1_000, "tpd": 200_000,
        }

    def test_profiles_expose_effective_chains(self, client):
        body = client.get("/internal/usage/profiles", headers=AUTH).json()
        profiles = {p["name"]: p for p in body["profiles"]}
        assert set(profiles) == {
            "chat_synthesis", "deep_synthesis", "etl_extraction",
            "guardrail", "moderation", "utility_json", "intent_routing",
        }
        assert profiles["chat_synthesis"]["chain"][0] == "gemini-3.5-flash-lite"

    def test_keys_endpoint_reports_rings(self, client):
        body = client.get("/internal/usage/keys", headers=AUTH).json()
        assert body["status"] == "ok"
        assert {ring["provider"] for ring in body["key_rings"]} == {
            "gemini", "groq"
        }


class TestDimensionsAndEvents:
    def test_models_endpoint_joins_limits(self, app, client):
        app.state.llm_tracker.record_attempt(
            CallContext(task="chat_synthesis"),
            provider="groq",
            model="qwen/qwen3.8-27b",
            key="groq-1",
            status=ATTEMPT_OK,
        )
        body = client.get("/internal/usage/models", headers=AUTH).json()
        models = {row["value"]: row for row in body["models"]}
        assert models["qwen/qwen3.8-27b"]["limits"]["rpm"] == 30
        assert models["qwen/qwen3.8-27b"]["provider"] == "groq"

    def test_dimension_endpoint(self, app, client):
        app.state.llm_tracker.record_attempt(
            CallContext(task="chat_synthesis", device_id="dev-42"),
            provider="groq",
            model="qwen/qwen3.8-27b",
            key="groq-1",
            status=ATTEMPT_OK,
        )
        body = client.get(
            "/internal/usage/dimensions/device", headers=AUTH
        ).json()
        assert body["rows"][0]["value"] == "dev-42"

    def test_unknown_dimension_is_404(self, client):
        response = client.get(
            "/internal/usage/dimensions/bogus", headers=AUTH
        )
        assert response.status_code == 404

    def test_events_endpoint(self, app, client):
        tracker = app.state.llm_tracker
        from src.agent.llm.telemetry import UsageEvent

        tracker.record_call(
            UsageEvent(
                timestamp=tracker._clock(),
                task="chat_synthesis",
                status=ATTEMPT_OK,
                latency_ms=42.0,
                provider="gemini",
                model="gemini-3.5-flash-lite",
                key="gemini-1",
                user_id="u-1",
            )
        )
        body = client.get("/internal/usage/events?limit=10", headers=AUTH).json()
        assert len(body["events"]) == 1
        assert body["events"][0]["user_id"] == "u-1"
        assert body["events"][0]["latency_ms"] == 42.0

    def test_events_limit_bounds(self, client):
        assert client.get(
            "/internal/usage/events?limit=0", headers=AUTH
        ).status_code == 422
        assert client.get(
            "/internal/usage/events?limit=999", headers=AUTH
        ).status_code == 422


class TestLifespanWiring:
    async def test_state_cleared_after_shutdown(self, make_settings):
        app = create_app(make_settings())
        async with lifespan(app):
            assert app.state.llm_tracker is not None
            assert app.state.llm_rings is not None
            # No credentials: the pool is None, telemetry still alive.
            assert app.state.llm_pool is None
            assert app.state.llm_tracker.usage_summary("hour")["totals"] == {
                "requests": 0, "ok": 0, "errors": 0, "rate_limited": 0,
                "calls": 0, "tokens_in": 0, "tokens_out": 0,
                "avg_latency_ms": 0.0,
            }
        assert app.state.llm_tracker is None
        assert app.state.llm_rings is None
        assert app.state.llm_pool is None

    async def test_pool_wired_when_credentials_exist(self, make_settings):
        app = create_app(
            make_settings(
                gemini_api_keys=[SecretStr("g1"), SecretStr("g2")],
                groq_api_key=SecretStr("q1"),
            )
        )
        async with lifespan(app):
            pool = app.state.llm_pool
            assert pool is not None
            assert sorted(pool.clients) == ["gemini", "groq"]
            assert app.state.llm_rings.get("gemini").size == 2

    async def test_redis_restore_and_flush(self, make_settings):
        """Boot restores persisted day counters; shutdown writes them."""
        settings = make_settings(
            redis_url="redis://example:6379/0",
            internal_api_secret=SecretStr(SECRET),
        )
        raw = FakeAsyncRedis(decode_responses=True)
        fake = make_redis_client(settings, client=raw)
        app = create_app(settings)

        import src.main as main_module

        original_make = main_module.make_redis_client
        main_module.make_redis_client = lambda s: fake
        try:
            async with lifespan(app):
                app.state.llm_tracker.reserve_request(
                    "groq", "groq-1", "openai/gpt-oss-120b", 500
                )
            # The final shutdown flush has now written the day counters.
            blob = await make_redis_client(
                settings, client=raw
            ).get_json("llm:usage:daily")
        finally:
            main_module.make_redis_client = original_make

        assert blob is not None, "final flush must persist day counters"
        combo = "groq|groq-1|openai/gpt-oss-120b"
        assert blob["entries"][combo]["requests"] == 1
        assert blob["entries"][combo]["tokens"] == 500

        # A fresh boot restores them into the new tracker.
        app2 = create_app(settings)
        main_module.make_redis_client = lambda s: fake
        try:
            async with lifespan(app2):
                counts = app2.state.llm_tracker.quota_counts(
                    "groq", "groq-1", "openai/gpt-oss-120b"
                )
                assert counts["day_requests"] == 1
                assert counts["day_tokens"] == 500
        finally:
            main_module.make_redis_client = original_make

    async def test_telemetry_disabled_skips_persistence(
        self, make_settings
    ):
        settings = make_settings(
            redis_url="redis://example:6379/0",
            llm_telemetry_enabled=False,
        )
        fake = make_redis_client(
            settings, client=FakeAsyncRedis(decode_responses=True)
        )
        app = create_app(settings)
        import src.main as main_module

        original_make = main_module.make_redis_client
        main_module.make_redis_client = lambda s: fake
        try:
            async with lifespan(app):
                app.state.llm_tracker.record_attempt(
                    None, provider="groq", model="qwen/qwen3.8-27b",
                    key="groq-1", status=ATTEMPT_OK,
                )
                blob = await fake.get_json("llm:usage:daily")
                assert blob is None  # nothing was persisted
        finally:
            main_module.make_redis_client = original_make
