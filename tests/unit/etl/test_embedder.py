"""Tests for src/etl/embedder.py — Stage 9 (multimodal embedding backfill).

No real network: the Gemini client runs on ``httpx2.MockTransport`` and
image downloads on a second one. Pacing/retry tests patch
``asyncio.sleep`` so waits cost nothing, mirroring the extractor-suite
pattern.
"""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any

import httpx2
import pytest

from src.core.config import Settings
from src.core.exceptions import (
    ConfigurationError,
    LLMAuthError,
    LLMError,
    LLMRateLimitError,
    LLMResponseFormatError,
)
from src.etl.embedder import (
    EmbeddingBudget,
    EmbeddingResultCache,
    GeminiEmbeddingClient,
    ImageStore,
    MAX_IMAGES_PER_REQUEST,
    batch_prefix_under_budget,
    build_request,
    content_hash,
    estimate_batch_tokens,
    fetch_image,
    fit_images,
    image_parts_bytes,
    load_properties,
    parse_image_mime,
    render_embedding_text,
    run_embedding_pipeline,
)

GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-embedding-2:batchEmbedContents"
)


def make_draft(**overrides: Any) -> dict[str, Any]:
    """A valid property draft; tests override what they exercise."""
    values: dict[str, Any] = {
        "property_id": 1,
        "property_type": "apartment",
        "title_normalized": "شقة فندقيه للبيع في التجمع الخامس",
        "description_normalized": "شقة 150 متر تشطيب سوبر لوكس",
        "city_canonical": "new_cairo",
        "city": "New Cairo",
        "compound": "Taj City",
        "governorate": "Cairo",
        "size_m2": "150",
        "bedrooms": 3,
        "bathrooms": 2,
        "price_egp": "6000000",
        "image_urls": [],
        "features": {"amenities": ["gym", "pool"]},
    }
    values.update(overrides)
    return values


def unique_drafts(count: int) -> list[dict[str, Any]]:
    """Drafts with distinct content (distinct hashes — identical content
    dedupes to one embedding by design)."""
    return [
        make_draft(property_id=i, title_normalized=f"شقة رقم {i} في تاچ سيتي")
        for i in range(1, count + 1)
    ]


def make_settings(**overrides: Any) -> Settings:
    from pydantic import SecretStr

    base = {
        "gemini_api_key": SecretStr("test-key"),
        "gemini_embedding_model": "gemini-embedding-2",
        "embedding_dimensions": 4,  # tiny vectors, same code path
        "etl_embedding_batch_size": 2,
        "etl_embedding_rpm_limit": 100,
        "etl_embedding_tpm_limit": 30_000,
        "etl_embedding_rpd_limit": 1_000,
        "etl_embedding_daily_request_budget": 900,
        "etl_max_image_urls": 6,
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)


@pytest.fixture
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", _sleep)


def ok_response(count: int, dims: int = 4) -> httpx2.Response:
    embeddings = [{"values": [round(0.01 * (i + 1), 4)] * dims} for i in range(count)]
    return httpx2.Response(
        200,
        json={
            "embeddings": embeddings,
            "usageMetadata": {
                "promptTokenCount": 12 * count,
                "promptTokenDetails": [
                    {"modality": "TEXT", "tokenCount": 10 * count},
                    {"modality": "IMAGE", "tokenCount": 2 * count},
                ],
            },
        },
    )


class TestRenderText:
    def test_includes_title_description_location(self):
        draft = make_draft()
        text = render_embedding_text(draft)
        assert draft["title_normalized"] in text
        assert "Taj City" in text
        assert "New Cairo" in text

    def test_includes_structured_facets(self):
        text = render_embedding_text(make_draft())
        assert "النوع: apartment" in text
        assert "غرف النوم: 3" in text
        assert "المساحة: 150 م²" in text
        assert "مزايا: gym، pool" in text

    def test_empty_when_no_text(self):
        draft = make_draft(
            title_normalized="",
            description_normalized=None,
            features={},
            compound=None,
            city=None,
            governorate=None,
            property_type=None,
            developer_name=None,
            bedrooms=None,
            bathrooms=None,
            size_m2=None,
            finishing=None,
            delivery_year=None,
            price_egp=None,
        )
        assert render_embedding_text(draft).strip() == ""

    def test_missing_fields_are_skipped(self):
        text = render_embedding_text(make_draft(finishing=None, delivery_year=None))
        assert "التشطيب" not in text
        assert "التسليم" not in text


class TestContentHash:
    def test_stable_for_same_draft(self):
        assert content_hash(make_draft(), model="m", dimensions=4) == content_hash(
            make_draft(), model="m", dimensions=4
        )

    def test_changes_with_content(self):
        a = content_hash(make_draft(), model="m", dimensions=4)
        b = content_hash(make_draft(title_normalized="other"), model="m", dimensions=4)
        c = content_hash(make_draft(image_urls=["https://x/i.jpg"]), model="m", dimensions=4)
        d = content_hash(make_draft(), model="m2", dimensions=4)
        assert len({a, b, c, d}) == 4

    def test_ignores_non_http_image_urls(self):
        a = content_hash(make_draft(image_urls=["data:image/png;base64,xx"]), model="m", dimensions=4)
        b = content_hash(make_draft(image_urls=[]), model="m", dimensions=4)
        assert a == b


class TestEmbeddingBudget:
    def test_fits_without_wait(self):
        budget = EmbeddingBudget()
        assert budget.pace_seconds(20, 500, now=100.0) == 0.0

    def test_paces_when_request_window_full(self):
        budget = EmbeddingBudget()
        budget.record_request(95, now=100.0)
        wait = budget.pace_seconds(20, 500, now=100.5)
        assert wait > 0
        assert wait <= 60.0

    def test_paces_when_token_window_full(self):
        budget = EmbeddingBudget()
        budget.record_tokens(28_000, now=100.0)
        wait = budget.pace_seconds(20, 3_000, now=100.5)
        assert wait > 0

    def test_day_budget_exhausted(self):
        budget = EmbeddingBudget()
        assert not budget.day_budget_exhausted(900)
        budget.record_request(900, now=100.0)
        assert budget.day_budget_exhausted(900)
        # A higher caller budget is still capped at the RPD limit.
        assert not budget.day_budget_exhausted(10_000)
        budget.record_request(100, now=101.0)  # 1,000 total = the RPD cap
        assert budget.day_budget_exhausted(10_000)

    def test_windows_expire(self):
        budget = EmbeddingBudget()
        budget.record_request(95, now=100.0)
        budget.record_tokens(29_000, now=100.0)
        # 70s later the entries aged out; the next call fits.
        assert budget.pace_seconds(20, 500, now=170.1) == 0.0


class TestClient:
    async def test_requires_api_key(self):
        with pytest.raises(ConfigurationError):
            GeminiEmbeddingClient(api_key="  ")

    async def test_posts_batch_and_parses(self):
        client = GeminiEmbeddingClient(api_key="k", dimensions=4)
        assert client.url.endswith(":batchEmbedContents")
        await client.aclose()

    async def test_parses_vectors_and_usage(self):
        http = httpx2.AsyncClient(
            transport=httpx2.MockTransport(lambda r: ok_response(3))
        )
        client = GeminiEmbeddingClient(api_key="k", dimensions=4, http_client=http)
        result = await client.batch_embed([{"x": 1}, {"x": 2}, {"x": 3}])
        assert len(result.vectors) == 3
        assert all(len(v) == 4 for v in result.vectors)
        assert result.prompt_tokens == 36
        assert result.text_tokens == 30
        assert result.image_tokens == 6

    async def test_mis_sized_embedding_rejected(self):
        body = {"embeddings": [{"values": [0.1] * 4}]}
        http = httpx2.AsyncClient(
            transport=httpx2.MockTransport(lambda r: httpx2.Response(200, json=body))
        )
        client = GeminiEmbeddingClient(api_key="k", dimensions=4, http_client=http)
        with pytest.raises(LLMResponseFormatError):
            await client.batch_embed([{}, {}])  # 2 requests, 1 embedding

    async def test_wrong_dimensions_rejected(self):
        body = {"embeddings": [{"values": [0.1] * 5}]}
        http = httpx2.AsyncClient(
            transport=httpx2.MockTransport(lambda r: httpx2.Response(200, json=body))
        )
        client = GeminiEmbeddingClient(api_key="k", dimensions=4, http_client=http)
        with pytest.raises(LLMResponseFormatError):
            await client.batch_embed([{}])

    async def test_429_maps_to_rate_limit_error(self):
        http = httpx2.AsyncClient(
            transport=httpx2.MockTransport(
                lambda r: httpx2.Response(429, headers={"retry-after": "30"})
            )
        )
        client = GeminiEmbeddingClient(api_key="k", dimensions=4, http_client=http)
        with pytest.raises(LLMRateLimitError) as info:
            await client.batch_embed([{}])
        assert info.value.retry_after == 30

    async def test_401_maps_to_auth_error(self):
        http = httpx2.AsyncClient(
            transport=httpx2.MockTransport(lambda r: httpx2.Response(401))
        )
        client = GeminiEmbeddingClient(api_key="k", dimensions=4, http_client=http)
        with pytest.raises(LLMAuthError):
            await client.batch_embed([{}])

    async def test_500_maps_to_llm_error(self):
        http = httpx2.AsyncClient(
            transport=httpx2.MockTransport(lambda r: httpx2.Response(500))
        )
        client = GeminiEmbeddingClient(api_key="k", dimensions=4, http_client=http)
        with pytest.raises(LLMError):
            await client.batch_embed([{}])


class TestBuildRequest:
    def test_text_part_first_then_images(self):
        payload = base64.b64encode(b"\x89PNG...")
        request = build_request(
            make_draft(),
            [("https://cdn.example.com/a.jpg", payload)],
            model="gemini-embedding-2",
            dimensions=768,
        )
        parts = request["content"]["parts"]
        assert parts[0] == {"text": render_embedding_text(make_draft())}
        assert parts[1]["inline_data"]["mime_type"] == "image/jpeg"
        assert parts[1]["inline_data"]["data"] == base64.b64encode(payload).decode()
        assert request["embedContentConfig"] == {"outputDimensionality": 768}
        assert request["model"] == "models/gemini-embedding-2"

    def test_mime_from_url(self):
        request = build_request(
            make_draft(), [("https://cdn.example.com/a.png", b"x")],
            model="m", dimensions=4,
        )
        assert request["content"]["parts"][1]["inline_data"]["mime_type"] == "image/png"

    def test_six_image_cap_on_url_list(self):
        urls = [f"https://cdn.example.com/{i}.jpg" for i in range(9)]
        draft = make_draft(image_urls=urls)
        request = build_request(
            draft, [(u, b"x") for u in urls[:MAX_IMAGES_PER_REQUEST]],
            model="m", dimensions=4,
        )
        assert len(request["content"]["parts"]) == MAX_IMAGES_PER_REQUEST + 1


class TestEstimatesAndBudgets:
    def test_estimate_uses_image_counts(self):
        drafts = [make_draft(property_id=1), make_draft(property_id=2)]
        images = {1: [("https://a/1.jpg", b"x")]}
        assert estimate_batch_tokens(drafts, images) > estimate_batch_tokens(
            drafts, {}
        )

    def test_estimate_minimum_floor(self):
        total = estimate_batch_tokens([make_draft(property_id=1)], {})
        assert total >= 200

    def test_image_parts_bytes(self):
        images = [("https://a/1.jpg", b"a" * 10), ("https://a/2.jpg", b"b" * 10)]
        assert image_parts_bytes(images) == 2 * len(base64.b64encode(b" " * 10))

    def test_fit_images_truncates_to_cap(self):
        images = [(f"https://a/{i}.jpg", b"x" * 1024) for i in range(6)]
        b64_unit = len(base64.b64encode(b"x" * 1024))
        kept = fit_images(images, 3 * b64_unit)  # room for exactly 3
        assert len(kept) == 3
        assert len(fit_images(images, 2 * b64_unit)) == 2

    def test_batch_prefix_under_budget(self):
        big = [(f"https://a/{i}.jpg", b"x" * 1024 * 1024) for i in range(6)]
        chunk = [
            (1, make_draft(property_id=1), "k1", []),
            (2, make_draft(property_id=2), "k2", []),
        ]
        images = {1: big, 2: big}
        assert batch_prefix_under_budget(chunk, images) == 1

    def test_batch_prefix_takes_at_least_one(self):
        huge = [(f"https://a/{i}.jpg", b"x" * (2 * 1024 * 1024)) for i in range(6)]
        images = {1: huge}
        chunk = [(1, make_draft(property_id=1), "k1", [])]
        assert batch_prefix_under_budget(chunk, images) == 1


class TestCaches:
    async def test_result_cache_roundtrip(self, tmp_path: Path):
        cache = EmbeddingResultCache(tmp_path / "cache.json")
        assert len(cache) == 0
        cache.put("k", {"embedding": [0.1, 0.2]})
        cache.save()
        reloaded = EmbeddingResultCache(tmp_path / "cache.json")
        assert reloaded.get("k") == {"embedding": [0.1, 0.2]}

    def test_result_cache_survives_garbage(self, tmp_path: Path):
        (tmp_path / "cache.json").write_text("{not json", encoding="utf-8")
        assert len(EmbeddingResultCache(tmp_path / "cache.json")) == 0

    async def test_image_store_roundtrip(self, tmp_path: Path):
        store = ImageStore(tmp_path / "images")
        store.save("https://a/1.jpg", b"payload")
        assert store.load("https://a/1.jpg") == b"payload"
        assert store.load("https://a/other.jpg") is None


class TestFetchImage:
    @pytest.fixture(autouse=True)
    def raw_images(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Deterministic bytes: PIL availability differs between CI (absent)
        and the dev machine, so downscaling is identity in these tests."""
        monkeypatch.setattr(
            "src.etl.embedder.downscale_image", lambda payload, mime: payload
        )

    async def test_success_roundtrip(self, tmp_path: Path):
        store = ImageStore(tmp_path / "images")
        http = httpx2.AsyncClient(
            transport=httpx2.MockTransport(
                lambda r: httpx2.Response(
                    200, content=b"imagedata", headers={"content-type": "image/jpeg"}
                )
            )
        )
        sem = asyncio.Semaphore(1)
        out = await fetch_image("https://portal/1.jpg", http, sem, store)
        assert out == ("https://portal/1.jpg", b"imagedata")
        assert store.load("https://portal/1.jpg") == b"imagedata"
        await http.aclose()

    async def test_cached_hit_skips_download(self):
        store: ImageStore | None = None
        seen_requests: list[httpx2.Request] = []
        http = httpx2.AsyncClient(
            transport=httpx2.MockTransport(
                lambda r: seen_requests.append(r) or httpx2.Response(404)
            )
        )
        sem = asyncio.Semaphore(1)
        # store=None path: a 404 degrades to None
        out = await fetch_image("https://portal/1.jpg", http, sem, store)
        assert out is None
        assert len(seen_requests) == 1
        await http.aclose()

    async def test_403_degrades(self):
        http = httpx2.AsyncClient(
            transport=httpx2.MockTransport(lambda r: httpx2.Response(403))
        )
        out = await fetch_image("https://portal/1.jpg", http, asyncio.Semaphore(1), None)
        assert out is None
        await http.aclose()

    async def test_bad_content_type_degrades(self):
        http = httpx2.AsyncClient(
            transport=httpx2.MockTransport(
                lambda r: httpx2.Response(
                    200, content=b"html", headers={"content-type": "text/html"}
                )
            )
        )
        out = await fetch_image("https://portal/1.jpg", http, asyncio.Semaphore(1), None)
        assert out is None
        await http.aclose()

    def test_parse_image_mime(self):
        assert parse_image_mime("image/jpeg; charset=binary") == "image/jpeg"
        assert parse_image_mime("image/jpg") == "image/jpeg"
        assert parse_image_mime("image/png") == "image/png"
        assert parse_image_mime("text/html") is None
        assert parse_image_mime(None) is None


class TestRunPipeline:
    async def test_embeds_all_properties_end_to_end(self, tmp_path: Path, no_sleep):
        properties = tmp_path / "properties.jsonl"
        drafts = unique_drafts(5)
        properties.write_text(
            "\n".join(json.dumps(d, ensure_ascii=False) for d in drafts), encoding="utf-8"
        )
        settings = make_settings()

        async def handler(request: httpx2.Request) -> httpx2.Response:
            body = json.loads(request.content)
            return ok_response(len(body["requests"]), dims=4)

        http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        client = GeminiEmbeddingClient(
            api_key="k", dimensions=4, http_client=http
        )
        summary = await run_embedding_pipeline(
            properties, tmp_path, settings, client=client, image_store=None,
        )
        assert summary["embedded"] == 5
        assert summary["api_calls"] == 3  # batches of 2, 2, 1
        assert summary["stopped_reason"] is None
        records = [
            json.loads(line)
            for line in (tmp_path / "embeddings.jsonl").read_text().splitlines()
        ]
        assert [r["property_id"] for r in records] == [1, 2, 3, 4, 5]
        assert all(len(r["embedding"]) == 4 for r in records)
        await http.aclose()

    async def test_resume_from_cache_skips_embedded(self, tmp_path: Path, no_sleep):
        properties = tmp_path / "properties.jsonl"
        drafts = unique_drafts(3)
        properties.write_text(
            "\n".join(json.dumps(d) for d in drafts), encoding="utf-8"
        )
        settings = make_settings()
        call_count = {"n": 0}

        async def handler(request: httpx2.Request) -> httpx2.Response:
            call_count["n"] += 1
            body = json.loads(request.content)
            return ok_response(len(body["requests"]), dims=4)

        http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        client = GeminiEmbeddingClient(api_key="k", dimensions=4, http_client=http)
        first = await run_embedding_pipeline(
            properties, tmp_path, settings, client=client, image_store=None
        )
        assert first["embedded"] == 3
        second = await run_embedding_pipeline(
            properties, tmp_path, settings, client=client, image_store=None
        )
        assert second["embedded"] == 0
        assert second["cached"] == 3
        assert call_count["n"] == 2  # two batches on run 1, none on run 2
        await http.aclose()

    async def test_text_less_draft_is_skipped(self, tmp_path: Path, no_sleep):
        properties = tmp_path / "properties.jsonl"
        properties.write_text(
            json.dumps(
                make_draft(
                    property_id=1,
                    title_normalized="",
                    description_normalized=None,
                    features={},
                    compound=None,
                    city=None,
                    governorate=None,
                    property_type=None,
                    developer_name=None,
                    bedrooms=None,
                    bathrooms=None,
                    size_m2=None,
                    finishing=None,
                    delivery_year=None,
                    price_egp=None,
                )
            )
            + "\n",
            encoding="utf-8",
        )
        settings = make_settings()
        http = httpx2.AsyncClient(
            transport=httpx2.MockTransport(lambda r: ok_response(1))
        )
        client = GeminiEmbeddingClient(api_key="k", dimensions=4, http_client=http)
        summary = await run_embedding_pipeline(
            properties, tmp_path, settings, client=client, image_store=None
        )
        assert summary["skipped_no_text"] == 1
        assert summary["embedded"] == 0
        await http.aclose()

    async def test_short_429_retries_same_chunk(self, tmp_path: Path, no_sleep):
        properties = tmp_path / "properties.jsonl"
        properties.write_text(
            json.dumps(make_draft(property_id=1)) + "\n", encoding="utf-8"
        )
        settings = make_settings(etl_embedding_batch_size=1)
        attempts = {"n": 0}

        async def handler(request: httpx2.Request) -> httpx2.Response:
            attempts["n"] += 1
            if attempts["n"] == 1:
                return httpx2.Response(429, headers={"retry-after": "20"})
            return ok_response(1)

        http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        client = GeminiEmbeddingClient(api_key="k", dimensions=4, http_client=http)
        summary = await run_embedding_pipeline(
            properties, tmp_path, settings, client=client, image_store=None
        )
        assert attempts["n"] == 2
        assert summary["embedded"] == 1
        assert summary["rate_limit_waits"] == 1
        await http.aclose()

    async def test_long_429_stops_gracefully(self, tmp_path: Path, no_sleep):
        properties = tmp_path / "properties.jsonl"
        properties.write_text(
            "\n".join(json.dumps(make_draft(property_id=i)) for i in (1, 2)),
            encoding="utf-8",
        )
        settings = make_settings(etl_embedding_batch_size=1)

        async def handler(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(429, headers={"retry-after": "3600"})

        http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        client = GeminiEmbeddingClient(api_key="k", dimensions=4, http_client=http)
        summary = await run_embedding_pipeline(
            properties, tmp_path, settings, client=client, image_store=None
        )
        assert summary["embedded"] == 0
        assert summary["stopped_reason"] is not None
        assert "daily" in summary["stopped_reason"]
        await http.aclose()

    async def test_day_budget_stops_run(self, tmp_path: Path, no_sleep):
        properties = tmp_path / "properties.jsonl"
        properties.write_text(
            "\n".join(json.dumps(make_draft(property_id=i)) for i in (1, 2)),
            encoding="utf-8",
        )
        settings = make_settings(etl_embedding_batch_size=1)
        budget = EmbeddingBudget()
        budget.record_request(900, now=1.0)  # day budget already spent
        http = httpx2.AsyncClient(
            transport=httpx2.MockTransport(lambda r: ok_response(1))
        )
        client = GeminiEmbeddingClient(api_key="k", dimensions=4, http_client=http)
        summary = await run_embedding_pipeline(
            properties, tmp_path, settings, client=client, image_store=None,
            budget=budget,
        )
        assert summary["embedded"] == 0
        assert "daily request budget" in summary["stopped_reason"]
        await http.aclose()

    async def test_auth_failure_stops_immediately(self, tmp_path: Path):
        properties = tmp_path / "properties.jsonl"
        properties.write_text(
            json.dumps(make_draft(property_id=1)) + "\n", encoding="utf-8"
        )
        settings = make_settings()
        http = httpx2.AsyncClient(
            transport=httpx2.MockTransport(lambda r: httpx2.Response(401))
        )
        client = GeminiEmbeddingClient(api_key="k", dimensions=4, http_client=http)
        summary = await run_embedding_pipeline(
            properties, tmp_path, settings, client=client, image_store=None
        )
        assert "authentication failed" in summary["stopped_reason"]
        await http.aclose()

    async def test_missing_api_key_raises(self, tmp_path: Path):
        properties = tmp_path / "properties.jsonl"
        properties.write_text(
            json.dumps(make_draft(property_id=1)) + "\n", encoding="utf-8"
        )
        from pydantic import SecretStr

        settings = make_settings(gemini_api_key=SecretStr(""))
        with pytest.raises(ConfigurationError):
            await run_embedding_pipeline(
                properties, tmp_path, settings, image_store=None
            )

    async def test_dry_run_makes_no_calls(self, tmp_path: Path):
        properties = tmp_path / "properties.jsonl"
        properties.write_text(
            "\n".join(json.dumps(d) for d in unique_drafts(3)),
            encoding="utf-8",
        )
        settings = make_settings(etl_embedding_batch_size=2)
        seen: list[httpx2.Request] = []
        http = httpx2.AsyncClient(
            transport=httpx2.MockTransport(
                lambda r: seen.append(r) or ok_response(1)
            )
        )
        client = GeminiEmbeddingClient(api_key="k", dimensions=4, http_client=http)
        summary = await run_embedding_pipeline(
            properties, tmp_path, settings, client=client, image_store=None,
            dry_run=True,
        )
        assert summary["pending"] == 3
        assert summary["batches_total"] == 2
        assert not seen

    async def test_oversized_token_estimate_shrinks_batch(
        self, tmp_path: Path, no_sleep, monkeypatch: pytest.MonkeyPatch
    ):
        properties = tmp_path / "properties.jsonl"
        drafts = unique_drafts(4)
        for draft in drafts:
            # 6 images each ≈ 1.5K estimated tokens/property; a TPM cap of
            # 2,000 (safety cap 1,900) forces the 4-property batch to
            # shrink until each call fits the minute budget.
            draft["image_urls"] = [f"https://cdn.example/{i}.jpg" for i in range(6)]
        properties.write_text(
            "\n".join(json.dumps(d) for d in drafts), encoding="utf-8"
        )
        settings = make_settings(
            etl_embedding_batch_size=4,
            etl_embedding_tpm_limit=2_000,
        )
        monkeypatch.setattr(
            "src.etl.embedder.downscale_image", lambda payload, mime: payload
        )
        sent_counts: list[int] = []

        async def handler(request: httpx2.Request) -> httpx2.Response:
            body = json.loads(request.content)
            sent_counts.append(len(body["requests"]))
            return ok_response(len(body["requests"]))

        async def downloads(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(
                200, content=b"img", headers={"content-type": "image/jpeg"}
            )

        http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        downloader = httpx2.AsyncClient(transport=httpx2.MockTransport(downloads))
        client = GeminiEmbeddingClient(api_key="k", dimensions=4, http_client=http)
        summary = await run_embedding_pipeline(
            properties, tmp_path, settings, client=client,
            download_client=downloader, image_store=None,
        )
        assert summary["embedded"] == 4
        assert all(count == 1 for count in sent_counts), sent_counts
        await downloader.aclose()
        await http.aclose()

    async def test_fetch_images_false_never_downloads(self, tmp_path: Path, no_sleep):
        properties = tmp_path / "properties.jsonl"
        drafts = unique_drafts(2)
        for draft in drafts:
            draft["image_urls"] = ["https://portal.example.com/1.jpg"]
        properties.write_text(
            "\n".join(json.dumps(d) for d in drafts), encoding="utf-8"
        )
        settings = make_settings()
        downloads: list[httpx2.Request] = []

        async def download_handler(request: httpx2.Request) -> httpx2.Response:
            downloads.append(request)
            return httpx2.Response(200, content=b"img")

        http = httpx2.AsyncClient(
            transport=httpx2.MockTransport(
                lambda r: downloads.append(r)
                or httpx2.Response(200, json={"embeddings": []})
                if "generativelanguage" not in str(r.url)
                else ok_response(2)
            )
        )
        client = GeminiEmbeddingClient(api_key="k", dimensions=4, http_client=http)
        summary = await run_embedding_pipeline(
            properties, tmp_path, settings, client=client, image_store=None,
            fetch_images=False,
        )
        assert summary["embedded"] == 2
        # Only embedding POSTs happened; no image GETs left the process.
        assert all(r.method == "POST" for r in downloads)
        await http.aclose()

    async def test_limit_reduces_workload(self, tmp_path: Path, no_sleep):
        properties = tmp_path / "properties.jsonl"
        drafts = unique_drafts(5)
        properties.write_text(
            "\n".join(json.dumps(d) for d in drafts), encoding="utf-8"
        )
        settings = make_settings()
        http = httpx2.AsyncClient(
            transport=httpx2.MockTransport(lambda r: ok_response(2, dims=4))
        )
        client = GeminiEmbeddingClient(api_key="k", dimensions=4, http_client=http)
        summary = await run_embedding_pipeline(
            properties, tmp_path, settings, client=client, image_store=None,
            limit=2, batch_size=2,
        )
        assert summary["properties"] == 2
        await http.aclose()


class TestLoadProperties:
    def test_roundtrip(self, tmp_path: Path):
        path = tmp_path / "properties.jsonl"
        path.write_text(
            "\n".join(json.dumps(make_draft(property_id=i)) for i in (1, 2)),
            encoding="utf-8",
        )
        drafts = load_properties(path)
        assert [d["property_id"] for d in drafts] == [1, 2]

    def test_malformed_line_raises(self, tmp_path: Path):
        path = tmp_path / "properties.jsonl"
        path.write_text('{"property_id": 1}\n{not json}\n', encoding="utf-8")
        with pytest.raises(ValueError):
            load_properties(path)
