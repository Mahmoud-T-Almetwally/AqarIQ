"""Multimodal embedding pipeline — Stage 9 (embedding backfill).

Reads ``data/processed/properties.jsonl`` and embeds every property with
``gemini-embedding-2`` (multimodal: one embedding per property covering
its text AND up to 6 images — the API's per-request image cap). Output is
``data/processed/embeddings.jsonl`` — one line per property::

    {"property_id": 42, "embedding": [0.013, ... 768 floats],
     "model": "gemini-embedding-2", "content_hash": "sha256..."}

Two keys make the backfill replayable, which is the whole point of the
stage design:

* ``property_id`` — the correlation key. ``scripts/seed_db.py`` rebuilds
  properties deterministically each run; it joins vectors back onto the
  new database row ids by this id, so re-seeding never re-embeds.
* ``content_hash`` — the idempotency key (rendered text + image URLs +
  model + dimensions). A property whose embeddable content is unchanged is
  served from ``embeddings_cache.json`` on re-run, so an interrupted
  11,206-property backfill resumes across daily quota windows.

API shape (verified against the v1beta REST reference, Nov 2026):

* ``POST {base}/models/{model}:batchEmbedContents`` with body
  ``{"model": "models/{model}", "requests": [EmbedContentRequest...]}``;
* one property = one ``EmbedContentRequest`` whose parts aggregate (text
  part first, then ``inline_data`` image parts) into ONE embedding;
* ``embedContentConfig.outputDimensionality: 768`` performs the
  Matryoshka truncation (3072 → 768) and the model renormalizes
  truncated vectors itself;
* the response carries ``usageMetadata.promptTokenCount`` (with
  per-modality details) — measured token accounting feeds the TPM pacer;
* images are inline ``base64`` (PNG/JPEG only), 6 per request max, and
  the whole request shares an 8,192-token input cap (6 downscaled photos
  ≈ 1.4K tokens, comfortably inside).

Rate-limit policy — free tier is 100 RPM / 30K TPM / 1K RPD, and every
embedded content in a batch call is conservatively metered as **one
request** against RPM and RPD (Google documents no exemption for the
synchronous batch endpoint; batching amortizes HTTP round-trips only).
Pacing mirrors the proven ``extractor.py`` pattern:

* proactive — a rolling 60s request window enforces RPM, a rolling 60s
  token window fed by ``promptTokenCount`` enforces TPM, and a day
  counter stops the run at ``etl_embedding_daily_request_budget`` (buffer
  under the 1K RPD cap);
* reactive — a 429 is awaited per its Retry-After hint; a long one
  (> 90 s ⇒ daily quota) stops the run gracefully, cache intact, ready
  to resume tomorrow.

Images are fetched from portal URLs (their CDNs, not Gemini's quota),
downscaled to a 512px JPEG via Pillow and cached on disk by URL digest so
re-runs and re-seeds never re-download; a fetch failure degrades that
property to text-only rather than failing the run. Batches are also
byte-budgeted (~12 MiB) so 20 image-heavy properties never produce a
request the gateway would reject.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import random
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse

import httpx2

from src.core.config import Settings
from src.core.exceptions import (
    ConfigurationError,
    LLMAuthError,
    LLMError,
    LLMRateLimitError,
    LLMResponseFormatError,
)
from src.core.logging import get_logger
from src.services.rate_limit import parse_retry_after

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_IMAGES_PER_REQUEST = 6  # API hard cap: "max 6 images per request"
# Downscale long edge: Gemini meters images at (w×h)/768 tokens, so a 512px
# photo ≈ 230 tokens and 6 photos ≈ 1.4K tokens — a 20-property batch stays
# inside the 30K TPM budget instead of tripping it on every call.
MAX_IMAGE_PIXELS = 512  # long-edge downscale target
MAX_IMAGE_BYTES = 2 * 1024 * 1024  # decoded-byte cap before downscale
ALLOWED_IMAGE_MIME = ("image/jpeg", "image/png")  # API accepts PNG/JPEG only
IMAGE_TOKEN_ESTIMATE = 230  # (512×341)/768 ≈ 228, rounded up until measured
TEXT_CHARS_PER_TOKEN = 4  # chars/4 heuristic for the pre-call estimate
MIN_BATCH_TOKEN_ESTIMATE = 200

EMBEDDING_ENDPOINT_SUFFIX = ":batchEmbedContents"
EMBEDDING_FILE = "embeddings.jsonl"
EMBEDDING_SUMMARY_FILE = "embeddings_summary.json"
CONTENT_CACHE_FILE = "embeddings_cache.json"

# Pacing knobs (buffers and retry ceilings; provider limits live in Settings).
RPM_SAFETY = 0.95  # pace against 95% of the RPM limit
TPM_SAFETY = 0.95  # pace against 95% of the TPM limit
INTER_BATCH_GAP_SECONDS = 1.0  # measured spacing between successful calls
RATE_LIMIT_MAX_WAITS = 10  # short 429s awaited per batch before giving up
RATE_LIMIT_WAIT_BUFFER_SECONDS = 0.5
MINUTE_LIMIT_RETRY_AFTER_SECONDS = 90.0  # longer Retry-After ⇒ daily quota
MAX_CONSECUTIVE_BATCH_FAILURES = 5

# Image politeness toward the portal CDNs (their bandwidth, not Gemini's).
IMAGE_FETCH_CONCURRENCY = 4
IMAGE_FETCH_DELAY_SECONDS = 0.25
IMAGE_DOWNLOAD_TIMEOUT = 15.0
IMAGE_DOWNLOAD_RETRIES = 2

# One batchEmbedContents body stays under this size (b64-inflated images).
BATCH_BYTE_BUDGET = 12 * 1024 * 1024
# Cap on what one property's images may add to a request body.
PER_IMAGE_BYTE_BUDGET = 6 * 1024 * 1024

MINUTE_WINDOW_SECONDS = 60.0


# ---------------------------------------------------------------------------
# Text rendering and content identity
# ---------------------------------------------------------------------------


def render_embedding_text(draft: Mapping[str, Any]) -> str:
    """Compose the textual part of a property's embedding input.

    The retrieval corpus is bilingual and gemini-embedding-2 embeds Arabic
    and English in one space, so the *normalized* pipeline text is used
    verbatim (``etl/arabic.py`` already normalized digits and letters
    upstream; re-normalizing here would only drop information). Structured
    facets are rendered as short bilingual fact lines so vector
    neighborhood agrees with the faceted search tier on "3 bedrooms in
    New Cairo" style queries.
    """
    parts: list[str] = []
    if draft.get("title_normalized"):
        parts.append(draft["title_normalized"])
    if draft.get("description_normalized"):
        parts.append(draft["description_normalized"])
    location_bits = [
        draft.get("compound") or "",
        draft.get("city") or "",
        draft.get("governorate") or "",
    ]
    if any(location_bits):
        parts.append("، ".join(bit for bit in location_bits if bit))
    facts: list[str] = []
    if draft.get("property_type"):
        facts.append(f"النوع: {draft['property_type']}")
    if draft.get("developer_name"):
        facts.append(f"المطور: {draft['developer_name']}")
    if draft.get("bedrooms") is not None:
        facts.append(f"غرف النوم: {draft['bedrooms']}")
    if draft.get("bathrooms") is not None:
        facts.append(f"الحمامات: {draft['bathrooms']}")
    if draft.get("size_m2"):
        facts.append(f"المساحة: {draft['size_m2']} م²")
    if draft.get("finishing"):
        facts.append(f"التشطيب: {draft['finishing']}")
    if draft.get("delivery_year") is not None:
        facts.append(f"التسليم: {draft['delivery_year']}")
    if draft.get("price_egp"):
        facts.append(f"السعر: {draft['price_egp']} جنيه")
    features = draft.get("features")
    amenities = features.get("amenities") or [] if isinstance(features, Mapping) else []
    if amenities:
        parts.append("مزايا: " + "، ".join(str(a) for a in amenities))
    if facts:
        parts.append(" | ".join(facts))
    return "\n".join(parts)


def content_hash(
    draft: Mapping[str, Any],
    *,
    model: str,
    dimensions: int,
    max_images: int = MAX_IMAGES_PER_REQUEST,
) -> str:
    """Stable digest of everything that feeds one property's embedding.

    Covers the rendered text, the capped image URL list, the model and the
    output dimensionality — any content or embed-config change invalidates
    the cache entry.
    """
    payload = json.dumps(
        [
            render_embedding_text(draft),
            _image_urls(draft, max_images=max_images),
            model,
            dimensions,
        ],
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _image_urls(
    draft: Mapping[str, Any], max_images: int = MAX_IMAGES_PER_REQUEST
) -> list[str]:
    """HTTP(S) image URLs for a draft, deduplicated and capped."""
    seen: set[str] = set()
    urls: list[str] = []
    for url in draft.get("image_urls") or []:
        if not isinstance(url, str):
            continue
        if url.startswith(("http://", "https://")) and url not in seen:
            seen.add(url)
            urls.append(url)
    return urls[:max_images]


# ---------------------------------------------------------------------------
# Rate-limit accounting
# ---------------------------------------------------------------------------


@dataclass
class EmbeddingBudget:
    """Rolling-window meter for the free-tier embedding quotas.

    Two 60-second rolling windows (requests, tokens) plus a per-run day
    counter. ``record_request`` is charged when a POST attempt is made (a
    429'd attempt was still seen by the server); ``record_tokens`` is
    charged from the response's ``usageMetadata.promptTokenCount`` — or
    an estimate when the response omits usage. ``pace_seconds`` returns
    how long to sleep before the next batch fits every minute budget at
    once (0.0 when it already fits or when the rolling window is empty).
    """

    rpm_limit: int = 100
    tpm_limit: int = 30_000
    rpd_limit: int = 1_000
    _minute_requests: deque[tuple[float, int]] = field(default_factory=deque)
    _minute_tokens: deque[tuple[float, int]] = field(default_factory=deque)
    day_requests: int = 0
    day_tokens: int = 0

    def record_request(self, count: int, now: float) -> None:
        self._minute_requests.append((now, count))
        self.day_requests += count

    def record_tokens(self, count: int, now: float) -> None:
        self._minute_tokens.append((now, count))
        self.day_tokens += count

    def _prune(self, now: float) -> None:
        cutoff = now - MINUTE_WINDOW_SECONDS
        while self._minute_requests and self._minute_requests[0][0] <= cutoff:
            self._minute_requests.popleft()
        while self._minute_tokens and self._minute_tokens[0][0] <= cutoff:
            self._minute_tokens.popleft()

    @property
    def minute_requests(self) -> int:
        return sum(count for _, count in self._minute_requests)

    @property
    def minute_tokens(self) -> int:
        return sum(count for _, count in self._minute_tokens)

    def pace_seconds(self, next_requests: int, next_tokens: int, now: float) -> float:
        """Sleep needed before the next call fits both minute budgets."""
        self._prune(now)
        req_deficit = self.minute_requests + next_requests - self.rpm_limit * RPM_SAFETY
        tok_deficit = self.minute_tokens + next_tokens - self.tpm_limit * TPM_SAFETY
        if req_deficit <= 0 and tok_deficit <= 0:
            return 0.0
        wait_to: list[float] = []
        if req_deficit > 0 and self._minute_requests:
            freed = 0
            for stamp, count in self._minute_requests:
                freed += count
                if freed >= req_deficit:
                    wait_to.append(stamp + MINUTE_WINDOW_SECONDS)
                    break
            else:
                # Even draining the whole window won't cover a single oversized
                # call; wait only until the last recorded request expires.
                wait_to.append(self._minute_requests[-1][0] + MINUTE_WINDOW_SECONDS)
        if tok_deficit > 0 and self._minute_tokens:
            freed = 0
            for stamp, count in self._minute_tokens:
                freed += count
                if freed >= tok_deficit:
                    wait_to.append(stamp + MINUTE_WINDOW_SECONDS)
                    break
            else:
                wait_to.append(self._minute_tokens[-1][0] + MINUTE_WINDOW_SECONDS)
        if not wait_to:
            return 0.0
        return min(MINUTE_WINDOW_SECONDS, max(0.0, max(wait_to) - now))

    def day_budget_exhausted(self, daily_budget: int) -> bool:
        return self.day_requests >= min(daily_budget, self.rpd_limit)

    def snapshot(self) -> dict[str, int]:
        return {
            "minute_requests": self.minute_requests,
            "minute_tokens": self.minute_tokens,
            "day_requests": self.day_requests,
            "day_tokens": self.day_tokens,
        }


# ---------------------------------------------------------------------------
# Persistent caches
# ---------------------------------------------------------------------------


class EmbeddingResultCache:
    """content_hash → embedding result (JSON file, atomically saved per batch).

    Holds empty results for text-less properties too, so they are skipped
    forever instead of re-checked. This is what makes an interrupted
    backfill resume without paying twice for vectors.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._data: dict[str, dict[str, Any]] = {}
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._data = loaded
            except json.JSONDecodeError:
                self._data = {}

    def get(self, key: str) -> dict[str, Any] | None:
        return self._data.get(key)

    def put(self, key: str, value: dict[str, Any]) -> None:
        self._data[key] = value

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.path.with_suffix(".json.tmp")
        temp_path.write_text(
            json.dumps(self._data, separators=(",", ":")),
            encoding="utf-8",
        )
        temp_path.replace(self.path)

    def __len__(self) -> int:
        return len(self._data)


class ImageStore:
    """Disk cache for fetched portal images, keyed by URL digest.

    The frozen-dataset pivot means the same URLs are needed on every
    re-run and re-seed; paying for downloads exactly once is the point.
    Local files are the zero-infrastructure version — ``load``/``save``
    are the seam a Redis or object-lake swap would reimplement.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, url: str) -> Path:
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
        return self.root / digest

    def load(self, url: str) -> bytes | None:
        path = self._path(url)
        if path.exists():
            return path.read_bytes()
        return None

    def save(self, url: str, payload: bytes) -> None:
        path = self._path(url)
        if path.exists():
            return
        with tempfile.NamedTemporaryFile(
            dir=self.root,
            prefix=f"{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
        try:
            tmp_path.replace(path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise


# ---------------------------------------------------------------------------
# Image acquisition (portal CDNs — politeness here, Gemini quota untouched)
# ---------------------------------------------------------------------------


def _mime_for_url(url: str) -> str:
    path = urlparse(url).path.lower()
    if path.endswith(".png"):
        return "image/png"
    return "image/jpeg"  # portals serve .jpg / extension-less CDN paths


def _mime_for_payload(payload: bytes, url: str) -> str:
    """Detect actual image MIME from payload magic bytes, falling back to URL."""
    if payload.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if payload.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    return _mime_for_url(url)


def parse_image_mime(content_type: str | None) -> str | None:
    """Map a download response Content-Type to an embeddable mime, or None."""
    if not content_type:
        return None
    mime = content_type.split(";", 1)[0].strip().lower()
    if mime in ALLOWED_IMAGE_MIME:
        return mime
    if mime == "image/jpg":
        return "image/jpeg"
    return None


def downscale_image(payload: bytes, mime: str) -> bytes | None:
    """Re-encode as a ≤512px JPEG (or pass through PNG/JPEG without Pillow).

    Pillow ships only on the local dev machine (CI and the Render image
    never need it), so without Pillow we pass the bytes through only when
    they already carry an accepted mime and fit the byte cap.
    """
    if len(payload) > MAX_IMAGE_BYTES:
        return None
    try:
        from PIL import Image
    except ImportError:
        return payload if mime in ALLOWED_IMAGE_MIME else None
    try:
        with Image.open(io.BytesIO(payload)) as image:
            image = image.convert("RGB")
            long_edge = max(image.size)
            if long_edge > MAX_IMAGE_PIXELS:
                scale = MAX_IMAGE_PIXELS / long_edge
                image = image.resize(
                    (
                        max(1, round(image.width * scale)),
                        max(1, round(image.height * scale)),
                    )
                )
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=85)
            return buffer.getvalue()
    except Exception:  # noqa: BLE001 - corrupt image, not a run-stopper
        return None


async def fetch_image(
    url: str,
    client: httpx2.AsyncClient,
    semaphore: asyncio.Semaphore,
    store: ImageStore | None,
) -> tuple[str, bytes] | None:
    """Fetch one portal image (cache-first); ``(url, payload)`` or None.

    Failures degrade to text-only for that property: a 403/429 from the
    portal or a corrupt payload never blocks the embedding run.
    """
    if store is not None:
        cached = store.load(url)
        if cached is not None:
            return url, cached
    async with semaphore:
        for attempt in range(IMAGE_DOWNLOAD_RETRIES + 1):
            try:
                response = await client.get(
                    url,
                    headers={
                        "User-Agent": (
                            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                            "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
                        )
                    },
                    follow_redirects=True,
                )
            except httpx2.HTTPError:
                if attempt >= IMAGE_DOWNLOAD_RETRIES:
                    return None
                await asyncio.sleep(1.0 * (attempt + 1))
                continue
            if response.status_code == 200:
                mime = parse_image_mime(response.headers.get("content-type"))
                if mime is None or not response.content:
                    return None
                payload = downscale_image(response.content, mime)
                if payload is None:
                    return None
                if store is not None:
                    store.save(url, payload)
                await asyncio.sleep(IMAGE_FETCH_DELAY_SECONDS * random.random())
                return url, payload
            if response.status_code in (403, 429):
                return None  # portal throttle: degrade, never block the run
            if response.status_code >= 500 and attempt < IMAGE_DOWNLOAD_RETRIES:
                await asyncio.sleep(1.0 * (attempt + 1))
                continue
            return None
    return None


async def fetch_images_for_drafts(
    drafts: list[Mapping[str, Any]],
    client: httpx2.AsyncClient,
    store: ImageStore | None,
    max_images: int,
) -> dict[int, list[tuple[str, bytes]]]:
    """Fetch this batch's images concurrently; keyed by ``property_id``."""
    semaphore = asyncio.Semaphore(IMAGE_FETCH_CONCURRENCY)

    async def _one(property_id: int, url: str) -> tuple[int, tuple[str, bytes] | None]:
        return property_id, await fetch_image(url, client, semaphore, store)

    jobs = [
        asyncio.create_task(_one(int(draft["property_id"]), url))
        for draft in drafts
        for url in _image_urls(draft, max_images)
    ]
    images: dict[int, list[tuple[str, bytes]]] = {}
    for property_id, fetched in await asyncio.gather(*jobs):
        if fetched is not None:
            images.setdefault(property_id, []).append(fetched)
    return images


# ---------------------------------------------------------------------------
# The API client
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BatchEmbedResult:
    """One batchEmbedContents response: vectors in request order + usage."""

    vectors: list[list[float]]
    prompt_tokens: int | None
    text_tokens: int | None
    image_tokens: int | None


class GeminiEmbeddingClient:
    """Async client for ``models/{model}:batchEmbedContents`` (native REST).

    Deliberately thin: request building, response parsing and error
    mapping live here; pacing and budgets live in the pipeline so tests
    can drive both with injected transports (``httpx2.MockTransport``).
    Auth uses the ``x-goog-api-key`` header (the key-transport the
    Generative Language API documents for REST).
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-embedding-2",
        dimensions: int = 768,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        settings: Settings | None = None,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ConfigurationError(
                "GEMINI_API_KEY is not configured",
                details={"missing": ["GEMINI_API_KEY"]},
            )
        self.api_key = api_key.strip()
        self.model = model
        self.dimensions = dimensions
        self.url = (
            f"{base_url.rstrip('/')}/models/{self.model}{EMBEDDING_ENDPOINT_SUFFIX}"
        )
        self._owns_client = http_client is None
        timeout = settings.llm_timeout_seconds if settings else 30.0
        self._client = http_client or httpx2.AsyncClient(timeout=httpx2.Timeout(timeout))

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def batch_embed(
        self, requests: list[dict[str, Any]]
    ) -> BatchEmbedResult:
        """POST one batchEmbedContents call; vectors in request order."""
        payload = {"model": f"models/{self.model}", "requests": requests}
        response = await self._client.post(
            self.url,
            json=payload,
            headers={"x-goog-api-key": self.api_key},
        )
        if response.status_code == 200:
            return self._parse_success(response, len(requests))
        raise self._map_error(response)

    def _parse_success(
        self, response: httpx2.Response, expected: int
    ) -> BatchEmbedResult:
        try:
            data = response.json()
        except ValueError as error:
            raise LLMResponseFormatError(
                "embedding response was not valid JSON",
                details={"model": self.model},
            ) from error
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != expected:
            raise LLMResponseFormatError(
                "embedding response missing or mis-sized embeddings array",
                details={
                    "model": self.model,
                    "expected": expected,
                    "received": len(embeddings) if isinstance(embeddings, list) else None,
                },
            )
        vectors: list[list[float]] = []
        for entry in embeddings:
            values = entry.get("values") if isinstance(entry, dict) else None
            if not isinstance(values, list) or not values:
                raise LLMResponseFormatError(
                    "embedding entry missing values",
                    details={"model": self.model},
                )
            if len(values) != self.dimensions:
                raise LLMResponseFormatError(
                    f"embedding has {len(values)} dimensions, "
                    f"expected {self.dimensions}",
                    details={"model": self.model},
                )
            vectors.append([float(value) for value in values])

        usage = data.get("usageMetadata") or {}
        prompt_tokens = usage.get("promptTokenCount")
        text_tokens: int | None = None
        image_tokens: int | None = None
        details = usage.get("promptTokenDetails")
        if isinstance(details, list):
            for modality in details:
                if not isinstance(modality, dict):
                    continue
                if modality.get("modality") == "TEXT":
                    text_tokens = modality.get("tokenCount")
                elif modality.get("modality") == "IMAGE":
                    image_tokens = modality.get("tokenCount")
        return BatchEmbedResult(
            vectors=vectors,
            prompt_tokens=prompt_tokens if isinstance(prompt_tokens, int) else None,
            text_tokens=text_tokens if isinstance(text_tokens, int) else None,
            image_tokens=image_tokens if isinstance(image_tokens, int) else None,
        )

    def _map_error(self, response: httpx2.Response) -> LLMError:
        status = response.status_code
        if status == 429:
            retry_after = parse_retry_after(response.headers.get("retry-after"))
            return LLMRateLimitError(
                "Gemini embedding rate limit hit",
                retry_after=(
                    max(1, int(retry_after)) if retry_after is not None else None
                ),
            )
        if status in (401, 403):
            return LLMAuthError(
                "Gemini rejected the API key",
                details={"status": status},
            )
        return LLMError(
            f"Gemini embedding endpoint returned {status}",
            details={"status": status, "model": self.model},
        )


# ---------------------------------------------------------------------------
# Batch assembly
# ---------------------------------------------------------------------------


def build_request(
    draft: Mapping[str, Any],
    images: list[tuple[str, bytes]] | None,
    *,
    model: str,
    dimensions: int,
) -> dict[str, Any]:
    """One EmbedContentRequest: text part first, then inline image parts."""
    parts: list[dict[str, Any]] = [{"text": render_embedding_text(draft)}]
    for url, payload in images or []:
        parts.append(
            {
                "inline_data": {
                    "mime_type": _mime_for_payload(payload, url),
                    "data": base64.b64encode(payload).decode("ascii"),
                }
            }
        )
    return {
        "model": f"models/{model}",
        "content": {"parts": parts},
        "embedContentConfig": {"outputDimensionality": dimensions},
    }


def estimate_batch_tokens(
    drafts: list[Mapping[str, Any]], images: dict[int, list[tuple[str, bytes]]]
) -> int:
    """Pre-call token estimate: text heuristic + fixed cost per image.

    ``images`` is keyed by ``property_id`` (the same key the batch loop
    uses), so a chunk and its image map agree even when a batch was
    trimmed by the byte budget.
    """
    total = 0
    for draft in drafts:
        text_tokens = len(render_embedding_text(draft)) // TEXT_CHARS_PER_TOKEN
        image_count = len(images.get(int(draft["property_id"]), []))
        total += max(
            MIN_BATCH_TOKEN_ESTIMATE,
            text_tokens + image_count * IMAGE_TOKEN_ESTIMATE,
        )
    return total


def image_parts_bytes(images: list[tuple[str, bytes]]) -> int:
    """Base64-inflated size one property's images add to the request body."""
    return sum(len(base64.b64encode(payload)) for _, payload in images)


def fit_images(
    images: list[tuple[str, bytes]], byte_cap: int
) -> list[tuple[str, bytes]]:
    """Longest image prefix whose base64 size stays under ``byte_cap``.

    Caps what one property may contribute to a request body so even a
    worst-case property (6 near-2 MiB photos) never produces a call the
    gateway would reject for size.
    """
    total = 0
    kept: list[tuple[str, bytes]] = []
    for pair in images:
        size = len(base64.b64encode(pair[1]))
        if total + size > byte_cap:
            break
        total += size
        kept.append(pair)
    return kept


def batch_prefix_under_budget(
    chunk: list[tuple[int, Mapping[str, Any], str, list[str]]],
    images: dict[int, list[tuple[str, bytes]]],
) -> int:
    """How many of the chunk's items fit one request inside the byte budget.

    At least one item is always taken (its own images are trimmed to the
    budget by :func:`fit_images`); a batch closes early when the next
    property would push the JSON body past ``BATCH_BYTE_BUDGET``. The
    remaining items are handled by the next loop iteration — their images
    are already on disk, so re-fetching is a cache read.
    """
    total = 0
    for take, item in enumerate(chunk, start=1):
        item_bytes = image_parts_bytes(images.get(item[0], []))
        if take > 1 and total + item_bytes > BATCH_BYTE_BUDGET:
            return take - 1
        total += item_bytes
    return len(chunk)


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------


def load_properties(path: Path) -> list[dict[str, Any]]:
    """Read properties.jsonl into ordered drafts (line order = property order)."""
    drafts: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                drafts.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"malformed JSON on line {line_no} of {path}: {error}"
                ) from error
    return drafts


def _export_embeddings(
    drafts: list[dict[str, Any]],
    cache: EmbeddingResultCache,
    output_path: Path,
    *,
    model: str,
    dimensions: int,
    max_images: int,
) -> int:
    """Atomically export all cached vectors in draft order to embeddings.jsonl."""
    records = 0
    temp_path = output_path.with_suffix(".jsonl.tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        for draft in drafts:
            key = content_hash(
                draft,
                model=model,
                dimensions=dimensions,
                max_images=max_images,
            )
            entry = cache.get(key)
            if not entry or not entry.get("embedding"):
                continue
            handle.write(
                json.dumps(
                    {
                        "property_id": draft["property_id"],
                        "embedding": entry["embedding"],
                        "model": entry.get("model", model),
                        "content_hash": key,
                    },
                    ensure_ascii=False,
                )
            )
            handle.write("\n")
            records += 1
    temp_path.replace(output_path)
    return records


async def _sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


async def run_embedding_pipeline(
    properties_path: Path,
    out_dir: Path,
    settings: Settings,
    *,
    client: GeminiEmbeddingClient | None = None,
    download_client: httpx2.AsyncClient | None = None,
    budget: EmbeddingBudget | None = None,
    image_store: ImageStore | None = None,
    batch_size: int | None = None,
    limit: int | None = None,
    dry_run: bool = False,
    fetch_images: bool = True,
) -> dict[str, Any]:
    """Stage 9: embed properties, resume-safe, quota-paced, offline-safe.

    Reads ``properties.jsonl``, batches at ``etl_embedding_batch_size``
    (20), calls ``batchEmbedContents`` per batch (text + up to 6 images
    per property), appends one line per property to ``embeddings.jsonl``
    and mirrors everything into ``embeddings_cache.json``. Unchanged
    content is served from the cache; a long-429 (daily quota), the day
    budget, or ``KeyboardInterrupt`` saves progress cleanly — re-running
    the same command resumes with cached vectors intact.

    Returns the run summary dict (also written to
    ``embeddings_summary.json``).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = EmbeddingResultCache(out_dir / CONTENT_CACHE_FILE)
    drafts = load_properties(properties_path)
    if limit is not None:
        drafts = drafts[:limit]

    model = settings.gemini_embedding_model
    dimensions = settings.embedding_dimensions
    size = batch_size or settings.etl_embedding_batch_size
    max_images = min(settings.etl_max_image_urls, MAX_IMAGES_PER_REQUEST)
    daily_budget = settings.etl_embedding_daily_request_budget
    budget = budget or EmbeddingBudget(
        rpm_limit=settings.etl_embedding_rpm_limit,
        tpm_limit=settings.etl_embedding_tpm_limit,
        rpd_limit=settings.etl_embedding_rpd_limit,
    )

    owns_client = client is None and not dry_run
    if owns_client:
        secret = settings.gemini_api_key
        if secret is None or not secret.get_secret_value().strip():
            raise ConfigurationError(
                "GEMINI_API_KEY is not configured",
                details={"missing": ["GEMINI_API_KEY"]},
            )
        client = GeminiEmbeddingClient(
            api_key=secret.get_secret_value(),
            model=model,
            dimensions=dimensions,
            base_url=settings.gemini_native_base_url,
            settings=settings,
        )

    # --- classify drafts against the cache --------------------------------
    pending: list[tuple[int, Mapping[str, Any], str, list[str]]] = []
    cached_hits = 0
    skipped_no_text = 0
    seen: set[str] = set()
    for draft in drafts:
        key = content_hash(
            draft,
            model=model,
            dimensions=dimensions,
            max_images=max_images,
        )
        if key in seen:
            continue
        seen.add(key)
        if not render_embedding_text(draft).strip():
            skipped_no_text += 1
            cache.put(key, {"embedding": []})  # text-less: skip forever
            continue
        if cache.get(key) is not None:
            cached_hits += 1
            continue
        pending.append(
            (int(draft["property_id"]), draft, key, _image_urls(draft, max_images))
        )

    total_batches = (len(pending) + size - 1) // size
    api_calls = 0
    rate_limit_waits = 0
    pace_waits = 0
    consecutive_failures = 0
    batches_done = 0
    stopped_reason: str | None = None
    new_embeddings = 0

    if dry_run:
        return {
            "model": model,
            "dimensions": dimensions,
            "properties": len(drafts),
            "pending": len(pending),
            "cached": cached_hits,
            "skipped_no_text": skipped_no_text,
            "batches_total": total_batches,
            "batch_size": size,
            "max_images": max_images,
            "stopped_reason": None,
        }

    assert client is not None  # built above unless dry_run
    owns_downloader = download_client is None
    if download_client is None:
        download_client = httpx2.AsyncClient(
            timeout=httpx2.Timeout(IMAGE_DOWNLOAD_TIMEOUT)
        )

    effective_daily_budget = min(daily_budget, budget.rpd_limit)
    logger.info(
        "embedding.start",
        model=model,
        properties=len(drafts),
        cached=cached_hits,
        skipped_no_text=skipped_no_text,
        pending_requests=len(pending),
        daily_budget=effective_daily_budget,
        batches_est=total_batches,
        batch_size=size,
        max_images=max_images,
    )

    i = 0
    try:
        # --- process batches ------------------------------------------------
        while i < len(pending):
            if budget.day_budget_exhausted(daily_budget):
                stopped_reason = (
                    f"daily request budget of {daily_budget} reached — "
                    "re-run tomorrow; cached vectors are kept"
                )
                logger.info(
                    "embedding.stopped",
                    reason="daily_budget_exhausted",
                    remaining_requests=len(pending) - i,
                    day_requests=budget.day_requests,
                )
                break

            chunk = pending[i : i + size]
            chunk_drafts = [item[1] for item in chunk]
            if fetch_images:
                images = await fetch_images_for_drafts(
                    chunk_drafts, download_client, image_store, max_images
                )
            else:
                images = {}
            images = {
                pid: fit_images(pairs, PER_IMAGE_BYTE_BUDGET)
                for pid, pairs in images.items()
            }

            take = batch_prefix_under_budget(chunk, images)
            rpm_cap = max(1, int(budget.rpm_limit * RPM_SAFETY))
            remaining_daily = max(1, effective_daily_budget - budget.day_requests)
            take = min(take, rpm_cap, remaining_daily)
            # Shrink further until the token estimate fits the TPM safety
            # cap: an estimate that alone exceeds the limit would pace
            # forever (nothing has been recorded to age out of the window).
            # A single item is always kept — its estimate is bounded by the
            # request's 8,192-token input cap.
            token_cap = int(budget.tpm_limit * TPM_SAFETY)
            while take > 1 and estimate_batch_tokens(
                [item[1] for item in chunk[:take]], images
            ) > token_cap:
                take -= 1
            chunk = chunk[:take]
            consumed = len(chunk)
            chunk_drafts = chunk_drafts[:consumed]
            requests_payload = [
                build_request(
                    draft,
                    images.get(item[0]),
                    model=model,
                    dimensions=dimensions,
                )
                for item, draft in zip(chunk, chunk_drafts)
            ]

            estimate = estimate_batch_tokens(chunk_drafts, images)
            pace = budget.pace_seconds(consumed, estimate, time.monotonic())
            if pace > 0:
                pace_waits += 1
                actual_wait = pace + RATE_LIMIT_WAIT_BUFFER_SECONDS
                logger.info(
                    "embedding.pace",
                    wait_seconds=round(actual_wait, 1),
                    window_requests=budget.minute_requests,
                    window_tokens=budget.minute_tokens,
                    remaining_requests=len(pending) - i,
                    remaining_daily_budget=max(
                        0, effective_daily_budget - budget.day_requests
                    ),
                )
                await _sleep(actual_wait)

            # The attempt is charged before the POST: a 429'd attempt was
            # still seen (and counted) by the server.
            budget.record_request(consumed, time.monotonic())
            try:
                result = await client.batch_embed(requests_payload)
            except LLMRateLimitError as error:
                retry_after = error.retry_after or 60
                if retry_after > MINUTE_LIMIT_RETRY_AFTER_SECONDS:
                    stopped_reason = (
                        "daily rate limit reached (long Retry-After) — "
                        "re-run tomorrow; cached vectors are kept"
                    )
                    logger.info(
                        "embedding.stopped",
                        reason="daily_rate_limit",
                        retry_after=retry_after,
                        remaining_requests=len(pending) - i,
                    )
                    break
                rate_limit_waits += 1
                if rate_limit_waits > RATE_LIMIT_MAX_WAITS:
                    stopped_reason = (
                        f"{RATE_LIMIT_MAX_WAITS} rate-limit waits in one run"
                    )
                    logger.warning(
                        "embedding.stopped",
                        reason="max_rate_limit_waits",
                        remaining_requests=len(pending) - i,
                    )
                    break
                actual_wait = retry_after + RATE_LIMIT_WAIT_BUFFER_SECONDS
                logger.info(
                    "embedding.rate_limit_wait",
                    wait_seconds=round(actual_wait, 1),
                    attempt=rate_limit_waits,
                    remaining_requests=len(pending) - i,
                    remaining_daily_budget=max(
                        0, effective_daily_budget - budget.day_requests
                    ),
                )
                await _sleep(actual_wait)
                continue  # retry the same chunk (images now disk-cached)
            except LLMAuthError:
                stopped_reason = "authentication failed (check GEMINI_API_KEY)"
                logger.error("embedding.stopped", reason="auth_failed")
                break
            except LLMError:
                consecutive_failures += 1
                logger.warning(
                    "embedding.batch_failed",
                    batch=batches_done,
                    consecutive=consecutive_failures,
                    remaining_requests=len(pending) - i,
                )
                if consecutive_failures >= MAX_CONSECUTIVE_BATCH_FAILURES:
                    stopped_reason = (
                        f"{MAX_CONSECUTIVE_BATCH_FAILURES} consecutive batch failures"
                    )
                    break
                i += consumed
                continue

            consecutive_failures = 0
            api_calls += 1
            measured = result.prompt_tokens or estimate
            budget.record_tokens(measured, time.monotonic())

            for (property_id, _draft, key, _urls), vector in zip(chunk, result.vectors):
                embedding = [round(value, 6) for value in vector]
                cache.put(
                    key,
                    {
                        "property_id": property_id,
                        "embedding": embedding,
                        "model": model,
                    },
                )
                new_embeddings += 1
            cache.save()
            batches_done += 1
            i += consumed
            logger.info(
                "embedding.batch_done",
                batch=batches_done,
                batch_items=consumed,
                embedded=new_embeddings,
                remaining_requests=len(pending) - i,
                remaining_daily_budget=max(
                    0, effective_daily_budget - budget.day_requests
                ),
                day_requests=budget.day_requests,
                day_tokens=budget.day_tokens,
            )
            if INTER_BATCH_GAP_SECONDS and i < len(pending):
                await _sleep(INTER_BATCH_GAP_SECONDS)
    except (KeyboardInterrupt, asyncio.CancelledError):
        stopped_reason = (
            "interrupted by user — progress saved; re-run to resume"
        )
        logger.warning(
            "embedding.interrupted",
            embedded=new_embeddings,
            remaining_requests=len(pending) - i,
            day_requests=budget.day_requests,
        )
        raise
    finally:
        if owns_downloader:
            await download_client.aclose()
        if owns_client and client is not None:
            await client.aclose()

        # Persist cache and export embeddings.jsonl even on early stop / interrupt.
        cache.save()
        records = _export_embeddings(
            drafts,
            cache,
            out_dir / EMBEDDING_FILE,
            model=model,
            dimensions=dimensions,
            max_images=max_images,
        )
        summary = {
            "model": model,
            "dimensions": dimensions,
            "properties": len(drafts),
            "embedded": new_embeddings,
            "cached": cached_hits,
            "skipped_no_text": skipped_no_text,
            "records_written": records,
            "remaining_requests": len(pending) - i,
            "batches_done": batches_done,
            "batches_total": total_batches,
            "api_calls": api_calls,
            "day_requests": budget.day_requests,
            "day_tokens": budget.day_tokens,
            "rate_limit_waits": rate_limit_waits,
            "pace_waits": pace_waits,
            "stopped_reason": stopped_reason,
        }
        summary_path = out_dir / EMBEDDING_SUMMARY_FILE
        summary_tmp = summary_path.with_suffix(".json.tmp")
        summary_tmp.write_text(
            json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8"
        )
        summary_tmp.replace(summary_path)
        logger.info("embedding_pipeline_complete", **summary)

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """CLI entry: ``python -m src.etl.embedder`` (see ``--help``)."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Stage 9 — multimodal embedding backfill (gemini-embedding-2)"
    )
    parser.add_argument(
        "--properties",
        type=Path,
        default=Path("data/processed/properties.jsonl"),
        help="properties.jsonl from the ETL pipeline",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output directory (default: the properties file's parent)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=None, help="items per batchEmbedContents call"
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="embed at most N properties (smoke runs)"
    )
    parser.add_argument(
        "--no-images", action="store_true", help="text-only embedding (skips downloads)"
    )
    parser.add_argument(
        "--image-cache",
        type=Path,
        default=Path("data/processed/image_cache"),
        help="portal image disk-cache directory",
    )
    parser.add_argument("--dry-run", action="store_true", help="plan only, no calls")
    args = parser.parse_args(argv)

    from src.core.config import get_settings

    settings = get_settings()
    out_dir = args.out or args.properties.parent

    if (
        not args.dry_run
        and (
            settings.gemini_api_key is None
            or not settings.gemini_api_key.get_secret_value().strip()
        )
    ):
        logger.error("embedding_tier_skipped", reason="GEMINI_API_KEY not set")
        return 2

    image_store = None if args.no_images else ImageStore(args.image_cache)
    try:
        summary = asyncio.run(
            run_embedding_pipeline(
                args.properties,
                out_dir,
                settings,
                batch_size=args.batch_size,
                limit=args.limit,
                image_store=image_store,
                fetch_images=not args.no_images,
                dry_run=args.dry_run,
            )
        )
    except KeyboardInterrupt:
        print(
            "interrupted: progress saved to cache and embeddings.jsonl; "
            "re-run to resume",
            file=sys.stderr,
        )
        return 130

    if args.dry_run:
        print(
            f"dry-run: {summary['pending']} pending, "
            f"{summary['cached']} cached, {summary['skipped_no_text']} text-less, "
            f"{summary['batches_total']} batches of ≤ {summary['batch_size']}"
        )
        return 0
    print(
        f"embeddings: {summary['embedded']} embedded, {summary['cached']} cached, "
        f"{summary['skipped_no_text']} skipped (no text), "
        f"{summary['api_calls']} API calls, "
        f"{summary['records_written']} records written"
    )
    if summary["stopped_reason"]:
        print(f"stopped early: {summary['stopped_reason']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())