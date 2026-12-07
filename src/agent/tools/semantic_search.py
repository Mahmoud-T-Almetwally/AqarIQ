"""semantic_search — hybrid vector + full-text retrieval (§4 Layer 3).

Lifestyle queries ("a quiet place for newlyweds", "وحدة بإطلالة بحر")
match by *meaning*, not keywords: the query is embedded with the same
multimodal embedding model (and the same 768-dim Matryoshka
truncation) as the stored properties, then fused with the full-text leg
via reciprocal rank fusion (:func:`~src.db.search.reciprocal_rank_fusion`).

Free-tier posture:

* the query embedding is **one** ``embedContent`` call per semantic
  search (the 1K-RPD embedding budget's chat-side share — §4 Layer 3
  explicitly reserved 100 RPD of headroom for it);
* both retrieval legs are indexed reads (HNSW halfvec, GIN tsvector);
  fusion is a pure Python function over at most 100+100 candidates;
* when no embedding credentials exist, the tool degrades to the
  full-text leg alone (RRF over one list = that list's ranking) —
  semantic search still answers, just without the vector signal.

Image-reference search (upload a photo → similar units) is Phase 5;
this tool's ``embed_query`` seam accepts image parts already, so the
upload path plugs in without touching the fusion logic.
"""

from __future__ import annotations

from typing import Any
from collections.abc import Mapping

import httpx2

from src.agent.state import AgentState
from src.agent.tools.base import ToolContext, register_tool
from src.core.config import Settings
from src.core.exceptions import ConfigurationError, LLMError
from src.core.logging import get_logger
from src.db.search import (
    build_semantic_candidates_select,
    build_semantic_vector_select,
    reciprocal_rank_fusion,
)
from src.etl.arabic import normalize_text
from src.etl.embedder import GeminiEmbeddingClient

logger = get_logger(__name__)

TOOL_NAME = "semantic_search"

# Candidate legs' depth (before fusion); 100 per leg is the RRF sweet
# spot — deep enough that both legs can contribute, shallow enough that
# the HNSW probe stays cheap on a 0.1-CPU compute.
CANDIDATE_LIMIT = 100

# Final result count (the carousel page).
RESULT_LIMIT = 6


class QueryEmbedder:
    """Embeds one query string plus optional inline images (the chat-side
    multimodal embedding seam).

    Wraps the ETL embedder's thin client (same endpoint, same auth,
    same dimension contract) with chat-side semantics: single request,
    no pacing loop (one call per semantic search, not a batch pipeline).
    Image-reference search (upload a photo → similar units) rides the
    same call: ``inline_data`` parts follow the text part, exactly the
    shape the ETL's ``build_request`` produces for property images.
    """

    # Chat-side image budget per embedding call: attachments are capped
    # at 3 per message (MAX_CHAT_ATTACHMENTS) and the API accepts
    # ≤2 MiB each; 3 inline images stay well inside one request.
    MAX_IMAGE_PARTS = 3

    def __init__(self, client: GeminiEmbeddingClient | None) -> None:
        self._client = client

    @classmethod
    def from_settings(
        cls, settings: Settings, *, http_client: httpx2.AsyncClient | None = None
    ) -> QueryEmbedder:
        """Build from settings; ``None`` client when unconfigured.

        Uses the first Gemini key (query embedding is one call per
        search — rotation buys nothing here; the pool's gemini ring is
        a chat-completions concern).
        """
        keys = settings.gemini_key_values
        if not keys:
            return cls(None)
        try:
            client = GeminiEmbeddingClient(
                api_key=keys[0],
                model=settings.gemini_embedding_model,
                dimensions=settings.embedding_dimensions,
                base_url=settings.gemini_native_base_url,
                settings=settings,
                http_client=http_client,
            )
        except ConfigurationError:
            return cls(None)
        return cls(client)

    async def embed(self, text: str) -> list[float] | None:
        """The query's vector, or ``None`` when embedding is
        unavailable (no credentials / provider trouble) — the caller
        falls back to the text leg alone."""
        return await self.embed_parts([{"text": text}])

    async def embed_parts(
        self, parts: list[dict[str, Any]]
    ) -> list[float] | None:
        """Embed one content payload (text part first, then optional
        ``inline_data`` image parts); ``None`` when embedding is
        unavailable — the caller falls back to the text leg alone."""
        if self._client is None or not parts:
            return None
        try:
            result = await self._client.batch_embed(
                [
                    {
                        "model": f"models/{self._client.model}",
                        "content": {"parts": parts},
                        "embedContentConfig": {
                            "outputDimensionality": self._client.dimensions
                        },
                    }
                ]
            )
            return result.vectors[0] if result.vectors else None
        except LLMError as error:
            logger.warning(
                "semantic.query_embed_failed",
                error_code=error.code,
                fallback="text_only",
            )
            return None

    @classmethod
    def image_part(
        cls, payload: bytes, *, mime_type: str
    ) -> dict[str, Any] | None:
        """One ``inline_data`` part for raw image bytes, or ``None``
        when the mime is not embeddable (the API accepts PNG/JPEG only
        — WebP uploads convert on the fly, PDFs are not images)."""
        import base64

        from src.etl.embedder import ALLOWED_IMAGE_MIME, downscale_image

        if mime_type not in ALLOWED_IMAGE_MIME:
            return None
        # Downscale to the same 512px budget the ETL uses (token cost
        # (w×h)/768); corrupt payloads return None — never a run-stopper.
        scaled = downscale_image(payload, mime_type)
        if scaled is None:
            return None
        return {
            "inline_data": {
                "mime_type": mime_type,
                "data": base64.b64encode(scaled).decode("ascii"),
            }
        }

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()


# Attachment descriptors' extension → embeddable mime (the lake key's
# own ext, stored on the message row). WebP is deliberately absent: the
# embedding API accepts PNG/JPEG only, same as the ETL image path.
_EXT_TO_MIME: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
}


async def _read_attachment_bytes(
    context: ToolContext, key: str
) -> bytes | None:
    """One attachment's raw bytes, or ``None`` when unreadable.

    Two key shapes exist: ``local://<ticket><ext>`` (the no-lake dev
    fallback — bytes live in the API layer's process-local registry)
    and lake keys (``chat/<user>/<ticket><ext>.gz`` — gzipped at write,
    decompressed by ``get_bytes_gz``). Importing the registry lazily
    keeps the tool → API dependency at function scope (the layering
    rule: api → graph → tools → db, never tools → api at import time).
    """
    if key.startswith("local://"):
        from src.api.chat import _LOCAL_UPLOADS

        ticket = key[len("local://") :].split(".")[0]
        entry = _LOCAL_UPLOADS.get(ticket)
        if entry is None:
            return None
        body = entry.get("body")
        return bytes(body) if isinstance(body, (bytes, bytearray)) else None

    storage = context.shared.get("storage")
    if storage is None:
        return None
    payload = await storage.get_bytes_gz(key)
    return payload


async def _attachment_parts(
    context: ToolContext,
    embedder: QueryEmbedder,
    attachments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Image attachments → ``inline_data`` parts (≤ MAX_IMAGE_PARTS).

    Reads each file (lake keys decompressed, local dev keys from the
    process registry — see :func:`_read_attachment_bytes`). Returns an
    empty list when nothing is embeddable (no images / files unreadable)
    — the caller embeds text alone, never a failed turn. PDF and WebP
    attachments are skipped: the embedding API accepts PNG/JPEG only.
    """
    parts: list[dict[str, Any]] = []
    for descriptor in attachments:
        if len(parts) >= QueryEmbedder.MAX_IMAGE_PARTS:
            break
        if not isinstance(descriptor, Mapping):
            continue
        ext = str(descriptor.get("ext") or "")
        mime = _EXT_TO_MIME.get(ext.lower())
        key = str(descriptor.get("key") or "")
        if mime is None or not key:
            continue
        try:
            payload = await _read_attachment_bytes(context, key)
        except Exception as error:  # noqa: BLE001 - one bad file, not a dead turn
            logger.warning(
                "semantic.attachment_read_failed",
                key=key[:80],
                error=str(error)[:120],
            )
            continue
        if payload is None:
            logger.warning("semantic.attachment_unreadable", key=key[:80])
            continue
        part = QueryEmbedder.image_part(payload, mime_type=mime)
        if part is not None:
            parts.append(part)
    return parts


async def hybrid_search(
    context: ToolContext,
    query: str,
    *,
    embedder: QueryEmbedder | None,
    limit: int = RESULT_LIMIT,
    attachments: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run both legs + fusion; returns the semantic result payload.

    ``attachments`` (the message row's resolved ``attached_files``
    descriptors): image files are fetched from storage (decompressed on
    read — the lake stores them gzipped) and embedded as inline parts
    alongside the query text, powering image-reference search ("units
    like this photo"). Non-image files are skipped — the embedding
    model is multimodal over text+image only. Any fetch or embed
    trouble degrades to the text-only embedding, never a failed turn.
    """
    from src.db.models import Location, Property
    from sqlalchemy import select

    if context.session_factory is None:
        from src.core.exceptions import DatabaseError

        raise DatabaseError(
            "Semantic search is unavailable (database not configured).",
            details={"tool": TOOL_NAME},
        )

    normalized = normalize_text(query) or query
    vector: list[float] | None = None
    embed_legs = {"text": False, "images": 0}
    if embedder is not None:
        parts = await _attachment_parts(context, embedder, attachments or [])
        vector = await embedder.embed_parts([{"text": query}] + parts)
        embed_legs = {"text": vector is not None, "images": len(parts)}

    async with context.session_factory() as session:
        text_rows = (
            await session.execute(
                build_semantic_candidates_select(normalized, limit=CANDIDATE_LIMIT)
            )
        ).all()
        text_leg = [(int(r[0]), float(r[1] or 0.0)) for r in text_rows]

        vector_leg: list[tuple[int, float]] = []
        if vector is not None:
            vec_rows = (
                await session.execute(
                    build_semantic_vector_select(vector, limit=CANDIDATE_LIMIT)
                )
            ).all()
            vector_leg = [(int(r[0]), float(r[1] or 0.0)) for r in vec_rows]

        fused = reciprocal_rank_fusion(
            text_leg, vector_leg, limit=max(limit, CANDIDATE_LIMIT)
        )
        if not fused:
            return {
                "items": [], "total": 0, "query": query,
                "legs": {"text": len(text_leg), "vector": len(vector_leg)},
                "embed": dict(embed_legs),
                "vector_enabled": vector is not None,
            }

        top_ids = [pid for pid, _score in fused[:limit]]
        # Fetch the cards for the fused top ids (one indexed read).
        rows = (
            await session.execute(
                select(Property, Location)
                .join(Location, Property.location_id == Location.id)
                .where(Property.id.in_(top_ids))
            )
        ).all()
        by_id = {prop.id: (prop, loc) for prop, loc in rows}
        items = []
        for pid, score in fused[:limit]:
            pair = by_id.get(pid)
            if pair is None:
                continue
            prop, loc = pair
            items.append(
                {
                    "id": prop.id,
                    "property_type": prop.property_type,
                    "title": prop.title_normalized,
                    "size_m2": (
                        format(prop.size_m2.normalize(), "f")
                        if prop.size_m2 is not None
                        else None
                    ),
                    "bedrooms": prop.bedrooms,
                    "bathrooms": prop.bathrooms,
                    "price_egp": (
                        format(prop.price_egp.normalize(), "f")
                        if prop.price_egp is not None
                        else None
                    ),
                    "image_urls": (prop.image_urls or [])[:3],
                    "amenities": (prop.features or {}).get("amenities", [])[:6],
                    "compound": loc.compound,
                    "city": loc.city,
                    "governorate": loc.governorate,
                    "listing_count": 0,
                    "href": f"/api/v1/properties/{prop.id}",
                    "score": round(score, 6),
                }
            )

    return {
        "tool": TOOL_NAME,
        "items": items,
        "total": len(items),
        "query": query,
        "legs": {"text": len(text_leg), "vector": len(vector_leg)},
        "embed": dict(embed_legs),
        "vector_enabled": vector is not None,
    }


@register_tool(TOOL_NAME)
async def semantic_search(
    context: ToolContext, state: AgentState, arguments: Mapping[str, Any]
) -> dict[str, Any]:
    """Hybrid search over the session's last message (or explicit query).

    The turn's resolved attachments (the API layer stashes them on
    ``context.shared['attachments']``) ride along: image files become
    inline embedding parts, so "find units like this photo" embeds the
    photo next to the query text.
    """
    last = state.history[-1].content if state.history else ""
    query = str(arguments.get("query") or last)
    embedder: QueryEmbedder | None = context.shared.get("query_embedder")
    attachments: list[dict[str, Any]] | None = context.shared.get(
        "attachments"
    )
    result = await hybrid_search(
        context, query, embedder=embedder, attachments=attachments
    )
    context.shared["last_semantic"] = result
    context.shared["last_carousel_items"] = result["items"]
    return result


__all__ = [
    "CANDIDATE_LIMIT",
    "QueryEmbedder",
    "RESULT_LIMIT",
    "TOOL_NAME",
    "hybrid_search",
    "semantic_search",
]
