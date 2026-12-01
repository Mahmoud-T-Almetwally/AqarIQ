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
    """Embeds one query string (the chat-side embedding seam).

    Wraps the ETL embedder's thin client (same endpoint, same auth,
    same dimension contract) with chat-side semantics: single request,
    no pacing loop (one call per semantic search, not a batch pipeline).
    """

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
        if self._client is None:
            return None
        try:
            result = await self._client.batch_embed(
                [
                    {
                        "model": f"models/{self._client.model}",
                        "content": {"parts": [{"text": text}]},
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

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()


async def hybrid_search(
    context: ToolContext,
    query: str,
    *,
    embedder: QueryEmbedder | None,
    limit: int = RESULT_LIMIT,
) -> dict[str, Any]:
    """Run both legs + fusion; returns the semantic result payload."""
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
    if embedder is not None:
        vector = await embedder.embed(query)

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
            return {"items": [], "total": 0, "query": query, "legs": {"text": len(text_leg), "vector": len(vector_leg)}}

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
        "vector_enabled": vector is not None,
    }


@register_tool(TOOL_NAME)
async def semantic_search(
    context: ToolContext, state: AgentState, arguments: Mapping[str, Any]
) -> dict[str, Any]:
    """Hybrid search over the session's last message (or explicit query)."""
    last = state.history[-1].content if state.history else ""
    query = str(arguments.get("query") or last)
    embedder: QueryEmbedder | None = context.shared.get("query_embedder")
    result = await hybrid_search(context, query, embedder=embedder)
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
