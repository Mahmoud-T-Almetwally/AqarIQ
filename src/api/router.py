"""API router aggregation (§5, §7) — everything mounts under /api/v1.

    /api/v1/properties…   search tier read path (list, map, facets, …)
    /api/v1/locations…    geospatial hierarchy (tree, boundary, search)
    /api/v1/stats…        precomputed market aggregates
    /api/v1/chat…         the agent: SSE turns, sessions, uploads,
                           report downloads, per-user quotas
    /api/v1/meta          frontend bootstrap (vocabularies, bands)

The internal router is mounted separately (``app.include_router``) —
shared-secret endpoints do not belong to the public versioned surface,
and they stay out of the OpenAPI schema.
"""

from __future__ import annotations

from fastapi import APIRouter

from src.api.chat import router as chat_router
from src.api.locations import router as locations_router
from src.api.meta import router as meta_router
from src.api.properties import router as properties_router
from src.api.stats import router as stats_router

api_router = APIRouter()
api_router.include_router(properties_router)
api_router.include_router(locations_router)
api_router.include_router(stats_router)
api_router.include_router(meta_router)
api_router.include_router(chat_router)

__all__ = ["api_router"]
