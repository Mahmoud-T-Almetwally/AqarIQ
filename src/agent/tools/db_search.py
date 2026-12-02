"""db_search — the structured property search tool (§4 Layer 2).

The whole tool is a thin projection: :class:`Criteria` (the state's
loose slot dict) → :class:`~src.db.search.PropertySearchFilters` (the
one validated filter contract behind the read API) → the existing,
Redis-cached :class:`~src.db.repositories.properties.PropertiesRepository`.
No new SQL, no new cache keys — the agent's carousel and the listing
page hit the same cache entry for the same filters, which is exactly
the free-tier point of one filter contract (§2 Tier 3).

The result dict carries both the carousel payload (items + total + the
canonical query string for the "see all" click-through) and the raw
filter set for sibling tools (chart_gen aggregates over the same
filters; report_gen cites the same total).
"""

from __future__ import annotations

from typing import Any
from collections.abc import Mapping

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.agent.state import AgentState
from src.agent.tools.base import ToolContext, register_tool
from src.core.exceptions import DatabaseError
from src.core.logging import get_logger
from src.db.repositories.properties import PropertiesRepository
from src.db.search import (
    FINISHINGS,
    MAX_MULTI_VALUES,
    PROPERTY_TYPES,
    PropertySearchFilters,
)

logger = get_logger(__name__)

TOOL_NAME = "db_search"

# How many cards ride in one carousel (the envelope caps at 50; six is
# the conversational sweet spot and keeps SSE frames small).
CAROUSEL_LIMIT = 6


def build_filters(
    criteria: Mapping[str, Any], *, limit: int = CAROUSEL_LIMIT
) -> PropertySearchFilters:
    """Project loose criteria onto the validated filter contract.

    Invalid values are *dropped, not fatal* — the criteria state
    accumulates user words, and a nonsense compound name must not 422
    the whole chat turn. Only structurally valid slots survive; the
    vocabulary validators inside ``PropertySearchFilters`` handle the
    rest (its ``extra="ignore"`` config drops unknown keys).
    """
    payload: dict[str, Any] = {}
    if criteria.get("budget_min_egp") is not None:
        payload["price_min"] = criteria["budget_min_egp"]
    if criteria.get("budget_max_egp") is not None:
        payload["price_max"] = criteria["budget_max_egp"]

    types = [t for t in (criteria.get("property_types") or []) if t in PROPERTY_TYPES]
    if types:
        payload["property_type"] = types[:MAX_MULTI_VALUES]

    if criteria.get("bedrooms_min") is not None:
        payload["bedrooms_min"] = criteria["bedrooms_min"]
    if criteria.get("bedrooms_max") is not None:
        payload["bedrooms_max"] = criteria["bedrooms_max"]

    # Long-tail slots (M6): bathrooms, size, delivery year, down
    # payment — each a first-class filter-contract field, so the
    # projection is a straight copy of the sanitized values.
    if criteria.get("bathrooms_min") is not None:
        payload["bathrooms_min"] = criteria["bathrooms_min"]
    if criteria.get("bathrooms_max") is not None:
        payload["bathrooms_max"] = criteria["bathrooms_max"]
    if criteria.get("size_min_m2") is not None:
        payload["size_min_m2"] = criteria["size_min_m2"]
    if criteria.get("size_max_m2") is not None:
        payload["size_max_m2"] = criteria["size_max_m2"]
    if criteria.get("delivery_year_min") is not None:
        payload["delivery_year_min"] = criteria["delivery_year_min"]
    if criteria.get("delivery_year_max") is not None:
        payload["delivery_year_max"] = criteria["delivery_year_max"]
    if criteria.get("down_payment_max_egp") is not None:
        payload["down_payment_max"] = criteria["down_payment_max_egp"]

    # Location slots: compounds/cities/governorates arrive as display
    # names; the filter contract accepts both key and display forms and
    # normalizes them the same way the read API does.
    for slot, field in (
        ("compounds", "compounds"),
        ("cities", "cities"),
        ("governorates", "governorates"),
    ):
        values = [v for v in (criteria.get(slot) or []) if isinstance(v, str)]
        if values:
            payload[field] = values[:MAX_MULTI_VALUES]

    if criteria.get("resale") is not None:
        payload["resale"] = criteria["resale"]
    if criteria.get("payment_scheme"):
        payload["payment_scheme"] = list(criteria["payment_scheme"])
    if criteria.get("finishing"):
        payload["finishing"] = [
            f for f in criteria["finishing"] if f in FINISHINGS
        ]

    payload["limit"] = max(1, min(int(limit), 50))
    payload["offset"] = int(criteria.get("_offset", 0) or 0)
    return PropertySearchFilters.model_validate(payload)


def _to_query_params(filters: PropertySearchFilters) -> dict[str, Any]:
    """The carousel's "see all results" link: canonical query params.

    Uses the same ``model_dump(exclude_defaults=True)`` semantics as the
    cache key, so the link is both stable and minimal.
    """
    return filters.model_dump(mode="json", exclude_defaults=True)


def _card_from_summary(item: Mapping[str, Any]) -> dict[str, Any]:
    """Repository summary row → carousel card (one shape, both paths)."""
    location = item.get("location") or {}
    return {
        "id": item.get("id"),
        "property_type": item.get("property_type"),
        "title": item.get("title"),
        "size_m2": item.get("size_m2"),
        "bedrooms": item.get("bedrooms"),
        "bathrooms": item.get("bathrooms"),
        "price_egp": item.get("price_egp"),
        "price_per_m2": item.get("price_per_m2"),
        "image_urls": (item.get("image_urls") or [])[:3],
        "amenities": (item.get("amenities") or [])[:6],
        "compound": location.get("compound"),
        "city": location.get("city"),
        "governorate": location.get("governorate"),
        "listing_count": item.get("listing_count", 0),
        "href": f"/api/v1/properties/{item.get('id')}",
    }


def _session_or_raise(context: ToolContext) -> async_sessionmaker[AsyncSession]:
    if context.session_factory is None:
        raise DatabaseError(
            "Search is unavailable (database not configured).",
            details={"tool": TOOL_NAME},
        )
    return context.session_factory


@register_tool(TOOL_NAME)
async def db_search(
    context: ToolContext, state: AgentState, arguments: Mapping[str, Any]
) -> dict[str, Any]:
    """Run the property search for the session's criteria."""
    factory = _session_or_raise(context)
    filters = build_filters(
        state.criteria.model_dump(), limit=int(arguments.get("limit", CAROUSEL_LIMIT))
    )

    async with factory() as session:
        repo = PropertiesRepository(
            session,
            redis=context.redis,
            cache_version=context.cache_version,
        )
        items, total = await repo.search(filters)

    cards = [_card_from_summary(item) for item in items]
    result: dict[str, Any] = {
        "tool": TOOL_NAME,
        "items": cards,
        "total": total,
        "query": _to_query_params(filters),
        "filters": filters.model_dump(mode="json", exclude_defaults=True),
    }
    # Sibling tools (chart_gen, report_gen) reuse the exact filter set;
    # the carousel items feed the price-bands histogram.
    context.shared["last_filters"] = result["filters"]
    context.shared["last_total"] = total
    context.shared["last_carousel_items"] = cards
    return result


__all__ = ["TOOL_NAME", "build_filters", "db_search"]
