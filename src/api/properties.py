"""Properties router — the search API (§5: ``/api/v1/properties``).

One Pydantic model, :class:`~src.db.search.PropertySearchFilters`, backs
every endpoint: FastAPI binds it from the query string (validated,
Arabic-normalized, range-checked — the docs come from the field metadata
in ``src/db/search.py``), and the repository executes it through the
query builders. Endpoints:

* ``GET /properties`` — the listing pane (paginated cards).
* ``GET /properties/map`` — GeoJSON for the map pane.
* ``GET /properties/facets`` — disjunctive facet counts.
* ``GET /properties/price-stats`` — the number line for the price slider.
* ``GET /properties/count`` — total only (cheapest badge poll).
* ``GET /properties/developers`` — developer name autocomplete.
* ``GET /properties/{property_id}`` — detail with every underlying ad.

Route order matters: the static suffixes (``/map``, ``/facets``, …) are
declared *before* ``/{property_id}`` so FastAPI matches them first.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query

from src.api.deps import PropertiesRepoDep
from src.api.schemas import (
    DeveloperSuggestion,
    FacetValue,
    FacetsResponse,
    MapResponse,
    Pagination,
    PriceStats,
    PropertyDetail,
    PropertyListResponse,
    PropertySummary,
)
from src.db.search import PropertySearchFilters

router = APIRouter(prefix="/properties", tags=["properties"])

# The single search contract, bound from the query string. Every field's
# constraints and description live on the model — one source of truth.
FiltersDep = Annotated[PropertySearchFilters, Query()]


def _unpaginated(filters: PropertySearchFilters) -> PropertySearchFilters:
    """Facets/stats/count ignore pagination knobs (a count never needs
    LIMIT/OFFSET; the builders would apply them otherwise)."""
    return filters.model_copy(update={"limit": 1, "offset": 0})


@router.get("", response_model=PropertyListResponse)
async def list_properties(
    repo: PropertiesRepoDep,
    filters: FiltersDep,
) -> PropertyListResponse:
    """The listing pane: property cards matching every active filter."""
    items, total = await repo.search(filters)
    return PropertyListResponse(
        items=[PropertySummary.model_validate(item) for item in items],
        pagination=Pagination(
            total=total, limit=filters.limit, offset=filters.offset
        ),
    )


@router.get("/map", response_model=MapResponse)
async def map_properties(
    repo: PropertiesRepoDep,
    filters: FiltersDep,
) -> MapResponse:
    """The map pane: GeoJSON FeatureCollection of located matches."""
    features, total = await repo.map_search(filters)
    next_offset = filters.offset + filters.limit
    return MapResponse.model_validate(
        {
            "features": features,
            "total": total,
            "limit": filters.limit,
            "offset": filters.offset,
            "next_offset": next_offset if next_offset < total else None,
        }
    )


@router.get("/facets", response_model=FacetsResponse)
async def property_facets(
    repo: PropertiesRepoDep,
    filters: FiltersDep,
) -> FacetsResponse:
    """Disjunctive facet counts: each facet computed without its own
    filter but with all the others, so selecting a value never zeroes
    its siblings."""
    facet_filters = _unpaginated(filters)
    buckets = await repo.facets(facet_filters)
    total = await repo.count(facet_filters)
    return FacetsResponse(
        total=total,
        **{
            name: [FacetValue(value=value, count=count) for value, count in values]
            for name, values in buckets.items()
        },
    )


@router.get("/price-stats", response_model=PriceStats)
async def property_price_stats(
    repo: PropertiesRepoDep,
    filters: FiltersDep,
) -> PriceStats:
    """Price distribution for the current filter set — the slider bounds."""
    return PriceStats.model_validate(await repo.price_stats(_unpaginated(filters)))


@router.get("/count", response_model=Pagination)
async def property_count(
    repo: PropertiesRepoDep,
    filters: FiltersDep,
) -> Pagination:
    """Total matches only (the map badge's cheapest poll)."""
    return Pagination(
        total=await repo.count(_unpaginated(filters)),
        limit=filters.limit,
        offset=filters.offset,
    )


@router.get("/developers", response_model=list[DeveloperSuggestion])
async def developer_autocomplete(
    repo: PropertiesRepoDep,
    prefix: Annotated[str, Query(min_length=1, max_length=80)],
) -> list[DeveloperSuggestion]:
    """Developer name autocomplete (escaped prefix match + counts)."""
    return [
        DeveloperSuggestion.model_validate(row)
        for row in await repo.developer_autocomplete(prefix)
    ]


@router.get("/{property_id}", response_model=PropertyDetail)
async def property_detail(
    repo: PropertiesRepoDep,
    property_id: int,
) -> PropertyDetail:
    """Full property detail with every underlying broker ad."""
    return PropertyDetail.model_validate(await repo.get_detail(property_id))


__all__ = ["router"]
