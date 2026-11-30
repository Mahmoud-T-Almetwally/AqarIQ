"""Locations router — the geospatial hierarchy (§2 ``locations``).

* ``GET /locations/tree`` — the full Governorate → City → Compound
  drill-down with property counts (one request configures every
  dropdown; cached in Redis for an hour).
* ``GET /locations/search`` — typeahead over normalized keys with
  pg_trgm similarity (typo tolerance, §2).
* ``GET /locations/{location_id}`` — one row with centroid + counts.
* ``GET /locations/{location_id}/boundary`` — the compound polygon as
  GeoJSON, drawn on the map when a compound is selected.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query

from src.api.deps import LocationsRepoDep
from src.api.schemas import (
    BoundaryResponse,
    LocationAutocompleteItem,
    LocationDetail,
    LocationTreeResponse,
)

router = APIRouter(prefix="/locations", tags=["locations"])


@router.get("/tree", response_model=LocationTreeResponse)
async def location_tree(repo: LocationsRepoDep) -> LocationTreeResponse:
    """The full location drill-down (cached; ~130 rows, changes only on
    re-seed)."""
    return LocationTreeResponse.model_validate(await repo.tree())


@router.get("/search", response_model=list[LocationAutocompleteItem])
async def location_search(
    repo: LocationsRepoDep,
    q: Annotated[str, Query(min_length=1, max_length=120)],
    limit: Annotated[int, Query(ge=1, le=25)] = 10,
) -> list[LocationAutocompleteItem]:
    """Location typeahead: prefix + trigram similarity over normalized
    keys, ranked by property supply."""
    return [
        LocationAutocompleteItem.model_validate(item)
        for item in await repo.autocomplete(q, limit=limit)
    ]


@router.get("/{location_id}", response_model=LocationDetail)
async def location_detail(
    repo: LocationsRepoDep,
    location_id: int,
) -> LocationDetail:
    """One location row with centroid and property count."""
    return LocationDetail.model_validate(await repo.get(location_id))


@router.get("/{location_id}/boundary", response_model=BoundaryResponse)
async def location_boundary(
    repo: LocationsRepoDep,
    location_id: int,
) -> BoundaryResponse:
    """The compound's boundary polygon as a GeoJSON Feature (404 when
    the location has no polygon — city rows never do)."""
    return BoundaryResponse.model_validate(await repo.boundary(location_id))


__all__ = ["router"]
