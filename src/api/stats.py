"""Stats router — the precomputed market aggregates (§2 Tier 3, §4).

Stats-first is the architecture's answer to "the LLM never runs ad-hoc
GROUP BYs against a cold database": every chart and market view reads
the nightly-precomputed ``market_stats`` table through this endpoint
(warmed in Redis), and only exotic slices fall back to guarded SQL in
the agent tier — later phases reuse these exact handlers.

* ``GET /stats/market`` — time series per location × property type.
* ``GET /stats/market/summary`` — the latest month, ranked by EGP/m².
"""

from __future__ import annotations

from datetime import date
from typing import Annotated

from fastapi import APIRouter, Query

from src.api.deps import StatsRepoDep
from src.api.schemas import (
    LocationRef,
    MarketStatPoint,
    MarketStatSeries,
    MarketStatsResponse,
    MarketSummaryResponse,
    MarketSummaryRow,
)

router = APIRouter(prefix="/stats", tags=["stats"])


@router.get("/market", response_model=MarketStatsResponse)
async def market_series(
    repo: StatsRepoDep,
    location_ids: Annotated[
        list[int] | None,
        Query(description="Location rows to include (repeatable)."),
    ] = None,
    property_types: Annotated[list[str] | None, Query()] = None,
    months_start: Annotated[date | None, Query()] = None,
    months_end: Annotated[date | None, Query()] = None,
    months_limit: Annotated[int, Query(ge=1, le=60, description="Points per series.")] = 24,
) -> MarketStatsResponse:
    """Time series of avg EGP/m² per location × property type, oldest →
    newest within each series.

    Unfiltered requests return at most the 12 busiest series (by total
    listing count, ``MAX_SERIES``) — an unbounded location × type
    matrix exploded chart payloads (M2). Explicit ``location_ids`` /
    ``property_types`` filters are never capped.
    """
    rows = await repo.series(
        location_ids=location_ids,
        property_types=property_types,
        months_start=months_start,
        months_end=months_end,
        limit=months_limit,
    )
    return MarketStatsResponse(
        series=[
            MarketStatSeries(
                location=LocationRef.model_validate(row["location"]),
                property_type=row["property_type"],
                points=[
                    MarketStatPoint.model_validate(point) for point in row["points"]
                ],
            )
            for row in rows
        ]
    )


@router.get("/market/summary", response_model=MarketSummaryResponse)
async def market_summary(
    repo: StatsRepoDep,
    location_ids: Annotated[list[int] | None, Query()] = None,
    property_types: Annotated[list[str] | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> MarketSummaryResponse:
    """The latest snapshot month, one row per location × type, ranked by
    average EGP/m² — the landing page's market leaderboard."""
    rows = await repo.summary(
        location_ids=location_ids,
        property_types=property_types,
        limit=limit,
    )
    stat_month = rows[0]["stat_month"] if rows else None
    return MarketSummaryResponse(
        stat_month=stat_month,
        rows=[MarketSummaryRow.model_validate(row) for row in rows],
    )


__all__ = ["router"]
