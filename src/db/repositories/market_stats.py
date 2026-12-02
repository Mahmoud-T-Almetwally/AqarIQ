"""Market stats repository — the precomputed aggregates (§2 Tier 3).

Stats-first is the whole point (§4): the chart tool and the stats UI read
this table, never ad-hoc GROUP BYs against a cold database. This
repository keeps that contract — every method is a guarded, indexed read
of ``market_stats`` (btree on stat_month, unique slice on location × type
× month), served through the Redis cache the stats-first architecture
promises: ``series()`` and ``summary()`` check Upstash first, store their
slice on miss, and degrade to the direct read when Redis is unavailable.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from typing import Any

from sqlalchemy import ColumnElement, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.exceptions import DatabaseError
from src.core.logging import get_logger
from src.db.models import Location, MarketStat
from src.services.redis_client import RedisClient

logger = get_logger(__name__)

CACHE_TTL_SECONDS = 3600  # stats change only on re-seed


class MarketStatsRepository:
    """Reads over the precomputed ``market_stats`` table."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        redis: RedisClient | None = None,
        cache_version: str = "v1",
    ) -> None:
        self._session = session
        self._redis = redis
        self._cache_version = cache_version

    async def _cached(self, key: str) -> Any | None:
        if self._redis is None:
            return None
        return await self._redis.get_json(f"stats:{self._cache_version}:{key}")

    async def _store(self, key: str, value: Any) -> None:
        if self._redis is None:
            return
        await self._redis.set_json(
            f"stats:{self._cache_version}:{key}", value, ttl_seconds=CACHE_TTL_SECONDS
        )

    # ------------------------------------------------------------------
    # Time series
    # ------------------------------------------------------------------

    async def series(
        self,
        *,
        location_ids: list[int] | None = None,
        property_types: list[str] | None = None,
        months_start: date | None = None,
        months_end: date | None = None,
        limit: int = 24,
    ) -> list[dict[str, Any]]:
        """Time series per (location, property_type), ordered by month.

        ``limit`` caps the *months* returned per series (latest first),
        keeping one response bounded however long the history grows.

        Stats-first includes the cache (§2: "precomputed and warmed
        into Redis"): the slice parameters form the cache key, a hit
        skips the database entirely, and an outage degrades to the
        direct read (never a 5xx).
        """
        cache_key = _slice_cache_key(
            "series", location_ids, property_types,
            months_start=months_start, months_end=months_end, limit=limit,
        )
        cached = await self._cached(cache_key)
        if cached is not None and isinstance(cached, list):
            return cached

        conditions: list[ColumnElement[bool]] = []
        if location_ids:
            conditions.append(MarketStat.location_id.in_(location_ids))
        if property_types:
            conditions.append(MarketStat.property_type.in_(property_types))
        if months_start is not None:
            conditions.append(MarketStat.stat_month >= months_start)
        if months_end is not None:
            conditions.append(MarketStat.stat_month <= months_end)

        try:
            rows = (
                await self._session.execute(
                    select(MarketStat, Location)
                    .join(Location, MarketStat.location_id == Location.id)
                    .where(*conditions)
                    .order_by(
                        Location.governorate,
                        Location.city,
                        Location.compound,
                        MarketStat.property_type,
                        MarketStat.stat_month.desc(),
                    )
                )
            ).all()
        except SQLAlchemyError as error:
            raise self._database_error("series", error) from error

        # Group rows into series, cap months per series.
        series: dict[tuple[int, str], dict[str, Any]] = {}
        for stat, location in rows:
            key = (stat.location_id, stat.property_type)
            entry = series.setdefault(
                key,
                {
                    "location": {
                        "id": location.id,
                        "governorate": location.governorate,
                        "city": location.city,
                        "compound": location.compound,
                        "name_normalized": location.name_normalized,
                    },
                    "property_type": stat.property_type,
                    "points": [],
                },
            )
            if len(entry["points"]) < limit:
                entry["points"].append(
                    {
                        "stat_month": stat.stat_month.isoformat(),
                        "avg_price_per_m2": _str(stat.avg_price_per_m2),
                        "min_price_per_m2": _str(stat.min_price_per_m2),
                        "max_price_per_m2": _str(stat.max_price_per_m2),
                        "avg_size_m2": _str(stat.avg_size_m2),
                        "listing_count": stat.listing_count,
                    }
                )
        # chronological order within each series (oldest → newest)
        for entry in series.values():
            entry["points"].reverse()
        # Cap the series count (M2): a broad, unfiltered request must
        # not ship one dataset per (location × type) into a chart
        # config — the busiest slices carry the signal.
        result = _cap_series(list(series.values()), limit)
        await self._store(cache_key, result)
        return result

    # ------------------------------------------------------------------
    # Latest snapshot
    # ------------------------------------------------------------------

    async def summary(
        self,
        *,
        location_ids: list[int] | None = None,
        property_types: list[str] | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """The latest month per (location, type), ranked by avg price/m².

        The "current market" table: one row per slice, the newest
        ``stat_month`` only — the landing page's leaderboard. Cached
        like ``series()`` (stats-first, §2): a hit never touches Neon.
        """
        cache_key = _slice_cache_key(
            "summary", location_ids, property_types, limit=limit
        )
        cached = await self._cached(cache_key)
        if cached is not None and isinstance(cached, list):
            return cached

        latest_month = (
            select(func.max(MarketStat.stat_month))
            .where(*_slice_conditions(location_ids, property_types))
            .scalar_subquery()
        )
        try:
            rows = (
                await self._session.execute(
                    select(MarketStat, Location)
                    .join(Location, MarketStat.location_id == Location.id)
                    .where(
                        *_slice_conditions(location_ids, property_types),
                        MarketStat.stat_month == latest_month,
                    )
                    .order_by(MarketStat.avg_price_per_m2.desc())
                    .limit(limit),
                )
            ).all()
        except SQLAlchemyError as error:
            raise self._database_error("summary", error) from error

        result: list[dict[str, Any]] = []
        for stat, location in rows:
            result.append(
                {
                    "location": {
                        "id": location.id,
                        "governorate": location.governorate,
                        "city": location.city,
                        "compound": location.compound,
                        "name_normalized": location.name_normalized,
                    },
                    "property_type": stat.property_type,
                    "stat_month": stat.stat_month.isoformat(),
                    "avg_price_per_m2": _str(stat.avg_price_per_m2),
                    "min_price_per_m2": _str(stat.min_price_per_m2),
                    "max_price_per_m2": _str(stat.max_price_per_m2),
                    "avg_size_m2": _str(stat.avg_size_m2),
                    "listing_count": stat.listing_count,
                }
            )
        await self._store(cache_key, result)
        return result

    def _database_error(self, operation: str, error: Exception) -> DatabaseError:
        logger.error(
            "repo.stats_query_failed",
            operation=operation,
            error=str(error),
            error_type=type(error).__name__,
        )
        return DatabaseError(
            f"Market stats query failed ({operation}).",
            details={"operation": operation},
        )


# Cap on series per response (M2): an unfiltered "show me the market"
# would otherwise ship one dataset per (location × type) to the chart
# config — the busiest slices carry the signal, the rest is noise.
MAX_SERIES = 12


def _cap_series(
    series: list[dict[str, Any]], limit: int
) -> list[dict[str, Any]]:
    """Keep the ``MAX_SERIES`` busiest series (by total listing_count),
    preserving the repository's ordering for the survivors."""
    if len(series) <= MAX_SERIES:
        return series
    scored = sorted(
        enumerate(series),
        key=lambda pair: -sum(
            p.get("listing_count") or 0 for p in pair[1].get("points") or []
        ),
    )
    keep = sorted(index for index, _ in scored[:MAX_SERIES])
    return [series[i] for i in keep]


def _slice_conditions(
    location_ids: list[int] | None, property_types: list[str] | None
) -> list[ColumnElement[bool]]:
    conditions: list[ColumnElement[bool]] = []
    if location_ids:
        conditions.append(MarketStat.location_id.in_(location_ids))
    if property_types:
        conditions.append(MarketStat.property_type.in_(property_types))
    return conditions


def _slice_cache_key(
    kind: str,
    location_ids: list[int] | None,
    property_types: list[str] | None,
    *,
    months_start: date | None = None,
    months_end: date | None = None,
    limit: int = 24,
) -> str:
    """Stable cache key from the slice parameters (sorted inputs → the
    same entry for any permutation of the same id/type set)."""
    payload = {
        "kind": kind,
        "location_ids": sorted(location_ids or []),
        "property_types": sorted(property_types or []),
        "months_start": months_start.isoformat() if months_start else None,
        "months_end": months_end.isoformat() if months_end else None,
        "limit": limit,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return f"{kind}:{hashlib.sha256(canonical.encode()).hexdigest()}"


def _str(value: Any) -> str | None:
    if value is None:
        return None
    return format(value.normalize(), "f") if hasattr(value, "normalize") else str(value)


__all__ = ["MarketStatsRepository", "CACHE_TTL_SECONDS", "MAX_SERIES"]
