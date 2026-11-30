"""Market stats repository — the precomputed aggregates (§2 Tier 3).

Stats-first is the whole point (§4): the chart tool and the stats UI read
this table, never ad-hoc GROUP BYs against a cold database. This
repository keeps that contract — every method is a guarded, indexed read
of ``market_stats`` (btree on stat_month, unique slice on location × type
× month), with the same Redis warm-up the properties path uses.
"""

from __future__ import annotations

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
        """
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
        return list(series.values())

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
        ``stat_month`` only — the landing page's leaderboard.
        """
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
        return result

    async def coverage(self) -> dict[str, Any]:
        """One meta row: which months exist, how many slices."""
        try:
            row = (
                await self._session.execute(
                    select(
                        func.min(MarketStat.stat_month),
                        func.max(MarketStat.stat_month),
                        func.count(MarketStat.id),
                        func.count(func.distinct(MarketStat.location_id)),
                    )
                )
            ).one()
        except SQLAlchemyError as error:
            raise self._database_error("coverage", error) from error
        return {
            "first_month": row[0].isoformat() if row[0] else None,
            "last_month": row[1].isoformat() if row[1] else None,
            "stat_rows": int(row[2]),
            "locations_with_stats": int(row[3]),
        }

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


def _slice_conditions(
    location_ids: list[int] | None, property_types: list[str] | None
) -> list[ColumnElement[bool]]:
    conditions: list[ColumnElement[bool]] = []
    if location_ids:
        conditions.append(MarketStat.location_id.in_(location_ids))
    if property_types:
        conditions.append(MarketStat.property_type.in_(property_types))
    return conditions


def _str(value: Any) -> str | None:
    if value is None:
        return None
    return format(value.normalize(), "f") if hasattr(value, "normalize") else str(value)


__all__ = ["MarketStatsRepository", "CACHE_TTL_SECONDS"]
