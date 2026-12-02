"""Property aggregate repository — the search tier's execution layer."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import DBAPIError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.exceptions import DatabaseError, NotFoundError
from src.core.logging import get_logger
from src.db.models import Financial, Location, Property, ScrapedListing
from src.db.search import (
    PropertySearchFilters,
    build_count_select,
    build_developer_prefix_query,
    build_facets_select,
    build_map_select,
    build_platform_count_select,
    build_price_stats_select,
    build_property_select,
)
from src.services.redis_client import RedisClient

logger = get_logger(__name__)

# Cache TTLs: the dataset is a static snapshot, so the only thing a TTL
# protects against is staleness after a re-seed — minutes are plenty and
# keep Upstash memory small (allkeys-lru, ~250 MB shared with chat).
CACHE_TTL_SECONDS = 600

# The map endpoint fetches coordinates as WKB; converting in Python keeps
# the SQL simple and avoids one round trip per property.
def _wkb_to_geojson(element: Any) -> dict[str, Any] | None:
    """WKBElement → GeoJSON Point dict (None for NULL/unknown geometry)."""
    if element is None:
        return None
    try:
        from shapely import wkb as shapely_wkb

        point = shapely_wkb.loads(bytes(element.data))
        return {
            "type": "Point",
            "coordinates": [round(point.x, 6), round(point.y, 6)],
        }
    except Exception as error:  # malformed geometry must never 500 a map
        logger.warning("repo.invalid_geometry", error=str(error))
        return None


class PropertiesRepository:
    """Every read of the ``properties`` aggregate goes through here."""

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

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------

    async def _cached(self, key: str) -> Any | None:
        """The cached JSON value for this key, or ``None`` on miss/outage
        (degrade, §1 — the caller always falls back to executing)."""
        if self._redis is None:
            return None
        return await self._redis.get_json(f"props:{self._cache_version}:{key}")

    async def _store(
        self, key: str, value: Any, *, ttl_seconds: int = CACHE_TTL_SECONDS
    ) -> None:
        if self._redis is None:
            return
        await self._redis.set_json(
            f"props:{self._cache_version}:{key}", value, ttl_seconds=ttl_seconds
        )

    # ------------------------------------------------------------------
    # Search — the listing endpoint
    # ------------------------------------------------------------------

    async def search(
        self, filters: PropertySearchFilters
    ) -> tuple[list[dict[str, Any]], int]:
        """Matching properties (shaped for ``PropertySummary``) + total.

        The list page and the count run in one transaction; the count is
        exact (no `reltstats` estimation) because every predicate is a
        correlated EXISTS — no dedup needed on the count. Deep-offset
        pages (``is_cacheable()`` false) skip the cache entirely: they
        churn the Upstash LRU without ever being hit again.
        """
        cacheable = filters.is_cacheable()
        cache_key = f"search:{filters.cache_key()}"
        if cacheable:
            cached = await self._cached(cache_key)
            if cached is not None and isinstance(cached, dict):
                return cached["items"], cached["total"]

        try:
            result = await self._session.execute(build_property_select(filters))
            rows = result.all()
            total = (
                await self._session.execute(build_count_select(filters))
            ).scalar_one()
        except SQLAlchemyError as error:
            raise self._database_error("search", error) from error

        items = [self._summary_from_row(row) for row in rows]
        if cacheable:
            await self._store(cache_key, {"items": items, "total": total})
        return items, total

    async def count(self, filters: PropertySearchFilters) -> int:
        cacheable = filters.is_cacheable()
        cache_key = f"count:{filters.cache_key()}"
        if cacheable:
            cached = await self._cached(cache_key)
            if cached is not None and isinstance(cached, list):
                return int(cached[0])
        try:
            total = (
                await self._session.execute(build_count_select(filters))
            ).scalar_one()
        except SQLAlchemyError as error:
            raise self._database_error("count", error) from error
        if cacheable:
            await self._store(cache_key, [total])
        return total

    # ------------------------------------------------------------------
    # Map — the GeoJSON endpoint
    # ------------------------------------------------------------------

    async def map_search(
        self, filters: PropertySearchFilters
    ) -> tuple[list[dict[str, Any]], int]:
        """GeoJSON-ready features + total of *located* matches.

        ``total`` counts properties with coordinates only — the map can
        not show the rest, and a "1,234 results" badge over 900 dots
        would be a lie. Deep-offset panes skip the cache
        (``is_cacheable()``, same LRU policy as ``search``).
        """
        cacheable = filters.is_cacheable()
        cache_key = f"map:{filters.cache_key()}"
        if cacheable:
            cached = await self._cached(cache_key)
            if cached is not None and isinstance(cached, dict):
                return cached["features"], cached["total"]

        try:
            result = await self._session.execute(build_map_select(filters))
            rows = result.all()
        except SQLAlchemyError as error:
            raise self._database_error("map_search", error) from error

        features: list[dict[str, Any]] = []
        for row in rows:
            geometry = _wkb_to_geojson(row.geom)
            if geometry is None:
                continue  # coordinate-less property: useless on a map
            features.append(
                {
                    "type": "Feature",
                    "id": row.id,
                    "geometry": geometry,
                    "properties": {
                        "id": row.id,
                        "property_type": row.property_type,
                        "bedrooms": row.bedrooms,
                        "bathrooms": row.bathrooms,
                        "size_m2": _dec(row.size_m2),
                        "price_egp": _dec(row.price_egp),
                        "compound": row.compound,
                        "city": row.city,
                        "governorate": row.governorate,
                    },
                }
            )
        # Exact total of located matches for this filter set.
        located_filters = filters.model_copy(update={"limit": 1, "offset": 0})
        located_total = await self.count_located(located_filters)
        payload = {"features": features, "total": located_total}
        if cacheable:
            await self._store(cache_key, payload)
        return features, located_total

    async def count_located(self, filters: PropertySearchFilters) -> int:
        """Matches that have coordinates (map badge count)."""
        # Cheap: reuse count with a geom IS NOT NULL predicate — expressed
        # as a filter the builder supports (radius with a global bound would
        # distort the count, so this uses a direct predicate).
        try:
            stmt = build_count_select(filters).where(Property.geom.isnot(None))
            return (await self._session.execute(stmt)).scalar_one()
        except SQLAlchemyError as error:
            raise self._database_error("count_located", error) from error

    # ------------------------------------------------------------------
    # Facets & price stats
    # ------------------------------------------------------------------

    async def facets(
        self, filters: PropertySearchFilters
    ) -> dict[str, list[tuple[Any, int]]]:
        """Every facet's buckets, one query per facet (disjunctive counts)."""
        cache_key = f"facets:{filters.cache_key()}"
        cached = await self._cached(cache_key)
        if cached is not None and isinstance(cached, dict):
            return {k: [tuple(v) for v in buckets] for k, buckets in cached.items()}

        result: dict[str, list[tuple[Any, int]]] = {}
        try:
            builders = build_facets_select(filters)
            for name, stmt in builders.items():
                rows = (await self._session.execute(stmt)).all()
                result[name] = [(value, int(count)) for value, count in rows]
        except SQLAlchemyError as error:
            raise self._database_error("facets", error) from error

        serializable = {
            name: [[value, count] for value, count in buckets]
            for name, buckets in result.items()
        }
        await self._store(cache_key, serializable)
        return result

    async def price_stats(self, filters: PropertySearchFilters) -> dict[str, Any]:
        cache_key = f"pstats:{filters.cache_key()}"
        cached = await self._cached(cache_key)
        if cached is not None and isinstance(cached, dict):
            return cached
        try:
            row = (
                await self._session.execute(build_price_stats_select(filters))
            ).one()
        except SQLAlchemyError as error:
            raise self._database_error("price_stats", error) from error
        # Stringify money before caching: asyncpg maps NUMERIC to
        # Decimal, and every other method in this repository passes
        # through _dec() before _store(); the cached payload must be
        # JSON-native so a cache write can never 500 the endpoint.
        stats = {
            k: _dec(v) if isinstance(v, Decimal) else v
            for k, v in row._mapping.items()
        }
        await self._store(cache_key, stats)
        return stats

    # ------------------------------------------------------------------
    # Detail
    # ------------------------------------------------------------------

    async def get_detail(
        self, property_id: int, *, include_inactive: bool = False
    ) -> dict[str, Any]:
        """Full property + its listings (with financials), shaped for
        ``PropertyDetail``. Raises :class:`NotFoundError` (404) when the
        id does not exist or is inactive (unless internal)."""
        try:
            stmt = (
                select(Property, Location)
                .join(Location, Property.location_id == Location.id)
                .where(Property.id == property_id)
            )
            if not include_inactive:
                stmt = stmt.where(Property.is_active.is_(True))
            row = (await self._session.execute(stmt)).first()
            if row is None:
                raise NotFoundError(
                    f"Property {property_id} not found.",
                    details={"property_id": property_id},
                )

            listing_rows = (
                await self._session.execute(
                    select(ScrapedListing, Financial)
                    .outerjoin(Financial, Financial.listing_id == ScrapedListing.id)
                    .where(ScrapedListing.property_id == property_id)
                    .order_by(ScrapedListing.last_seen_at.desc())
                )
            ).all()
        except SQLAlchemyError as error:
            raise self._database_error("get_detail", error) from error

        prop, location = row.Property, row.Location
        detail = self._summary_from_row(
            (prop, location.governorate, location.city, location.compound,
             location.name_normalized, len(listing_rows))
        )
        detail["description"] = prop.description_normalized
        detail["floor_plan_urls"] = prop.floor_plan_urls or []
        detail["master_plan_url"] = prop.master_plan_url
        detail["listings"] = [
            self._listing_dict(listing, financial)
            for listing, financial in listing_rows
        ]
        return detail

    # ------------------------------------------------------------------
    # Autocomplete & meta
    # ------------------------------------------------------------------

    async def developer_autocomplete(self, prefix: str) -> list[dict[str, Any]]:
        try:
            rows = (
                await self._session.execute(build_developer_prefix_query(prefix))
            ).all()
        except SQLAlchemyError as error:
            raise self._database_error("developer_autocomplete", error) from error
        return [
            {"developer_name": name, "property_count": int(count)}
            for name, count in rows
        ]

    async def platform_counts(self) -> list[dict[str, Any]]:
        try:
            rows = (
                await self._session.execute(build_platform_count_select())
            ).all()
        except SQLAlchemyError as error:
            raise self._database_error("platform_counts", error) from error
        return [
            {"platform": platform, "listing_count": int(count)}
            for platform, count in rows
        ]

    # ------------------------------------------------------------------
    # Shaping
    # ------------------------------------------------------------------

    def _summary_from_row(self, row: Any) -> dict[str, Any]:
        """One search row → ``PropertySummary``-shaped dict.

        Works for both the ORM-entity select (tuple of Property + location
        columns + listing_count) and the detail path's hand-built tuple.
        """
        prop = row[0]
        return {
            "id": prop.id,
            "property_type": prop.property_type,
            "title": prop.title_normalized,
            "size_m2": _dec(prop.size_m2),
            "plot_size_m2": _dec(prop.plot_size_m2),
            "bedrooms": prop.bedrooms,
            "bathrooms": prop.bathrooms,
            "finishing": prop.finishing,
            "furnished": prop.furnished,
            "delivery_year": prop.delivery_year,
            "completion_status": prop.completion_status,
            "resale": prop.resale,
            "developer_name": prop.developer_name,
            "price_egp": _dec(prop.price_egp),
            "price_per_m2": (
                _dec(
                    (prop.price_egp / prop.size_m2)
                    if prop.price_egp is not None and prop.size_m2 not in (None, 0)
                    else None
                )
            ),
            "image_urls": (prop.image_urls or [])[:6],
            "amenities": (prop.features or {}).get("amenities", []),
            "markers": (prop.features or {}).get("markers", []),
            "listing_count": int(row[-1] if not isinstance(row[-1], Location) else 0),
            "location": {
                "id": prop.location_id,
                "governorate": row[1],
                "city": row[2],
                "compound": row[3],
                "name_normalized": row[4],
            },
        }

    def _listing_dict(
        self, listing: ScrapedListing, financial: Financial | None
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": listing.id,
            "platform": listing.platform,
            "source_url": listing.source_url,
            "listing_ref": listing.listing_ref,
            "broker_name": listing.broker_name,
            "agent_name": listing.agent_name,
            "listed_date": listing.listed_date,
            "title_raw": listing.title_raw,
            "first_seen_at": listing.first_seen_at,
            "last_seen_at": listing.last_seen_at,
            "financials": None,
        }
        if financial is not None:
            payload["financials"] = {
                "payment_scheme": financial.payment_scheme,
                "payment_frequency": financial.payment_frequency,
                "price_egp": _dec(financial.price_egp),
                "price_per_m2": _dec(financial.price_per_m2),
                "down_payment_egp": _dec(financial.down_payment_egp),
                "installment_years": financial.installment_years,
                "monthly_payment_egp": _dec(financial.monthly_payment_egp),
                "currency": financial.currency,
            }
        return payload

    def _database_error(self, operation: str, error: Exception) -> DatabaseError:
        logger.error(
            "repo.properties_query_failed",
            operation=operation,
            error=str(error),
            error_type=type(error).__name__,
        )
        retryable = isinstance(error, DBAPIError) and error.connection_invalidated
        return DatabaseError(
            f"Property query failed ({operation}).",
            details={"operation": operation},
            retryable=bool(retryable),
        )


def _dec(value: Decimal | None) -> str | None:
    """Money/measure → exact JSON string (schemas serialize; repos pass
    Decimal through for arithmetic-free passthrough shapes)."""
    if value is None:
        return None
    return format(value.normalize(), "f")


__all__ = ["PropertiesRepository", "CACHE_TTL_SECONDS"]
