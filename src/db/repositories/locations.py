"""Location aggregate repository — hierarchy, boundaries, autocomplete."""

from __future__ import annotations

from typing import Any

from geoalchemy2 import WKBElement
from sqlalchemy import func, or_, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.exceptions import DatabaseError, NotFoundError
from src.core.logging import get_logger
from src.db.models import Location, Property
from src.etl.arabic import normalize_name_key
from src.services.redis_client import RedisClient

logger = get_logger(__name__)

CACHE_TTL_SECONDS = 3600  # locations change only on re-seed


def _geojson_polygon(boundary: WKBElement | None) -> dict[str, Any] | None:
    """WKB polygon → GeoJSON geometry dict (exterior ring + interiors)."""
    if boundary is None:
        return None
    try:
        from shapely import wkb as shapely_wkb

        polygon = shapely_wkb.loads(bytes(boundary.data))

        def _ring_coords(ring: Any) -> list[list[float]]:
            return [[round(x, 6), round(y, 6)] for x, y in ring.coords]

        rings = [_ring_coords(polygon.exterior)]
        rings.extend(_ring_coords(ring) for ring in polygon.interiors)
        return {"type": "Polygon", "coordinates": rings}
    except Exception as error:
        logger.warning("repo.invalid_boundary", error=str(error))
        return None


def _centroid_geojson(geom: WKBElement | None) -> dict[str, float] | None:
    if geom is None:
        return None
    try:
        from shapely import wkb as shapely_wkb

        point = shapely_wkb.loads(bytes(geom.data))
        return {"lat": round(point.y, 6), "lng": round(point.x, 6)}
    except Exception as error:
        logger.warning("repo.invalid_centroid", error=str(error))
        return None


class LocationsRepository:
    """Reads over the ~130-row ``locations`` table (plus property counts)."""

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
        return await self._redis.get_json(
            f"locs:{self._cache_version}:{key}"
        )

    async def _store(self, key: str, value: Any) -> None:
        if self._redis is None:
            return
        await self._redis.set_json(
            f"locs:{self._cache_version}:{key}", value, ttl_seconds=CACHE_TTL_SECONDS
        )

    # ------------------------------------------------------------------
    # Tree
    # ------------------------------------------------------------------

    async def tree(self) -> dict[str, Any]:
        """The full Governorate → City → Compound tree with property counts.

        Three small queries (locations + counts per location + per-city
        rollups), assembled in Python — the table is tiny and the tree is
        requested by every map bootstrap.
        """
        cached = await self._cached("tree")
        if cached is not None:
            return cached

        try:
            location_rows = (
                await self._session.execute(
                    select(Location).order_by(
                        Location.governorate, Location.city, Location.compound
                    )
                )
            ).scalars().all()
            counts = dict(
                (await self._session.execute(
                    select(Property.location_id, func.count(Property.id))
                    .where(Property.is_active.is_(True))
                    .group_by(Property.location_id)
                )).all()
            )
        except SQLAlchemyError as error:
            raise self._database_error("tree", error) from error

        # City-level totals = sum of the city's own row (compound IS NULL)
        # and all its compound rows; governorate totals sum their cities.
        # A governorate-only row (city IS NULL) must not spawn its own
        # null-city node in the tree (L4): its counts fold into the
        # governorate total only.
        city_of: dict[tuple[str, str], int] = {}
        for loc in location_rows:
            if loc.city is None:
                continue
            city_key = (loc.governorate, loc.city)
            city_of[city_key] = city_of.get(city_key, 0) + counts.get(loc.id, 0)

        tree: dict[str, Any] = {"governorates": [], "total_properties": 0}
        governorates: dict[str, dict[str, Any]] = {}
        cities: dict[tuple[str, str], dict[str, Any]] = {}
        for loc in location_rows:
            gov = governorates.setdefault(
                loc.governorate,
                {"governorate": loc.governorate, "property_count": 0, "cities": []},
            )
            if loc.city is None:
                # Governorate-only row (no city): counts roll up, no node.
                gov["property_count"] += counts.get(loc.id, 0)
                tree["total_properties"] += counts.get(loc.id, 0)
                continue
            city_key = (loc.governorate, loc.city)
            if loc.compound is None:
                city = cities.setdefault(
                    city_key,
                    {
                        "city": loc.city,
                        "name_normalized": None,
                        "location_id": None,
                        "property_count": 0,
                        "compounds": [],
                    },
                )
                city["location_id"] = loc.id
                city["name_normalized"] = loc.name_normalized
            else:
                city = cities.setdefault(
                    city_key,
                    {
                        "city": loc.city,
                        "name_normalized": None,
                        "location_id": None,
                        "property_count": 0,
                        "compounds": [],
                    },
                )
                city["compounds"].append(
                    {
                        "id": loc.id,
                        "compound": loc.compound,
                        "property_count": counts.get(loc.id, 0),
                        "has_boundary": loc.boundary is not None,
                    }
                )
            city["property_count"] = city_of.get(city_key, 0)
            gov["property_count"] += counts.get(loc.id, 0)
            tree["total_properties"] += counts.get(loc.id, 0)

        for gov in governorates.values():
            gov["cities"] = [cities[key] for key in cities if key[0] == gov["governorate"]]
            tree["governorates"].append(gov)

        # Sort: governorates by count desc, cities alphabetically, compounds
        # by count desc — the order the drill-down UI shows.
        tree["governorates"].sort(key=lambda g: -g["property_count"])
        for gov in tree["governorates"]:
            gov["cities"].sort(key=lambda c: (c["city"] or ""))
            for city in gov["cities"]:
                city["compounds"].sort(key=lambda c: -c["property_count"])
        await self._store("tree", tree)
        return tree

    # ------------------------------------------------------------------
    # Detail / boundary
    # ------------------------------------------------------------------

    async def get(self, location_id: int) -> dict[str, Any]:
        cached = await self._cached(f"detail:{location_id}")
        if cached is not None:
            return cached
        try:
            # is_active filter keeps the count consistent with the tree
            # and autocomplete (M10): one location, one number, every
            # endpoint.
            row = (
                await self._session.execute(
                    select(Location, func.count(Property.id))
                    .outerjoin(
                        Property,
                        (Property.location_id == Location.id)
                        & Property.is_active.is_(True),
                    )
                    .where(Location.id == location_id)
                    .group_by(Location.id)
                )
            ).first()
        except SQLAlchemyError as error:
            raise self._database_error("get", error) from error
        if row is None:
            raise NotFoundError(
                f"Location {location_id} not found.",
                details={"location_id": location_id},
            )
        location, property_count = row
        payload = {
            "id": location.id,
            "governorate": location.governorate,
            "city": location.city,
            "compound": location.compound,
            "name_normalized": location.name_normalized,
            "centroid": _centroid_geojson(location.geom),
            "has_boundary": location.boundary is not None,
            "property_count": int(property_count),
        }
        await self._store(f"detail:{location_id}", payload)
        return payload

    async def boundary(self, location_id: int) -> dict[str, Any]:
        """GeoJSON Feature with the compound's polygon (404 when none).

        Cached like the tree and detail endpoints (API.md lists
        boundary among the cached endpoints — L3): polygons change
        only on re-seed, and a map pane refetches them on zoom.
        """
        cached = await self._cached(f"boundary:{location_id}")
        if cached is not None:
            return cached
        try:
            location = (
                await self._session.execute(
                    select(Location).where(Location.id == location_id)
                )
            ).scalar_one_or_none()
        except SQLAlchemyError as error:
            raise self._database_error("boundary", error) from error
        if location is None:
            raise NotFoundError(
                f"Location {location_id} not found.",
                details={"location_id": location_id},
            )
        geometry = _geojson_polygon(location.boundary)
        if geometry is None:
            raise NotFoundError(
                f"Location {location_id} has no boundary polygon.",
                details={"location_id": location_id},
            )
        payload = {
            "type": "Feature",
            "id": location.id,
            "geometry": geometry,
            "properties": {
                "id": location.id,
                "governorate": location.governorate,
                "city": location.city,
                "compound": location.compound,
                "name_normalized": location.name_normalized,
            },
        }
        # 404s are not cached (a re-seed can add a polygon); hits are.
        await self._store(f"boundary:{location_id}", payload)
        return payload

    # ------------------------------------------------------------------
    # Autocomplete
    # ------------------------------------------------------------------

    async def autocomplete(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        """Typeahead over compounds and cities (pg_trgm similarity).

        Matches on the normalized key (exact prefix → strong score) and
        trigram similarity over display names (typo tolerance, §2), with
        property counts so the UI can rank by supply.
        """
        normalized = normalize_name_key(query) or query.strip().lower()
        if not normalized:
            return []
        prefix = normalized.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        try:
            # is_active filter keeps counts consistent with the tree
            # and detail (M10).
            rows = (
                await self._session.execute(
                    select(
                        Location,
                        func.count(Property.id).label("pcount"),
                        func.similarity(
                            Location.name_normalized, normalized
                        ).label("score"),
                    )
                    .outerjoin(
                        Property,
                        (Property.location_id == Location.id)
                        & Property.is_active.is_(True),
                    )
                    .where(
                        or_(
                            Location.name_normalized.ilike(f"{prefix}%", escape="\\"),
                            func.similarity(Location.name_normalized, normalized)
                            > 0.25,
                        )
                    )
                    .group_by(Location.id)
                    .order_by(func.count(Property.id).desc())
                    .limit(limit),
                )
            ).all()
        except SQLAlchemyError as error:
            raise self._database_error("autocomplete", error) from error

        suggestions: list[dict[str, Any]] = []
        for location, pcount, score in rows:
            if location.compound is not None:
                match_type = "compound"
            elif location.city is not None:
                match_type = "city"
            else:
                match_type = "governorate"
            suggestions.append(
                {
                    "id": location.id,
                    "governorate": location.governorate,
                    "city": location.city,
                    "compound": location.compound,
                    "name_normalized": location.name_normalized,
                    "match_type": match_type,
                    "property_count": int(pcount),
                    "score": round(float(score or 0.0), 3),
                }
            )
        return suggestions

    def _database_error(self, operation: str, error: Exception) -> DatabaseError:
        logger.error(
            "repo.locations_query_failed",
            operation=operation,
            error=str(error),
            error_type=type(error).__name__,
        )
        return DatabaseError(
            f"Location query failed ({operation}).",
            details={"operation": operation},
        )


__all__ = ["LocationsRepository", "CACHE_TTL_SECONDS"]
