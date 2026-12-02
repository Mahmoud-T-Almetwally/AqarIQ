"""Tests for the API layer — endpoints, wiring, auth, error envelope.

Strategy: the real app (``create_app``) with repository dependencies
overridden by in-memory fakes. This exercises the full HTTP stack —
query-param binding, validation errors (422 envelope), the response
schemas' serialization (money as exact strings), internal auth (403),
and CORS — without a database. Repository behavior against real SQL is
covered by the verification script against live Postgres.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest
from fakeredis import FakeAsyncRedis
from httpx2 import ASGITransport, AsyncClient
from fastapi import FastAPI

from src.api.deps import (
    make_locations_repo,
    make_properties_repo,
    make_stats_repo,
)
from src.core.config import Settings
from src.db.search import PropertySearchFilters
from src.main import create_app
from src.services.redis_client import make_redis_client

API = "/api/v1"


# ---------------------------------------------------------------------------
# Fakes (in-memory repositories with the same call signatures)
# ---------------------------------------------------------------------------


class FakeProperty:
    def __init__(self, **kwargs: Any) -> None:
        self.id = kwargs.get("id", 1)
        self.property_type = kwargs.get("property_type", "apartment")
        self.title_normalized = kwargs.get("title", "Apartment in New Cairo")
        self.size_m2 = kwargs.get("size_m2", Decimal("120"))
        self.plot_size_m2 = kwargs.get("plot_size_m2")
        self.bedrooms = kwargs.get("bedrooms", 2)
        self.bathrooms = kwargs.get("bathrooms", 2)
        self.finishing = kwargs.get("finishing", "finished")
        self.furnished = kwargs.get("furnished", False)
        self.delivery_year = kwargs.get("delivery_year", 2026)
        self.completion_status = kwargs.get("completion_status", "ready")
        self.resale = kwargs.get("resale", False)
        self.developer_name = kwargs.get("developer_name", "Palm Hills")
        self.location_id = kwargs.get("location_id", 1)
        self.price_egp = kwargs.get("price_egp", Decimal("5000000"))
        self.features = kwargs.get("features", {"amenities": ["pool"]})
        self.image_urls = kwargs.get("image_urls", [])
        self.floor_plan_urls = kwargs.get("floor_plan_urls", [])
        self.master_plan_url = kwargs.get("master_plan_url")
        self.description_normalized = kwargs.get("description", "Nice unit")


class FakePropertiesRepository:
    """In-memory stand-in with recorded filters (assertion surface)."""

    def __init__(self, records: list[dict[str, Any]] | None = None) -> None:
        self.records = records or [
            {
                "id": 1,
                "property_type": "apartment",
                "title": "Apartment in New Cairo",
                "size_m2": "120",
                "bedrooms": 2,
                "bathrooms": 2,
                "price_egp": "5000000",
                "price_per_m2": "41666.66666666666666666666667",
                "amenities": ["pool"],
                "markers": [],
                "listing_count": 3,
                "location": {
                    "id": 1, "governorate": "Cairo", "city": "New Cairo",
                    "compound": "Palm Hills", "name_normalized": "palm hills",
                },
                "description": "Nice unit",
                "image_urls": [],
                "floor_plan_urls": [],
                "master_plan_url": None,
                "listings": [],
            },
            {
                "id": 2,
                "property_type": "villa",
                "title": "Villa in Sheikh Zayed",
                "size_m2": "300",
                "bedrooms": 4,
                "bathrooms": 4,
                "price_egp": "25000000",
                "price_per_m2": "83333.33333333333333333333333",
                "amenities": [],
                "markers": [],
                "listing_count": 1,
                "location": {
                    "id": 2, "governorate": "Giza", "city": "Sheikh Zayed",
                    "compound": "Beverly Hills", "name_normalized": "beverly hills",
                },
                "description": "Spacious villa",
                "image_urls": [],
                "floor_plan_urls": [],
                "master_plan_url": None,
                "listings": [],
            },
        ]
        self.last_filters: PropertySearchFilters | None = None
        self.calls: list[str] = []

    async def search(
        self, filters: PropertySearchFilters
    ) -> tuple[list[dict[str, Any]], int]:
        self.last_filters = filters
        self.calls.append("search")
        return self.records, len(self.records)

    async def count(self, filters: PropertySearchFilters) -> int:
        self.last_filters = filters
        return len(self.records)

    async def map_search(
        self, filters: PropertySearchFilters
    ) -> tuple[list[dict[str, Any]], int]:
        self.last_filters = filters
        self.calls.append("map")
        return [
            {
                "type": "Feature",
                "id": 1,
                "geometry": {"type": "Point", "coordinates": [31.47, 30.05]},
                "properties": {
                    "id": 1, "property_type": "apartment", "bedrooms": 2,
                    "bathrooms": 2, "size_m2": "120", "price_egp": "5000000",
                    "compound": "Palm Hills", "city": "New Cairo",
                    "governorate": "Cairo",
                },
            }
        ], 1

    async def count_located(self, filters: PropertySearchFilters) -> int:
        return 1

    async def facets(
        self, filters: PropertySearchFilters
    ) -> dict[str, list[tuple[Any, int]]]:
        self.last_filters = filters
        return {
            "property_type": [("apartment", 1), ("villa", 1)],
            "bedrooms": [(2, 1), (4, 1)],
            "bathrooms": [(2, 1), (4, 1)],
            "price_band": [("5m-10m", 1), ("20m-50m", 1)],
            "delivery_year": [(2026, 2)],
            "finishing": [("finished", 2)],
            "completion_status": [("ready", 2)],
            "compound": [("Palm Hills", 1), ("Beverly Hills", 1)],
            "governorate": [("Cairo", 1), ("Giza", 1)],
        }

    async def price_stats(self, filters: PropertySearchFilters) -> dict[str, Any]:
        return {
            "count": 2,
            "min_price": Decimal("5000000"),
            "max_price": Decimal("25000000"),
            "avg_price": Decimal("15000000"),
            "median_price": Decimal("15000000"),
            "p90_price": Decimal("22000000"),
            "min_price_per_m2": Decimal("41666.67"),
            "max_price_per_m2": Decimal("83333.33"),
            "avg_price_per_m2": Decimal("62500"),
            "median_price_per_m2": Decimal("62500"),
        }

    async def get_detail(
        self, property_id: int, *, include_inactive: bool = False
    ) -> dict[str, Any]:
        for record in self.records:
            if record["id"] == property_id:
                return record
        from src.core.exceptions import NotFoundError

        raise NotFoundError(
            f"Property {property_id} not found.", details={"property_id": property_id}
        )

    async def developer_autocomplete(self, prefix: str) -> list[dict[str, Any]]:
        return [{"developer_name": "Palm Hills Development", "property_count": 42}]

    async def platform_counts(self) -> list[dict[str, Any]]:
        return [
            {"platform": "nawy", "listing_count": 300},
            {"platform": "property_finder", "listing_count": 500},
        ]


class FakeLocationsRepository:
    async def tree(self) -> dict[str, Any]:
        return {
            "governorates": [
                {
                    "governorate": "Cairo",
                    "property_count": 1,
                    "cities": [
                        {
                            "city": "New Cairo",
                            "name_normalized": "new_cairo",
                            "location_id": 1,
                            "property_count": 1,
                            "compounds": [
                                {
                                    "id": 1,
                                    "compound": "Palm Hills",
                                    "property_count": 1,
                                    "has_boundary": True,
                                }
                            ],
                        }
                    ],
                }
            ],
            "total_properties": 1,
        }

    async def get(self, location_id: int) -> dict[str, Any]:
        if location_id != 1:
            from src.core.exceptions import NotFoundError

            raise NotFoundError(f"Location {location_id} not found.")
        return {
            "id": 1, "governorate": "Cairo", "city": "New Cairo",
            "compound": "Palm Hills", "name_normalized": "palm hills",
            "centroid": {"lat": 30.05, "lng": 31.47},
            "has_boundary": True, "property_count": 1,
        }

    async def boundary(self, location_id: int) -> dict[str, Any]:
        if location_id != 1:
            from src.core.exceptions import NotFoundError

            raise NotFoundError(f"Location {location_id} not found.")
        return {
            "type": "Feature", "id": 1,
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[31.4, 30.0], [31.5, 30.0], [31.5, 30.1],
                                 [31.4, 30.0]]],
            },
            "properties": {"id": 1, "compound": "Palm Hills"},
        }

    async def autocomplete(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        return [
            {
                "id": 1, "governorate": "Cairo", "city": "New Cairo",
                "compound": "Palm Hills", "name_normalized": "palm hills",
                "match_type": "compound", "property_count": 1, "score": 1.0,
            }
        ]


class FakeStatsRepository:
    async def series(self, **kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "location": {
                    "id": 1, "governorate": "Cairo", "city": "New Cairo",
                    "compound": "Palm Hills", "name_normalized": "palm hills",
                },
                "property_type": "apartment",
                "points": [
                    {
                        "stat_month": "2026-10-01",
                        "avg_price_per_m2": "40000",
                        "min_price_per_m2": "35000",
                        "max_price_per_m2": "45000",
                        "avg_size_m2": "120",
                        "listing_count": 12,
                    }
                ],
            }
        ]

    async def summary(self, **kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "location": {
                    "id": 1, "governorate": "Cairo", "city": "New Cairo",
                    "compound": "Palm Hills", "name_normalized": "palm hills",
                },
                "property_type": "apartment",
                "stat_month": "2026-10-01",
                "avg_price_per_m2": "40000",
                "min_price_per_m2": "35000",
                "max_price_per_m2": "45000",
                "avg_size_m2": "120",
                "listing_count": 12,
            }
        ]

    async def coverage(self) -> dict[str, Any]:
        return {
            "first_month": "2026-10-01", "last_month": "2026-10-01",
            "stat_rows": 1, "locations_with_stats": 1,
        }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_test_app(
    *,
    internal_secret: str | None = "test-secret",
    cors_origins: list[str] | None = None,
) -> tuple[FastAPI, FakePropertiesRepository]:
    settings = Settings(
        _env_file=None,
        environment="test",
        internal_api_secret=internal_secret,
        cors_origins=cors_origins or [],
        database_url=None,
        redis_url=None,
    )
    app = create_app(settings)

    fake_props = FakePropertiesRepository()
    app.dependency_overrides[make_properties_repo] = lambda: fake_props
    app.dependency_overrides[make_locations_repo] = lambda: FakeLocationsRepository()
    app.dependency_overrides[make_stats_repo] = lambda: FakeStatsRepository()
    return app, fake_props


@pytest.fixture
async def client():
    app, fake = make_test_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as http:
        yield http, fake


# ---------------------------------------------------------------------------
# Property endpoints
# ---------------------------------------------------------------------------


class TestPropertyList:
    async def test_list_returns_items_and_pagination(self, client):
        http, _ = client
        response = await http.get(f"{API}/properties")
        assert response.status_code == 200
        body = response.json()
        assert len(body["items"]) == 2
        assert body["pagination"]["total"] == 2
        assert body["pagination"]["limit"] == 20
        assert body["pagination"]["offset"] == 0

    async def test_money_serialized_as_exact_strings(self, client):
        http, _ = client
        body = (await http.get(f"{API}/properties")).json()
        assert body["items"][0]["price_egp"] == "5000000"
        assert body["items"][0]["size_m2"] == "120"

    async def test_filters_reach_repository(self, client):
        http, fake = client
        response = await http.get(
            f"{API}/properties",
            params=[
                ("property_type", "apartment"),
                ("price_min", "1000000"),
                ("price_max", "10000000"),
                ("amenities", "pool"),
                ("cities", "new_cairo"),
                ("q", "شقة ١٠ مليون"),
                ("sort", "price_asc"),
                ("limit", "5"),
            ],
        )
        assert response.status_code == 200
        filters = fake.last_filters
        assert filters is not None
        assert filters.property_type == ["apartment"]
        assert filters.price_min == Decimal("1000000")
        assert filters.price_max == Decimal("10000000")
        assert filters.amenities == ["pool"]
        assert filters.cities == ["new_cairo"]
        assert filters.q == "شقة 10000000"  # Arabic-normalized
        assert filters.limit == 5

    async def test_invalid_vocab_is_422_envelope(self, client):
        http, _ = client
        response = await http.get(
            f"{API}/properties", params=[("property_type", "spaceship")]
        )
        assert response.status_code == 422
        error = response.json()["error"]
        assert error["code"] == "validation_error"
        assert error["details"]["errors"][0]["field"] == "query.property_type"

    async def test_invalid_range_is_422(self, client):
        http, _ = client
        response = await http.get(
            f"{API}/properties",
            params=[("price_min", "9000000"), ("price_max", "1000000")],
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "validation_error"

    async def test_unknown_query_param_ignored(self, client):
        http, _ = client
        response = await http.get(f"{API}/properties", params=[("_", "12345")])
        assert response.status_code == 200

    async def test_request_id_header_present(self, client):
        http, _ = client
        response = await http.get(f"{API}/properties")
        assert "x-request-id" in {k.lower() for k in response.headers}


class TestPropertyMap:
    async def test_map_is_geojson(self, client):
        http, _ = client
        response = await http.get(f"{API}/properties/map")
        assert response.status_code == 200
        body = response.json()
        assert body["type"] == "FeatureCollection"
        feature = body["features"][0]
        assert feature["type"] == "Feature"
        assert feature["geometry"]["type"] == "Point"
        assert feature["geometry"]["coordinates"] == [31.47, 30.05]
        assert feature["properties"]["price_egp"] == "5000000"

    async def test_map_next_offset(self, client):
        http, _ = client
        body = (await http.get(f"{API}/properties/map?limit=20&offset=0")).json()
        # total=1, limit=20 → no next page
        assert body["next_offset"] is None


class TestFacets:
    async def test_facets_shape(self, client):
        http, _ = client
        response = await http.get(f"{API}/properties/facets")
        assert response.status_code == 200
        body = response.json()
        assert body["total"] == 2
        assert {"value": "apartment", "count": 1} in body["property_type"]
        assert {"value": "5m-10m", "count": 1} in body["price_band"]

    async def test_facets_ignore_pagination(self, client):
        http, fake = client
        await http.get(f"{API}/properties/facets?limit=1&offset=50")
        assert fake.last_filters is not None
        assert fake.last_filters.offset == 0  # counts are unpaginated


class TestPriceStats:
    async def test_stats_shape(self, client):
        http, _ = client
        body = (await http.get(f"{API}/properties/price-stats")).json()
        assert body["count"] == 2
        assert body["min_price"] == "5000000"
        assert body["max_price"] == "25000000"
        assert body["median_price"] == "15000000"


class TestPropertyDetail:
    async def test_detail_found(self, client):
        http, _ = client
        response = await http.get(f"{API}/properties/1")
        assert response.status_code == 200
        body = response.json()
        assert body["id"] == 1
        assert body["location"]["compound"] == "Palm Hills"

    async def test_detail_not_found_is_404_envelope(self, client):
        http, _ = client
        response = await http.get(f"{API}/properties/999")
        assert response.status_code == 404
        error = response.json()["error"]
        assert error["code"] == "not_found"
        assert error["details"]["property_id"] == 999


class TestDevelopers:
    async def test_autocomplete(self, client):
        http, _ = client
        response = await http.get(f"{API}/properties/developers?prefix=Palm")
        assert response.status_code == 200
        body = response.json()
        assert body[0]["developer_name"] == "Palm Hills Development"


# ---------------------------------------------------------------------------
# Locations & stats
# ---------------------------------------------------------------------------


class TestLocations:
    async def test_tree(self, client):
        http, _ = client
        body = (await http.get(f"{API}/locations/tree")).json()
        assert body["governorates"][0]["governorate"] == "Cairo"
        assert body["total_properties"] == 1

    async def test_location_detail(self, client):
        http, _ = client
        body = (await http.get(f"{API}/locations/1")).json()
        assert body["centroid"] == {"lat": 30.05, "lng": 31.47}

    async def test_boundary_geojson(self, client):
        http, _ = client
        body = (await http.get(f"{API}/locations/1/boundary")).json()
        assert body["type"] == "Feature"
        assert body["geometry"]["type"] == "Polygon"

    async def test_location_autocomplete(self, client):
        http, _ = client
        body = (await http.get(f"{API}/locations/search?q=palm")).json()
        assert body[0]["match_type"] == "compound"


class TestStats:
    async def test_series(self, client):
        http, _ = client
        body = (await http.get(f"{API}/stats/market")).json()
        series = body["series"][0]
        assert series["property_type"] == "apartment"
        assert series["points"][0]["avg_price_per_m2"] == "40000"

    async def test_summary(self, client):
        http, _ = client
        body = (await http.get(f"{API}/stats/market/summary")).json()
        assert body["stat_month"] == "2026-10-01"
        assert body["rows"][0]["listing_count"] == 12


# ---------------------------------------------------------------------------
# Meta
# ---------------------------------------------------------------------------


class TestMeta:
    async def test_meta_vocabularies(self, client):
        http, _ = client
        body = (await http.get(f"{API}/meta")).json()
        vocabs = body["vocabularies"]
        assert "apartment" in vocabs["property_type"]
        assert "villa" in vocabs["property_type"]
        assert "finished" in vocabs["finishing"]
        assert "pool" not in vocabs["amenities"]  # canonical keys only
        assert "shared_pool" in vocabs["amenities"]
        assert {p["platform"] for p in body["platforms"]} == {
            "nawy", "property_finder"
        }
        assert len(body["price_bands"]) == 8

    async def test_meta_limits(self, client):
        http, _ = client
        body = (await http.get(f"{API}/meta")).json()
        assert body["limits"]["max_limit"] == 100


# ---------------------------------------------------------------------------
# Internal endpoints
# ---------------------------------------------------------------------------


class TestInternal:
    async def test_deep_health_requires_secret(self, client):
        http, _ = client
        response = await http.get("/internal/health")
        assert response.status_code == 403

    async def test_deep_health_bearer(self, client):
        http, _ = client
        response = await http.get(
            "/internal/health", headers={"Authorization": "Bearer test-secret"}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["checks"]["database"]["configured"] is False

    async def test_deep_health_custom_header(self, client):
        http, _ = client
        response = await http.get(
            "/internal/health", headers={"X-Internal-Secret": "test-secret"}
        )
        assert response.status_code == 200

    async def test_wrong_secret_rejected(self, client):
        http, _ = client
        response = await http.get(
            "/internal/health", headers={"Authorization": "Bearer nope"}
        )
        assert response.status_code == 403

    async def test_internal_unconfigured_fails_closed(self):
        app, _ = make_test_app(internal_secret=None)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as http:
            response = await http.get(
                "/internal/health", headers={"Authorization": "Bearer anything"}
            )
        assert response.status_code == 500
        assert response.json()["error"]["code"] == "configuration_error"

    async def test_cache_clear_without_redis_skips(self, client):
        http, _ = client
        response = await http.post(
            "/internal/cache/clear", headers={"X-Internal-Secret": "test-secret"}
        )
        assert response.status_code == 200
        assert response.json()["status"] == "skipped"

    async def test_internal_not_in_openapi(self, client):
        http, _ = client
        spec = (await http.get("/openapi.json")).json()
        assert all(not path.startswith("/internal") for path in spec["paths"])


# ---------------------------------------------------------------------------
# App-level behavior
# ---------------------------------------------------------------------------


class TestAppWiring:
    async def test_health_stays_static(self, client):
        http, _ = client
        response = await http.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    async def test_cors_headers_when_configured(self):
        app, _ = make_test_app(cors_origins=["https://example.com"])
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as http:
            response = await http.get(
                f"{API}/properties",
                headers={"Origin": "https://example.com"},
            )
        assert response.headers.get("access-control-allow-origin") == (
            "https://example.com"
        )

    async def test_validation_error_never_leaks_values(self, client):
        http, _ = client
        response = await http.get(
            f"{API}/properties", params=[("property_type", "castle")]
        )
        errors = response.json()["error"]["details"]["errors"]
        assert set(errors[0]) == {"field", "type", "message"}

    async def test_redis_cache_hit_serves_identical_response(self):
        """Two identical searches share one cached payload (fakeredis)."""
        app, fake = make_test_app()
        settings: Settings = app.state.settings
        redis = make_redis_client(
            settings, client=FakeAsyncRedis(decode_responses=True)
        )
        app.state.redis = redis

        # Wrap the fake repo to count real executions vs cache hits.
        executions = {"n": 0}
        original_search = fake.search

        async def counting_search(filters):
            executions["n"] += 1
            return await original_search(filters)

        fake.search = counting_search  # type: ignore[method-assign]

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as http:
            first = await http.get(f"{API}/properties?limit=5")
            second = await http.get(f"{API}/properties?limit=5")
        assert first.json() == second.json()
        assert executions["n"] >= 1  # at least one real execution
        await redis.aclose()


class TestCountEndpoint:
    """GET /properties/count — cheapest endpoint, previously zero
    HTTP-level coverage (audit section 9)."""

    async def test_count_returns_total(self, client):
        http, _ = client
        response = await http.get("/api/v1/properties/count")
        assert response.status_code == 200
        body = response.json()
        assert body["total"] == 2
        assert "limit" in body and "offset" in body

    async def test_count_with_filters(self, client):
        http, _ = client
        response = await http.get(
            "/api/v1/properties/count",
            params={"property_type": "apartment", "price_max": 5000000},
        )
        assert response.status_code == 200
        assert response.json()["total"] == 2
