"""Tests for the repository layer — caching, error mapping, shaping.

The repositories' own logic (cache write-back, error mapping, row
shaping) is dialect-independent, so these tests run the real session
path over aiosqlite with the geo columns created as plain BLOBs — the
``geography`` DDL itself is Postgres-only, and the Postgres-specific
SQL runs in the live verification script against real PostGIS.
"""

from __future__ import annotations

import pytest
from fakeredis import FakeAsyncRedis
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from src.core.exceptions import DatabaseError, NotFoundError
from src.db.repositories.locations import LocationsRepository
from src.db.repositories.market_stats import MarketStatsRepository
from src.db.repositories.properties import PropertiesRepository
from src.db.search import PropertySearchFilters
from src.services.redis_client import make_redis_client

# Minimal sqlite-compatible stand-ins for the production tables: the
# columns the repositories touch, with geography as plain BLOB.
_SQLITE_SCHEMA = [
    """
    CREATE TABLE locations (
        id INTEGER PRIMARY KEY,
        governorate VARCHAR(120),
        city VARCHAR(120),
        compound VARCHAR(160),
        name_normalized VARCHAR(200),
        geom BLOB,
        boundary BLOB,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """,
    """
    CREATE TABLE properties (
        id INTEGER PRIMARY KEY,
        property_type VARCHAR(40),
        size_m2 NUMERIC(8, 2),
        plot_size_m2 NUMERIC(8, 2),
        bedrooms SMALLINT,
        bathrooms SMALLINT,
        finishing VARCHAR(40),
        furnished BOOLEAN,
        delivery_year SMALLINT,
        completion_status VARCHAR(40),
        resale BOOLEAN,
        developer_name VARCHAR(160),
        location_id INTEGER REFERENCES locations(id),
        geom BLOB,
        title_normalized TEXT,
        description_normalized TEXT,
        tsv BLOB,
        features JSON,
        image_urls JSON DEFAULT '[]',
        floor_plan_urls JSON DEFAULT '[]',
        master_plan_url TEXT,
        price_egp NUMERIC(14, 2),
        embedding BLOB,
        is_active BOOLEAN DEFAULT 1,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """,
    """
    CREATE TABLE scraped_listings (
        id INTEGER PRIMARY KEY,
        property_id INTEGER REFERENCES properties(id),
        platform VARCHAR(40),
        source_id VARCHAR(64),
        source_url TEXT,
        listing_ref VARCHAR(80),
        broker_name VARCHAR(200),
        agent_name VARCHAR(200),
        listed_date TIMESTAMP,
        title_raw TEXT,
        title_normalized TEXT,
        lake_key TEXT,
        content_hash VARCHAR(64),
        first_seen_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        last_seen_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """,
    """
    CREATE TABLE financials (
        id INTEGER PRIMARY KEY,
        listing_id INTEGER UNIQUE REFERENCES scraped_listings(id),
        payment_scheme VARCHAR(30),
        payment_frequency VARCHAR(20),
        price_egp NUMERIC(14, 2),
        price_per_m2 NUMERIC(12, 2),
        down_payment_egp NUMERIC(14, 2),
        installment_years SMALLINT,
        monthly_payment_egp NUMERIC(12, 2),
        over_price_egp NUMERIC(14, 2),
        currency VARCHAR(8) DEFAULT 'EGP'
    )
    """,
    """
    CREATE TABLE market_stats (
        id INTEGER PRIMARY KEY,
        location_id INTEGER REFERENCES locations(id),
        property_type VARCHAR(40),
        stat_month DATE,
        avg_price_per_m2 NUMERIC(12, 2),
        min_price_per_m2 NUMERIC(12, 2),
        max_price_per_m2 NUMERIC(12, 2),
        avg_size_m2 NUMERIC(8, 2),
        listing_count INTEGER
    )
    """,
]


@pytest.fixture
async def sqlite_session():
    """A real session over sqlite with the repository-touched tables.

    GeoAlchemy2 compiles ``geography`` columns to ``AsBinary(col)`` on
    every ORM select regardless of dialect; sqlite needs that function
    registered (returns the blob untouched — geometry values are never
    read in these tests, only that the query executes).
    """
    engine = create_async_engine("sqlite+aiosqlite://")

    @event.listens_for(engine.sync_engine, "connect")
    def _register_geo_functions(dbapi_connection, _record):
        dbapi_connection.create_function("AsBinary", 1, lambda value: value)

    async with engine.begin() as connection:
        for ddl in _SQLITE_SCHEMA:
            await connection.execute(text(ddl))
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        yield session
    await engine.dispose()


@pytest.fixture
def redis(make_settings):
    return make_redis_client(
        make_settings(), client=FakeAsyncRedis(decode_responses=True)
    )


class TestCaching:
    async def test_search_writes_cache_and_second_call_hits(
        self, sqlite_session, redis
    ):
        repo = PropertiesRepository(sqlite_session, redis=redis)
        filters = PropertySearchFilters()
        # First call executes (against sqlite — no data, empty result).
        items, total = await repo.search(filters)
        assert items == [] and total == 0
        # The cache entry exists under the derived key.
        key = f"props:v1:search:{filters.cache_key()}"
        cached = await redis.get_json(key)
        assert cached is not None
        assert cached == {"items": [], "total": 0}
        # Second call is served from the cache (identical answer).
        items2, total2 = await repo.search(filters)
        assert (items2, total2) == (items, total)

    async def test_cache_version_partitions_entries(self, sqlite_session, redis):
        v1 = PropertiesRepository(sqlite_session, redis=redis, cache_version="v1")
        v2 = PropertiesRepository(sqlite_session, redis=redis, cache_version="v2")
        await v1.count(PropertySearchFilters())
        await v2.count(PropertySearchFilters())
        keys = await redis.raw.keys(f"{redis.namespace}:props:*")
        assert any(":v1:" in key for key in keys)
        assert any(":v2:" in key for key in keys)
        # same filters, different versions → distinct entries
        assert len(keys) == 2

    async def test_no_redis_degrades_to_direct_execution(self, sqlite_session):
        repo = PropertiesRepository(sqlite_session, redis=None)
        items, total = await repo.search(PropertySearchFilters())
        assert items == [] and total == 0  # no cache, still answers

    async def test_deep_offsets_not_cached(self, sqlite_session, redis):
        repo = PropertiesRepository(sqlite_session, redis=redis)
        filters = PropertySearchFilters(offset=500)
        await repo.search(filters)
        # Keys are props:<version>:search:<hash> — the pattern spans the
        # version segment, so this asserts a real absence (a
        # version-blind pattern here matched nothing even on success,
        # making the test vacuous).
        keys = await redis.raw.keys(f"{redis.namespace}:props:*:search:*")
        assert keys == []  # shallow pages only, by is_cacheable()
        # Positive control: the same search IS cached at a shallow
        # offset — proving the pattern above would see a hit.
        await repo.search(PropertySearchFilters())
        keys = await redis.raw.keys(f"{redis.namespace}:props:*:search:*")
        assert len(keys) == 1


class TestErrorMapping:
    async def test_detail_not_found_raises_404(self, sqlite_session):
        repo = PropertiesRepository(sqlite_session, redis=None)
        with pytest.raises(NotFoundError):
            await repo.get_detail(9999)

    async def test_sql_error_maps_to_database_error(self, sqlite_session, monkeypatch):
        repo = PropertiesRepository(sqlite_session, redis=None)
        # Simulate a driver error at execution time: the repository maps
        # every SQLAlchemyError to DatabaseError with the operation name.
        from src.db.repositories import properties as properties_repo_module
        from sqlalchemy.exc import OperationalError

        def boom(*args, **kwargs):
            raise OperationalError("SELECT 1", {}, Exception("boom"))

        monkeypatch.setattr(properties_repo_module, "build_property_select", boom)
        with pytest.raises(DatabaseError):
            await repo.search(PropertySearchFilters())

    async def test_repository_error_carries_operation(self, sqlite_session, monkeypatch):
        repo = PropertiesRepository(sqlite_session, redis=None)
        from src.db.repositories import properties as properties_repo_module
        from sqlalchemy.exc import OperationalError

        def boom(*args, **kwargs):
            raise OperationalError("SELECT 1", {}, Exception("boom"))

        monkeypatch.setattr(properties_repo_module, "build_facets_select", boom)
        with pytest.raises(DatabaseError) as error_info:
            await repo.facets(PropertySearchFilters())
        assert error_info.value.details["operation"] == "facets"


class TestLocationsRepository:
    async def test_tree_on_empty_database(self, sqlite_session, redis):
        repo = LocationsRepository(sqlite_session, redis=redis)
        tree = await repo.tree()
        assert tree["governorates"] == []
        assert tree["total_properties"] == 0
        # cached after first build
        cached = await redis.get_json("locs:v1:tree")
        assert cached == tree

    async def test_boundary_missing_location_404(self, sqlite_session):
        repo = LocationsRepository(sqlite_session, redis=None)
        with pytest.raises(NotFoundError):
            await repo.boundary(1234)

    async def test_autocomplete_empty_query_short_circuits(self, sqlite_session):
        repo = LocationsRepository(sqlite_session, redis=None)
        assert await repo.autocomplete("   ") == []


class TestMarketStatsRepository:
    async def test_series_empty_database(self, sqlite_session):
        repo = MarketStatsRepository(sqlite_session, redis=None)
        assert await repo.series() == []

    async def test_summary_empty_database(self, sqlite_session):
        repo = MarketStatsRepository(sqlite_session, redis=None)
        assert await repo.summary() == []

    async def test_series_writes_cache_and_second_call_hits(
        self, sqlite_session, redis
    ):
        """H4: the stats endpoints must touch Redis — the second read
        is served from the cache, and an execution counter on the
        session proves no SQL ran for it."""
        repo = MarketStatsRepository(sqlite_session, redis=redis)
        executions = {"count": 0}
        original_execute = sqlite_session.execute

        async def counting_execute(*args, **kwargs):
            executions["count"] += 1
            return await original_execute(*args, **kwargs)

        sqlite_session.execute = counting_execute  # type: ignore[method-assign]
        first = await repo.series()
        assert first == []
        after_first = executions["count"]
        assert after_first >= 1  # the first read executed SQL
        second = await repo.series()
        assert second == first
        assert executions["count"] == after_first  # cache hit: no SQL

    async def test_summary_writes_cache_and_second_call_hits(
        self, sqlite_session, redis
    ):
        repo = MarketStatsRepository(sqlite_session, redis=redis)
        first = await repo.summary()
        second = await repo.summary()
        assert second == first
        # The entry exists under the stats namespace and both calls
        # returned the same cached payload.
        keys = await redis.raw.keys(f"{redis.namespace}:stats:*")
        assert len(keys) == 1

    async def test_series_no_redis_degrades_to_direct(self, sqlite_session):
        repo = MarketStatsRepository(sqlite_session, redis=None)
        assert await repo.series() == []


class TestGeometryConversion:
    def test_wkb_none_stays_none(self):
        from src.db.repositories.properties import _wkb_to_geojson

        assert _wkb_to_geojson(None) is None

    def test_wkb_garbage_is_never_fatal(self):
        from src.db.repositories.properties import _wkb_to_geojson

        class FakeWKB:
            data = b"not-a-point"

        assert _wkb_to_geojson(FakeWKB()) is None

    def test_wkb_point_roundtrip(self):
        from geoalchemy2 import WKBElement
        from shapely.geometry import Point
        from shapely import wkb as shapely_wkb
        from src.db.repositories.properties import _wkb_to_geojson

        point = Point(31.47, 30.05)
        element = WKBElement(shapely_wkb.dumps(point), srid=4326)
        geojson = _wkb_to_geojson(element)
        assert geojson == {"type": "Point", "coordinates": [31.47, 30.05]}


class TestPriceStatsDecimalSerialization:
    """C2 regression: the cached price-stats payload must be JSON-native
    (Decimal money stringified before _store), so a cache write can
    never 500 the endpoint."""

    async def test_price_stats_caches_decimals(self, sqlite_session, redis):
        """percentile_cont is Postgres-only, so the aggregate row is
        faked at the execute seam — what this asserts is the repo's
        cache-write path: Decimals stringified, JSON round-trips."""
        from decimal import Decimal
        from src.db.search import PropertySearchFilters

        class _Row:
            _mapping = {
                "count": 2,
                "min_price": Decimal("1000000.00"),
                "max_price": Decimal("9000000.00"),
                "avg_price": Decimal("5000000.00"),
                "median_price": Decimal("4800000.00"),
                "p90_price": Decimal("8500000.00"),
                "min_price_per_m2": Decimal("10000.00"),
                "max_price_per_m2": Decimal("90000.00"),
                "avg_price_per_m2": Decimal("50000.00"),
                "median_price_per_m2": Decimal("48000.00"),
                "p90_price_per_m2": Decimal("85000.00"),
            }

        class _Result:
            def one(self):
                return _Row()

        original_execute = sqlite_session.execute

        async def fake_execute(*args, **kwargs):
            return _Result()

        sqlite_session.execute = fake_execute  # type: ignore[method-assign]
        try:
            repo = PropertiesRepository(sqlite_session, redis=redis)
            stats = await repo.price_stats(PropertySearchFilters())
        finally:
            sqlite_session.execute = original_execute
        assert stats["min_price"] == "1000000"
        # Keys are props:<version>:pstats:<hash> — the pattern must
        # span the version segment.
        keys = await redis.raw.keys(f"{redis.namespace}:props:*:pstats:*")
        assert len(keys) == 1
        import json as _json
        cached = _json.loads(await redis.raw.get(keys[0]))
        assert cached == stats  # JSON-native: the write never raised

    async def test_price_stats_stringifies_decimal_values(self):
        from decimal import Decimal
        from src.db.repositories.properties import _dec
        row = {
            "count": 2,
            "min_price": Decimal("1000000"),
            "p90_price_per_m2": Decimal("12345.67"),
        }
        cleaned = {
            k: _dec(v) if isinstance(v, Decimal) else v
            for k, v in row.items()
        }
        import json
        json.dumps(cleaned)  # must not raise
        assert cleaned["min_price"] == "1000000"
