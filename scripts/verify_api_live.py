#!/usr/bin/env python3
"""Live verification: the full API stack against the real Neon Postgres 18.

Targets the actual configured database — ``--database-url``, else the
``DATABASE_URL`` environment variable, else ``Settings`` (which reads the
repo's ``.env``) — the exact precedence ``alembic/env.py`` uses, so the
script always checks the same database the app and migrations use.

The run is read-only against the seeded data: every check's expected
value is *computed from the database itself* over an asyncpg connection
(mirroring each endpoint's SQL semantics), then compared to the HTTP
response from the real FastAPI app (real engine, fakeredis cache). A
mismatch is a genuine API bug — there is no hardcoded fixture arithmetic
to go stale.

Steps:

1. Resolve the target URL; connect over asyncpg and verify the server
   (PostgreSQL 18 expected by default), the four extensions, and the
   migration state (alembic_version at head).
2. Probe the data: at least one active property, one located property,
   one financial row — every check group reports what it found instead
   of failing on an empty database.
3. Boot the FastAPI app (real asyncpg engine + fakeredis) and exercise
   every endpoint over HTTP, comparing each response to the SQL-computed
   expectation: search filters (each group), facets, map GeoJSON, price
   stats, detail, locations tree/boundary/autocomplete, stats, meta,
   internal health + cache clear, CORS, the error envelope, cache
   identity.

Optional, explicitly flagged (never by default — the target may be the
real seeded Neon database):

* ``--migrate``        — run ``alembic upgrade head`` first.
* ``--seed-fixture``   — load the small representative fixture through
                         the real models (TRUNCATEs the tables first:
                         destructive, meant for a scratch branch).

Usage::

    python scripts/verify_api_live.py                     # verify as-is
    python scripts/verify_api_live.py --migrate           # migrate, then verify
    python scripts/verify_api_live.py --seed-fixture      # reset + seed fixture
    python scripts/verify_api_live.py --database-url postgresql://...

Environment: ``DATABASE_URL`` (or the repo ``.env``) must point at a
database with the migrations applied. CI runs this script on every push
against a disposable Postgres 18 + PostGIS + pgvector service with
``--migrate --seed-fixture`` (job ``live-verify`` in
.github/workflows/ci.yml) — that is the only tier that exercises the
Postgres-only behaviors (FTS tokenization, JSONB containment, PostGIS,
HNSW, ``percentile_cont``). Locally, point it at a scratch branch, never
the production database, when using ``--seed-fixture``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from decimal import Decimal
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse, urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PASS: list[str] = []
FAIL: list[str] = []
SKIPPED: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    if condition:
        PASS.append(name)
        print(f"  ✓ {name}")
    else:
        FAIL.append(f"{name} — {detail}")
        print(f"  ✗ {name} — {detail}")


def skip(name: str, reason: str) -> None:
    SKIPPED.append(f"{name} — {reason}")
    print(f"  - {name} skipped ({reason})")


# ---------------------------------------------------------------------------
# 1. Target resolution — same precedence as alembic/env.py
# ---------------------------------------------------------------------------

EXPECTED_EXTENSIONS = ("postgis", "vector", "pg_trgm", "unaccent")


def resolve_target_url(cli_url: str | None) -> str:
    """``--database-url`` > ``DATABASE_URL`` env > ``Settings`` (.env)."""
    if cli_url:
        return cli_url
    env_url = os.environ.get("DATABASE_URL")
    if env_url:
        return env_url
    from src.core.config import Settings

    settings = Settings()  # reads the repo .env, if present
    if not settings.database_url:
        raise SystemExit(
            "No database target: pass --database-url, set DATABASE_URL, "
            "or put DATABASE_URL in the repo .env (see .env.example)."
        )
    return settings.database_url


def to_asyncpg_url(url: str) -> str:
    """Neon hands out ``postgresql://…`` (or the deprecated ``postgres://``);
    the app engine and Alembic want the asyncpg driver prefix. Driver-
    qualified URLs pass through untouched (same rule as config/env.py)."""
    if url.startswith("postgresql+"):
        return url
    if url.startswith("postgres://"):
        return "postgresql+asyncpg://" + url[len("postgres://") :]
    return "postgresql+asyncpg://" + url[len("postgresql://") :]


def split_asyncpg_ssl(url: str) -> tuple[str, dict[str, object]]:
    """Extract ``sslmode`` / ``ssl`` from URL query params into ``connect_args``.

    SQLAlchemy's asyncpg dialect forwards unknown URL query parameters (such
    as ``sslmode=require``) as keyword arguments to ``asyncpg.connect()``,
    which rejects ``sslmode``. Moving it into ``connect_args={"ssl": "require"}``
    only when present supports both Neon (SSL required) and local/CI Postgres
    (plain TCP).
    """
    parts = urlsplit(url)
    qs = parse_qs(parts.query, keep_blank_values=True)

    sslmode_vals = qs.pop("sslmode", None)
    ssl_vals = qs.pop("ssl", None)

    connect_args: dict[str, object] = {}
    raw_ssl = (
        sslmode_vals[0]
        if sslmode_vals
        else (ssl_vals[0] if ssl_vals else None)
    )
    if raw_ssl is not None:
        val = raw_ssl.strip().lower()
        if val in ("require", "true", "1"):
            connect_args["ssl"] = "require"
        elif val in ("verify-ca", "verify-full", "prefer", "allow"):
            connect_args["ssl"] = val
        elif val in ("disable", "false", "0"):
            connect_args["ssl"] = False

    new_query = urlencode(qs, doseq=True)
    clean_url = urlunsplit(
        (parts.scheme, parts.netloc, parts.path, new_query, parts.fragment)
    )
    return clean_url, connect_args


# ---------------------------------------------------------------------------
# 2. asyncpg verification connection
# ---------------------------------------------------------------------------


async def make_admin_conn(database_url: str):
    """asyncpg connection to the target database.

    Strips any SQLAlchemy driver prefix and maps ``sslmode`` / ``ssl`` query
    parameters into ``connect_args`` (``ssl="require"`` when requested).
    """
    import asyncpg

    url = database_url
    for prefix in ("postgresql+asyncpg://", "postgresql+psycopg2://"):
        if url.startswith(prefix):
            url = "postgresql://" + url[len(prefix) :]
            break
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://") :]

    clean_url, connect_args = split_asyncpg_ssl(url)
    return await asyncpg.connect(clean_url, **connect_args)


async def verify_server(conn, *, expect_major: int) -> dict[str, object]:
    """Server version, extensions, migration state — printed and checked."""
    info: dict[str, object] = {}
    version = await conn.fetchval("SELECT version()")
    info["version"] = version
    major = int(version.split()[1].split(".")[0])
    check(
        f"server: PostgreSQL major == {expect_major}",
        major == expect_major,
        f"connected to PostgreSQL {major} ({version.split()[0]} …)",
    )

    rows = await conn.fetch(
        "SELECT extname, extversion FROM pg_extension "
        "WHERE extname::text = ANY($1::text[]) ORDER BY extname",
        list(EXPECTED_EXTENSIONS),
    )
    found = {row["extname"]: row["extversion"] for row in rows}
    for name in EXPECTED_EXTENSIONS:
        check(
            f"extension {name} present",
            name in found,
            "not installed on this database",
        )
    info["extensions"] = found

    row = await conn.fetchrow("SELECT version_num FROM alembic_version")
    head = _alembic_head()
    check(
        f"migrations at head ({head})",
        row is not None and row["version_num"] == head,
        f"alembic_version={'None' if row is None else row['version_num']}",
    )
    return info


def _alembic_head() -> str | None:
    """The head revision id of the local migration chain (offline)."""
    try:
        from alembic.config import Config
        from alembic.script import ScriptDirectory

        config = Config(str(ROOT / "alembic.ini"))
        script = ScriptDirectory.from_config(config)
        return script.get_current_head()
    except Exception as error:  # a broken chain should fail loudly later
        print(f"  ! could not read alembic head: {error}")
        return None


# ---------------------------------------------------------------------------
# 3. Data probe — the checks describe what they found
# ---------------------------------------------------------------------------


class DataProbe:
    """One row of context per check group, straight from the database."""

    def __init__(self, conn) -> None:
        self.conn = conn

    async def scalar(self, sql: str, params: tuple = ()) -> object:
        return await self.conn.fetchval(sql, *params)

    async def one(self, sql: str, params: tuple = ()):
        return await self.conn.fetchrow(sql, *params)

    async def all(self, sql: str, params: tuple = ()) -> list:
        return await self.conn.fetch(sql, *params)

    # -- the anchors every check group derives from ----------------------

    async def active_property(self):
        """(id, type, loc_id) of a property with the richest coverage:
        active, located, with listings + financials — the detail check's
        subject."""
        return await self.one(
            """
            SELECT p.id, p.property_type, p.location_id
            FROM properties p
            WHERE p.is_active
              AND p.geom IS NOT NULL
              AND EXISTS (SELECT 1 FROM scraped_listings sl
                          WHERE sl.property_id = p.id)
              AND EXISTS (SELECT 1 FROM scraped_listings sl
                          JOIN financials f ON f.listing_id = sl.id
                          WHERE sl.property_id = p.id)
            ORDER BY p.id
            LIMIT 1
            """
        )

    async def located_point(self) -> tuple[float, float] | None:
        """(lat, lng) of a located property, for the radius checks."""
        row = await self.one(
            "SELECT ST_Y(geom::geometry), ST_X(geom::geometry) "
            "FROM properties WHERE geom IS NOT NULL AND is_active "
            "ORDER BY id LIMIT 1"
        )
        return (float(row[0]), float(row[1])) if row else None

    async def compound_with_boundary(self):
        return await self.one(
            "SELECT id FROM locations WHERE boundary IS NOT NULL "
            "ORDER BY id LIMIT 1"
        )

    async def market_stat_row(self):
        return await self.one(
            "SELECT location_id, property_type FROM market_stats "
            "ORDER BY stat_month DESC, location_id LIMIT 1"
        )


# ---------------------------------------------------------------------------
# 4. SQL-mirrored expectations (the heart of the data-driven checks)
# ---------------------------------------------------------------------------


async def expected_count(
    probe: DataProbe, where: str, params: tuple = ()
) -> int:
    """Count of active properties matching a raw SQL predicate — the exact
    semantics each API filter must reproduce."""
    return int(
        await probe.scalar(
            f"SELECT count(*) FROM properties p WHERE p.is_active AND ({where})",
            params,
        )
        or 0
    )


async def expected_fts_count(probe: DataProbe, query: str) -> int:
    """FTS through the same generated column + 'simple' config the builder
    uses, with the same Arabic normalization the API applies to ``q``."""
    from src.etl.arabic import normalize_text

    normalized = normalize_text(query) or ""
    return int(
        await probe.scalar(
            "SELECT count(*) FROM properties p "
            "WHERE p.is_active AND p.tsv @@ plainto_tsquery('simple', $1)",
            (normalized,),
        )
        or 0
    )


async def expected_radius_count(
    probe: DataProbe, lat: float, lng: float, radius_m: int
) -> int:
    return int(
        await probe.scalar(
            "SELECT count(*) FROM properties p WHERE p.is_active "
            "AND ST_DWithin(p.geom, "
            "ST_SetSRID(ST_MakePoint($1, $2), 4326)::geography, $3)",
            (lng, lat, float(radius_m)),
        )
        or 0
    )


async def expected_amenities_count(
    probe: DataProbe, amenities: list[str]
) -> int:
    """JSONB containment — the same ``features @> '{"amenities": […]}'``
    the builder emits (AND semantics over the amenity list)."""
    return int(
        await probe.scalar(
            "SELECT count(*) FROM properties p WHERE p.is_active "
            "AND p.features @> $1::jsonb",
            (json.dumps({"amenities": sorted(amenities)}),),
        )
        or 0
    )


async def expected_financial_count(
    probe: DataProbe, scheme: str, min_years: int | None = None
) -> int:
    where = "f.payment_scheme = $1"
    params: list[object] = [scheme]
    if min_years is not None:
        where += " AND f.installment_years >= $2"
        params.append(min_years)
    return int(
        await probe.scalar(
            f"""
            SELECT count(DISTINCT p.id) FROM properties p
            WHERE p.is_active AND EXISTS (
                SELECT 1 FROM scraped_listings sl
                JOIN financials f ON f.listing_id = sl.id
                WHERE sl.property_id = p.id AND {where}
            )
            """,
            tuple(params),
        )
        or 0
    )


async def expected_platform_count(probe: DataProbe, platform: str) -> int:
    return int(
        await probe.scalar(
            """
            SELECT count(DISTINCT p.id) FROM properties p
            WHERE p.is_active AND EXISTS (
                SELECT 1 FROM scraped_listings sl
                WHERE sl.property_id = p.id AND sl.platform = $1
            )
            """,
            (platform,),
        )
        or 0
    )


async def expected_location_count(probe: DataProbe, city_key: str) -> int:
    """City filter — the canonical-key-or-display semantics of
    ``_location_any``: ``name_normalized = key`` OR
    ``replace(lower(city), ' ', '_') = key``."""
    return int(
        await probe.scalar(
            """
            SELECT count(*) FROM properties p
            JOIN locations l ON l.id = p.location_id
            WHERE p.is_active
              AND (l.name_normalized = $1
                   OR replace(lower(l.city), ' ', '_') = $1)
            """,
            (city_key,),
        )
        or 0
    )


async def expected_type_in_location(
    probe: DataProbe, city_key: str, property_type: str
) -> int:
    return int(
        await probe.scalar(
            """
            SELECT count(*) FROM properties p
            JOIN locations l ON l.id = p.location_id
            WHERE p.is_active AND p.property_type = $1
              AND (l.name_normalized = $2
                   OR replace(lower(l.city), ' ', '_') = $2)
            """,
            (property_type, city_key),
        )
        or 0
    )


async def expected_compound_count(probe: DataProbe, compound: str) -> int:
    return int(
        await probe.scalar(
            """
            SELECT count(*) FROM properties p
            JOIN locations l ON l.id = p.location_id
            WHERE p.is_active
              AND (l.name_normalized = $1 OR lower(l.compound) = $1)
            """,
            (compound.lower(),),
        )
        or 0
    )


async def expected_price_band_count(probe: DataProbe, band_id: str) -> int:
    from src.db.search import PRICE_BANDS

    band = next((b for b in PRICE_BANDS if b[2] == band_id), None)
    if band is None:
        return 0
    low, high, _ = band
    if high is None:
        where, params = "p.price_egp >= $1", (low,)
    else:
        where, params = "p.price_egp >= $1 AND p.price_egp < $2", (low, high)
    return int(
        await probe.scalar(
            f"SELECT count(*) FROM properties p WHERE p.is_active AND {where}",
            params,
        )
        or 0
    )


async def expected_price_stats(probe: DataProbe) -> dict[str, object]:
    row = await probe.one(
        """
        SELECT count(*),
               min(price_egp), max(price_egp), avg(price_egp),
               percentile_cont(0.5) WITHIN GROUP (ORDER BY price_egp)
        FROM properties WHERE is_active
        """
    )
    assert row is not None
    return {
        "count": int(row[0]),
        "min_price": _dec(row[1]),
        "max_price": _dec(row[2]),
        "avg_price": _dec(row[3]),
        "median_price": _dec(row[4]),
    }


def _dec(value) -> str | None:
    if value is None:
        return None
    return (
        format(value.normalize(), "f")
        if hasattr(value, "normalize")
        else str(value)
    )


# ---------------------------------------------------------------------------
# 5. The API exercise
# ---------------------------------------------------------------------------


async def verify_schema(database_url: str, *, expect_major: int) -> None:
    conn = await make_admin_conn(database_url)
    try:
        await verify_server(conn, expect_major=expect_major)
    finally:
        await conn.close()


async def exercise_api(asyncpg_url: str, internal_secret: str) -> None:
    from fakeredis import FakeAsyncRedis
    from httpx2 import ASGITransport, AsyncClient

    from src.core.config import Settings
    from src.main import create_app, lifespan
    from src.services.redis_client import make_redis_client

    settings = Settings(
        _env_file=None,
        environment="test",
        database_url=asyncpg_url,
        internal_api_secret=internal_secret,
        cors_origins=["https://demo.example.com"],
    )
    app = create_app(settings)
    app.state.redis = make_redis_client(
        settings, client=FakeAsyncRedis(decode_responses=True)
    )

    admin_conn = await make_admin_conn(asyncpg_url)
    probe = DataProbe(admin_conn)

    try:
        transport = ASGITransport(app=app)
        async with lifespan(app):  # wires the real engine + session factory
            async with AsyncClient(
                transport=transport, base_url="http://verify"
            ) as http:
                await _run_checks(http, probe)
    finally:
        await admin_conn.close()


async def _run_checks(http, probe: DataProbe) -> None:
    API = "/api/v1"

    # -- anchors ----------------------------------------------------------
    anchor = await probe.active_property()
    point = await probe.located_point()
    boundary_loc = await probe.compound_with_boundary()
    stat_row = await probe.market_stat_row()
    total = await expected_count(probe, "TRUE")

    print(
        f"\n  data: {total} active properties "
        f"(anchor property: {anchor[0] if anchor else None}, "
        f"located point: {point}, boundary location: "
        f"{boundary_loc[0] if boundary_loc else None})"
    )

    print("\n── properties: listing endpoint ──")
    r = await http.get(f"{API}/properties")
    check("list: 200", r.status_code == 200, r.text[:200])
    body = r.json()
    check(
        "list: total matches SQL count",
        body["pagination"]["total"] == total,
        f"api={body['pagination']['total']} sql={total}",
    )
    check(
        "list: money as exact string",
        all(
            isinstance(i.get("price_egp"), (str, type(None)))
            for i in body["items"]
        ),
    )
    check(
        "list: pagination fields",
        {"total", "limit", "offset"} <= set(body["pagination"]),
    )

    if anchor:
        type_here = anchor[1]
        expected = await expected_count(
            probe, "p.property_type = $1", (type_here,)
        )
        r = await http.get(
            f"{API}/properties", params=[("property_type", type_here)]
        )
        check(
            f"list: filter type={type_here}",
            r.json()["pagination"]["total"] == expected,
            f"api={r.json()['pagination']['total']} sql={expected}",
        )

        # resale
        expected = await expected_count(probe, "p.resale IS TRUE")
        r = await http.get(f"{API}/properties", params=[("resale", "true")])
        check(
            "list: resale filter",
            r.json()["pagination"]["total"] == expected,
            f"api={r.json()['pagination']['total']} sql={expected}",
        )

        # delivery year
        expected = await expected_count(
            probe, "p.delivery_year IS NOT NULL AND p.delivery_year >= 2027"
        )
        r = await http.get(
            f"{API}/properties", params=[("delivery_year_min", "2027")]
        )
        check(
            "list: delivery_year_min",
            r.json()["pagination"]["total"] == expected,
            f"api={r.json()['pagination']['total']} sql={expected}",
        )

        # price range from the data itself (between min and max price)
        price_row = await probe.one(
            "SELECT min(price_egp), max(price_egp) FROM properties "
            "WHERE is_active AND price_egp IS NOT NULL"
        )
        lo, hi = (price_row[0], price_row[1]) if price_row else (None, None)
        if lo is not None and hi is not None and hi > lo:
            mid = (lo + hi) / 2
            expected = await expected_count(
                probe, "p.price_egp >= $1 AND p.price_egp <= $2", (lo, mid)
            )
            r = await http.get(
                f"{API}/properties",
                params=[
                    ("price_min", str(int(lo))),
                    ("price_max", str(int(mid))),
                ],
            )
            check(
                "list: price range (data-derived)",
                r.json()["pagination"]["total"] == expected,
                f"api={r.json()['pagination']['total']} sql={expected}",
            )
    else:
        skip("list: filter checks", "no active property with listings")

    # amenities (AND semantics)
    amenity = await probe.scalar(
        "SELECT jsonb_array_elements_text(features->'amenities') "
        "FROM properties WHERE is_active AND features ? 'amenities' LIMIT 1"
    )
    if amenity:
        expected = await expected_amenities_count(probe, [amenity])
        r = await http.get(f"{API}/properties", params=[("amenities", amenity)])
        check(
            f"list: amenities contains '{amenity}' (jsonb @>)",
            r.json()["pagination"]["total"] == expected,
            f"api={r.json()['pagination']['total']} sql={expected}",
        )
    else:
        skip("list: amenities filter", "no property with amenities")

    # full-text search (Arabic normalization + plainto_tsquery)
    fts_word = await probe.scalar(
        "SELECT word FROM ts_stat("
        "'SELECT tsv FROM properties WHERE is_active') "
        "ORDER BY nentry DESC, word LIMIT 1"
    )
    if fts_word:
        expected = await expected_fts_count(probe, fts_word)
        r = await http.get(f"{API}/properties", params=[("q", fts_word)])
        check(
            f"list: FTS q='{fts_word}' matches SQL tsv count",
            r.json()["pagination"]["total"] == expected,
            f"api={r.json()['pagination']['total']} sql={expected}",
        )

        expected = await expected_fts_count(probe, "شقة ١٠ مليون")
        r = await http.get(
            f"{API}/properties", params=[("q", "شقة ١٠ مليون")]
        )
        check(
            "list: Arabic FTS executes (normalized)",
            r.status_code == 200
            and r.json()["pagination"]["total"] == expected,
            f"api={r.json().get('pagination', {}).get('total')} sql={expected}",
        )
    else:
        skip("list: FTS checks", "no tsvector content")

    # geo radius + distance sort
    if point:
        lat, lng = point
        for radius in (2_000, 50_000):
            expected = await expected_radius_count(probe, lat, lng, radius)
            r = await http.get(
                f"{API}/properties",
                params=[
                    ("lat", str(lat)),
                    ("lng", str(lng)),
                    ("radius_m", str(radius)),
                ],
            )
            check(
                f"list: ST_DWithin radius {radius}m",
                r.json()["pagination"]["total"] == expected,
                f"api={r.json()['pagination']['total']} sql={expected}",
            )

        r = await http.get(
            f"{API}/properties",
            params=[
                ("lat", str(lat)),
                ("lng", str(lng)),
                ("radius_m", "50000"),
                ("sort", "distance"),
            ],
        )
        check(
            "list: distance sort executes",
            r.status_code == 200 and len(r.json()["items"]) > 0,
            r.text[:200],
        )
    else:
        skip("list: geo checks", "no located property")

    # city / compound filters (canonical key or display)
    city_key = await probe.scalar(
        "SELECT replace(lower(city), ' ', '_') FROM locations "
        "WHERE city IS NOT NULL AND compound IS NULL ORDER BY id LIMIT 1"
    ) or await probe.scalar(
        "SELECT name_normalized FROM locations "
        "WHERE compound IS NULL ORDER BY id LIMIT 1"
    )
    if city_key:
        expected = await expected_location_count(probe, city_key)
        r = await http.get(f"{API}/properties", params=[("cities", city_key)])
        check(
            f"list: city filter '{city_key}'",
            r.json()["pagination"]["total"] == expected,
            f"api={r.json()['pagination']['total']} sql={expected}",
        )

        if anchor:
            expected = await expected_type_in_location(
                probe, city_key, anchor[1]
            )
            r = await http.get(
                f"{API}/properties",
                params=[("cities", city_key), ("property_type", anchor[1])],
            )
            check(
                "list: city + type filter",
                r.json()["pagination"]["total"] == expected,
                f"api={r.json()['pagination']['total']} sql={expected}",
            )
    else:
        skip("list: city filter", "no city rows")

    compound = await probe.scalar(
        "SELECT compound FROM locations WHERE compound IS NOT NULL ORDER BY id LIMIT 1"
    )
    if compound:
        expected = await expected_compound_count(probe, compound)
        r = await http.get(
            f"{API}/properties", params=[("compounds", compound)]
        )
        check(
            f"list: compound filter '{compound}'",
            r.json()["pagination"]["total"] == expected,
            f"api={r.json()['pagination']['total']} sql={expected}",
        )
    else:
        skip("list: compound filter", "no compound rows")

    # financial EXISTS
    scheme = await probe.scalar(
        "SELECT DISTINCT payment_scheme FROM financials "
        "WHERE payment_scheme IS NOT NULL ORDER BY 1 LIMIT 1"
    )
    if scheme:
        expected = await expected_financial_count(probe, scheme)
        r = await http.get(
            f"{API}/properties", params=[("payment_scheme", scheme)]
        )
        check(
            f"list: financial EXISTS scheme={scheme}",
            r.json()["pagination"]["total"] == expected,
            f"api={r.json()['pagination']['total']} sql={expected}",
        )

        with_years = await probe.scalar(
            "SELECT min(installment_years) FROM financials "
            "WHERE installment_years IS NOT NULL"
        )
        if with_years is not None:
            expected = await expected_financial_count(
                probe, scheme, int(with_years)
            )
            r = await http.get(
                f"{API}/properties",
                params=[
                    ("payment_scheme", scheme),
                    ("installment_years_min", str(int(with_years))),
                ],
            )
            check(
                "list: financial EXISTS + installment years",
                r.json()["pagination"]["total"] == expected,
                f"api={r.json()['pagination']['total']} sql={expected}",
            )
    else:
        skip("list: financial checks", "no payment_scheme data")

    # platform EXISTS
    platform = await probe.scalar(
        "SELECT DISTINCT platform FROM scraped_listings ORDER BY 1 LIMIT 1"
    )
    if platform:
        expected = await expected_platform_count(probe, platform)
        r = await http.get(f"{API}/properties", params=[("platform", platform)])
        check(
            f"list: platform EXISTS platform={platform}",
            r.json()["pagination"]["total"] == expected,
            f"api={r.json()['pagination']['total']} sql={expected}",
        )
    else:
        skip("list: platform checks", "no listings")

    # developer prefix
    developer = await probe.scalar(
        "SELECT developer_name FROM properties "
        "WHERE is_active AND developer_name IS NOT NULL "
        "ORDER BY id LIMIT 1"
    )
    if developer:
        prefix = developer.split()[0][:4]
        r = await http.get(
            f"{API}/properties", params=[("developer_prefix", prefix)]
        )
        check(
            "list: developer prefix executes",
            r.status_code == 200 and r.json()["pagination"]["total"] >= 1,
            r.text[:200],
        )
    else:
        skip("list: developer prefix", "no developer data")

    # sort orders execute
    for sort in (
        "price_asc",
        "price_desc",
        "size_asc",
        "newest",
        "delivery_desc",
        "price_per_m2_asc",
    ):
        r = await http.get(f"{API}/properties", params=[("sort", sort)])
        check(
            f"list: sort={sort} executes", r.status_code == 200, r.text[:150]
        )
    r = await http.get(
        f"{API}/properties",
        params=[("sort", "relevance"), ("q", fts_word or "villa")],
    )
    check("list: sort=relevance executes (ts_rank)", r.status_code == 200)

    print("\n── properties: map / facets / stats ──")
    located_total = await expected_count(probe, "p.geom IS NOT NULL")
    r = await http.get(f"{API}/properties/map", params=[("limit", "100")])
    body = r.json()
    check("map: FeatureCollection", body["type"] == "FeatureCollection")
    check(
        "map: total == located matches",
        body["total"] == located_total,
        f"api={body['total']} sql={located_total}",
    )
    check(
        "map: GeoJSON points",
        all(f["geometry"]["type"] == "Point" for f in body["features"]),
    )
    check(
        "map: no heavy fields",
        all("description" not in f["properties"] for f in body["features"]),
    )

    r = await http.get(f"{API}/properties/facets")
    body = r.json()
    check(
        "facets: total matches SQL count",
        body["total"] == total,
        f"api={body['total']} sql={total}",
    )
    type_facets = {fv["value"]: fv["count"] for fv in body["property_type"]}
    sql_types = {
        row[0]: int(row[1])
        for row in await probe.all(
            "SELECT property_type, count(*) FROM properties "
            "WHERE is_active GROUP BY property_type"
        )
    }
    check(
        "facets: property_type counts match SQL",
        type_facets == sql_types,
        f"api={type_facets} sql={sql_types}",
    )
    bands = {fv["value"]: fv["count"] for fv in body["price_band"]}
    non_empty_band = next((b for b, c in bands.items() if c > 0), None)
    if non_empty_band:
        expected = await expected_price_band_count(probe, non_empty_band)
        check(
            f"facets: price band '{non_empty_band}' matches SQL",
            bands[non_empty_band] == expected,
            f"api={bands[non_empty_band]} sql={expected}",
        )
    # disjunctive: filtering one type must not zero the other types' counts
    if anchor:
        r = await http.get(
            f"{API}/properties/facets", params=[("property_type", anchor[1])]
        )
        types2 = {
            fv["value"]: fv["count"] for fv in r.json()["property_type"]
        }
        others = {t: c for t, c in types2.items() if t != anchor[1]}
        check(
            "facets: disjunctive (other types stay visible)",
            sum(others.values()) > 0,
            str(types2),
        )

    r = await http.get(f"{API}/properties/price-stats")
    body = r.json()
    expected_stats = await expected_price_stats(probe)
    check(
        "price-stats: count matches SQL",
        body["count"] == expected_stats["count"],
        f"api={body['count']} sql={expected_stats['count']}",
    )
    check(
        "price-stats: min/max match SQL",
        body["min_price"] == expected_stats["min_price"]
        and body["max_price"] == expected_stats["max_price"],
        f"api=({body['min_price']}, {body['max_price']}) "
        f"sql=({expected_stats['min_price']}, {expected_stats['max_price']})",
    )
    check(
        "price-stats: median present",
        body["median_price"] is not None or body["count"] == 0,
    )

    r = await http.get(f"{API}/properties/count")
    check("count: matches list total", r.json()["total"] == total, r.text)

    r = await http.get(
        f"{API}/properties/developers",
        params=[("prefix", (developer or "a")[:3])],
    )
    check(
        "developers: autocomplete executes",
        r.status_code == 200,
        r.text[:150],
    )

    print("\n── properties: detail ──")
    if anchor:
        prop_id = anchor[0]
        r = await http.get(f"{API}/properties/{prop_id}")
        body = r.json()
        sql_listings = int(
            await probe.scalar(
                "SELECT count(*) FROM scraped_listings WHERE property_id = $1",
                (prop_id,),
            )
            or 0
        )
        check(
            "detail: 200 with listings",
            r.status_code == 200 and len(body["listings"]) == sql_listings,
            f"api={len(body.get('listings', []))} sql={sql_listings}",
        )
        check(
            "detail: financials on listings",
            all(ad["financials"] is not None for ad in body["listings"])
            or sql_listings == 0,
        )
    else:
        skip("detail checks", "no anchor property")
    r = await http.get(f"{API}/properties/99999999")
    check(
        "detail: 404 envelope",
        r.status_code == 404 and r.json()["error"]["code"] == "not_found",
    )

    print("\n── locations ──")
    r = await http.get(f"{API}/locations/tree")
    body = r.json()
    sql_govs = int(
        await probe.scalar("SELECT count(DISTINCT governorate) FROM locations")
        or 0
    )
    check(
        "tree: governorate count matches SQL",
        len(body["governorates"]) == sql_govs,
        f"api={len(body['governorates'])} sql={sql_govs}",
    )
    sql_total = int(
        await probe.scalar("SELECT count(*) FROM properties WHERE is_active")
        or 0
    )
    check(
        "tree: total_properties matches SQL",
        body["total_properties"] == sql_total,
        f"api={body['total_properties']} sql={sql_total}",
    )

    # autocomplete: prefix of a real compound, and trigram typo tolerance
    if compound:
        r = await http.get(
            f"{API}/locations/search", params=[("q", compound[:5])]
        )
        check(
            "locations: autocomplete prefix",
            any(item.get("compound") == compound for item in r.json()),
            r.text[:200],
        )
        typoed = (
            compound[:3] + compound[-2:] if len(compound) > 6 else compound
        )
        r = await http.get(f"{API}/locations/search", params=[("q", typoed)])
        check(
            "locations: trigram similarity executes",
            r.status_code == 200,
            r.text[:200],
        )

    if boundary_loc:
        r = await http.get(f"{API}/locations/{boundary_loc[0]}/boundary")
        body = r.json()
        check(
            "locations: boundary polygon GeoJSON",
            r.status_code == 200
            and body["geometry"]["type"] == "Polygon"
            and len(body["geometry"]["coordinates"][0]) >= 4,
            r.text[:200],
        )
    else:
        skip("locations: boundary", "no location with boundary")

    no_boundary = await probe.scalar(
        "SELECT id FROM locations WHERE boundary IS NULL ORDER BY id LIMIT 1"
    )
    if no_boundary:
        r = await http.get(f"{API}/locations/{no_boundary}/boundary")
        check(
            "locations: boundary 404 when none",
            r.status_code == 404 and r.json()["error"]["code"] == "not_found",
        )

    some_loc = await probe.scalar("SELECT id FROM locations ORDER BY id LIMIT 1")
    if some_loc:
        r = await http.get(f"{API}/locations/{some_loc}")
        check(
            "locations: detail executes",
            r.status_code == 200 and "property_count" in r.json(),
            r.text[:200],
        )

    print("\n── stats & meta ──")
    if stat_row:
        loc_id, ptype = stat_row[0], stat_row[1]
        r = await http.get(
            f"{API}/stats/market", params=[("location_ids", str(loc_id))]
        )
        series = [
            s for s in r.json()["series"] if s["property_type"] == ptype
        ]
        sql_points = await probe.all(
            "SELECT stat_month FROM market_stats "
            "WHERE location_id = $1 AND property_type = $2 "
            "ORDER BY stat_month",
            (loc_id, ptype),
        )
        if series and sql_points:
            months = [p["stat_month"] for p in series[0]["points"]]
            check(
                "stats: series months chronological & complete",
                months == [row[0].isoformat() for row in sql_points],
                f"api={months} sql={[str(row[0]) for row in sql_points]}",
            )
        else:
            skip("stats: series content", "empty series for anchor slice")
    else:
        skip("stats: series checks", "no market_stats rows")

    r = await http.get(f"{API}/stats/market/summary")
    body = r.json()
    if body["rows"]:
        sql_latest = await probe.scalar("SELECT max(stat_month) FROM market_stats")
        check(
            "stats: summary latest month",
            body["stat_month"] == str(sql_latest),
            f"api={body['stat_month']} sql={sql_latest}",
        )
        avgs = [float(row["avg_price_per_m2"]) for row in body["rows"]]
        check("stats: summary ranked desc", avgs == sorted(avgs, reverse=True))
    else:
        skip("stats: summary checks", "no market_stats rows")

    r = await http.get(f"{API}/meta")
    body = r.json()
    check(
        "meta: vocabularies",
        "apartment" in body["vocabularies"]["property_type"]
        and "shared_pool" in body["vocabularies"]["amenities"],
    )
    check("meta: price bands", len(body["price_bands"]) == 8)
    sql_platforms = {
        row[0]
        for row in await probe.all("SELECT DISTINCT platform FROM scraped_listings")
    }
    check(
        "meta: platforms match SQL",
        {p["platform"] for p in body["platforms"]} == sql_platforms,
        f"api={sorted({p['platform'] for p in body['platforms']})} "
        f"sql={sorted(sql_platforms)}",
    )

    print("\n── internal & app-level ──")
    r = await http.get("/internal/health")
    check("internal: unauthenticated 403", r.status_code == 403)
    r = await http.get(
        "/internal/health", headers={"Authorization": "Bearer verify-secret"}
    )
    body = r.json()
    check(
        "internal: deep health ok (DB + version)",
        r.status_code == 200
        and body["status"] == "ok"
        and body["checks"]["database"]["ok"] is True,
        json.dumps(body),
    )
    r = await http.post(
        "/internal/cache/clear",
        headers={"X-Internal-Secret": "verify-secret"},
    )
    check("internal: cache clear", r.status_code == 200, r.text[:200])

    r = await http.get("/health")
    check("health: static 200", r.json() == {"status": "ok"})

    r = await http.get(
        f"{API}/properties", headers={"Origin": "https://demo.example.com"}
    )
    check(
        "cors: allowed origin",
        r.headers.get("access-control-allow-origin")
        == "https://demo.example.com",
    )

    r = await http.get(
        f"{API}/properties", params=[("property_type", "xwing")]
    )
    check(
        "validation: 422 envelope",
        r.status_code == 422
        and r.json()["error"]["code"] == "validation_error",
    )

    r1 = await http.get(f"{API}/properties?limit=3&sort=price_asc")
    r2 = await http.get(f"{API}/properties?limit=3&sort=price_asc")
    check("cache: identical responses", r1.json() == r2.json())

    check(
        "request-id: echoed on every response",
        "x-request-id" in {k.lower() for k in r2.headers},
    )


# ---------------------------------------------------------------------------
# 6. Optional: migrate / seed fixture (explicit flags only)
# ---------------------------------------------------------------------------


def run_migrations(asyncpg_url: str) -> None:
    from alembic import command
    from alembic.config import Config

    os.environ["DATABASE_URL"] = asyncpg_url
    config = Config(str(ROOT / "alembic.ini"))
    command.upgrade(config, "head")
    print("  alembic upgrade head done")


SEED_LOCATIONS = [
    # id, governorate, city, compound, name_normalized, lat, lng, boundary
    (1, "Cairo", "New Cairo", "Palm Hills", "palm hills", 30.0300, 31.4900, True),
    (2, "Cairo", "New Cairo", "Mountain View", "mountain view", 30.0100, 31.4700, False),
    (3, "Giza", "Sheikh Zayed", "Beverly Hills", "beverly hills", 30.0400, 30.7900, True),
    (4, "Giza", "6th of October", None, "6_october", 29.9200, 30.9200, False),
    (5, "Matrouh", "North Coast", "Marassi", "marassi", 31.1500, 29.4800, True),
]

SEED_PROPERTIES = [
    # (type, size, beds, baths, finishing, furnished, delivery, completion,
    #  resale, developer, loc, price, title, description, amenities,
    #  lat, lng, active)
    ("apartment", Decimal("120"), 2, 2, "finished", False, 2026, "ready", False,
     "Palm Hills Development", 1, Decimal("5400000"),
     "Apartment for sale in Palm Hills New Cairo",
     "2 bedrooms apartment finished with pool view installment available",
     ["shared_pool", "elevator", "parking"], 30.0310, 31.4910, True),
    ("apartment", Decimal("150"), 3, 2, "semi_finished", None, 2027,
     "off_plan_primary", False, "Palm Hills Development", 1, Decimal("6800000"),
     "Apartment for sale in Palm Hills New Cairo 3 bedrooms",
     "semi finished apartment delivery 2027 installment plan 8 years",
     ["shared_pool", "ac"], 30.0290, 31.4880, True),
    ("villa", Decimal("350"), 4, 4, "finished_ultra", None, 2025,
     "completed_primary", False, "Mountain View", 2, Decimal("28000000"),
     "Villa for sale in Mountain View iCity New Cairo",
     "ultra finished villa with private pool and garden first row",
     ["private_pool", "private_garden", "nanny_room"], 30.0110, 31.4710, True),
    ("townhouse", Decimal("220"), 3, 3, "core_and_shell", None, 2028,
     "off_plan_primary", False, "ORASCOM", 5, Decimal("18500000"),
     "Townhouse for sale in Marassi North Coast",
     "core and shell townhouse second row sea view north coast",
     ["sea_view", "shared_gym"], 31.1510, 29.4810, True),
    ("apartment", Decimal("95"), 2, 1, "finished", False, 2024, "ready", True,
     None, 3, Decimal("3900000"),
     "Apartment for resale in Beverly Hills Sheikh Zayed",
     "resale apartment ready to move over price 300000 Above contract",
     ["elevator", "parking"], 30.0410, 30.7910, True),
    ("villa", Decimal("400"), 5, 5, "finished", None, 2023, "ready", True,
     "Palm Hills Development", 1, Decimal("32000000"),
     "Villa for resale in Palm Hills New Cairo",
     "resale villa finished with private garden ready to move",
     ["private_garden", "private_pool"], 30.0320, 31.4920, True),
    ("apartment", Decimal("130"), 3, 2, "finished", False, 2026, "ready", False,
     "Bavarian Group", 4, Decimal("4100000"),
     "Apartment for sale in October Gardens",
     "finished apartment in october gardens installment 10 years",
     ["ac", "elevator"], 29.9210, 30.9210, True),
    ("apartment", Decimal("110"), 2, 1, "finished_furnished", True, 2025,
     "ready", True, None, 3, Decimal("4500000"),
     "Furnished apartment for resale in Beverly Hills",
     "fully furnished resale apartment sheikh zayed ready",
     ["elevator", "builtin_wardrobe"], 30.0420, 30.7920, True),
]

SEED_LISTINGS = [
    # (prop_idx, platform, source_id, broker, price, down, years, monthly,
    #  scheme, per_m2)
    (0, "nawy", "1001", "Nawy Broker A", Decimal("5400000"),
     Decimal("1000000"), 8, Decimal("45000"), "installments", Decimal("45000")),
    (0, "property_finder", "9001", "PF Broker B", Decimal("5500000"),
     None, None, None, "cash", None),
    (1, "nawy", "1002", "Nawy Broker A", Decimal("6800000"),
     Decimal("1200000"), 8, Decimal("55000"), "installments", Decimal("45333.33")),
    (2, "property_finder", "9002", "PF Villa Specialist", Decimal("28000000"),
     Decimal("7000000"), 6, Decimal("280000"), "cash_or_installments",
     Decimal("80000")),
    (3, "nawy", "1003", "Marassi Sales", Decimal("18500000"),
     Decimal("3000000"), 7, Decimal("180000"), "installments",
     Decimal("84090.91")),
    (4, "property_finder", "9003", "Zayed Resale Hub", Decimal("3900000"),
     Decimal("3900000"), None, None, "cash", Decimal("41052.63")),
    (5, "nawy", "1004", "Nawy Broker A", Decimal("32000000"),
     Decimal("16000000"), 4, Decimal("320000"), "cash_or_installments",
     Decimal("80000")),
    (6, "nawy", "1005", "October Direct", Decimal("4100000"),
     Decimal("800000"), 10, Decimal("28000"), "installments",
     Decimal("31538.46")),
    (7, "property_finder", "9004", "Zayed Resale Hub", Decimal("4500000"),
     None, None, None, "cash", Decimal("40909.09")),
]

SEED_STATS = [
    # (loc, type, month, avg, min, max, size, count)
    (1, "apartment", "2026-08-01", "42000", "38000", "47000", "125", 18),
    (1, "apartment", "2026-09-01", "43500", "39000", "48000", "128", 22),
    (1, "apartment", "2026-10-01", "45000", "40000", "49000", "130", 25),
    (1, "villa", "2026-10-01", "82000", "74000", "91000", "370", 8),
    (2, "villa", "2026-10-01", "79000", "71000", "88000", "340", 6),
    (3, "apartment", "2026-10-01", "41000", "36000", "46000", "110", 14),
    (5, "townhouse", "2026-10-01", "84000", "76000", "92000", "215", 5),
]


async def seed_fixture(asyncpg_url: str) -> None:
    """Reset + load the small fixture through the real models.

    **Destructive**: TRUNCATEs every domain table first. Meant for a
    scratch Neon branch or the local cluster — never the production DB.
    """
    from datetime import date

    from geoalchemy2 import WKTElement
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from src.db.models import Financial, Location, MarketStat, Property, ScrapedListing

    clean_url, connect_args = split_asyncpg_ssl(asyncpg_url)
    engine = create_async_engine(clean_url, connect_args=connect_args)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)

    async with session_factory() as session:
        async with session.begin():
            await session.execute(text(
                "TRUNCATE chat_messages, chat_sessions, financials, "
                "scraped_listings, market_stats, properties, locations "
                "RESTART IDENTITY CASCADE"
            ))
            for (id_, gov, city, compound, norm, lat, lng, boundary) in SEED_LOCATIONS:
                polygon = (
                    f"POLYGON(({lng-0.01} {lat-0.01}, {lng+0.01} {lat-0.01}, "
                    f"{lng+0.01} {lat+0.01}, {lng-0.01} {lat+0.01}, "
                    f"{lng-0.01} {lat-0.01}))"
                    if boundary else None
                )
                session.add(Location(
                    id=id_, governorate=gov, city=city, compound=compound,
                    name_normalized=norm,
                    geom=WKTElement(f"POINT({lng} {lat})", srid=4326),
                    boundary=WKTElement(polygon, srid=4326) if polygon else None,
                ))
            await session.flush()

            for (ptype, size, beds, baths, finishing, furnished, year,
                 completion, resale, developer, loc, price, title,
                 description, amenities, lat, lng, active) in SEED_PROPERTIES:
                session.add(Property(
                    property_type=ptype, size_m2=size, bedrooms=beds,
                    bathrooms=baths, finishing=finishing, furnished=furnished,
                    delivery_year=year, completion_status=completion,
                    resale=resale, developer_name=developer, location_id=loc,
                    geom=WKTElement(f"POINT({lng} {lat})", srid=4326),
                    title_normalized=title, description_normalized=description,
                    features={"amenities": sorted(amenities)},
                    image_urls=[], price_egp=price, is_active=active,
                ))
            await session.flush()

            prop_ids = [row[0] for row in (
                await session.execute(
                    text("SELECT id FROM properties ORDER BY id"))
            ).all()]
            for (prop_idx, platform, source_id, broker, price, down, years,
                 monthly, scheme, per_m2) in SEED_LISTINGS:
                listing = ScrapedListing(
                    property_id=prop_ids[prop_idx], platform=platform,
                    source_id=source_id,
                    source_url=f"https://example.com/{platform}/{source_id}",
                    broker_name=broker, title_raw=f"Listing {source_id}",
                    title_normalized=f"listing {source_id}",
                    content_hash=f"hash-{source_id}",
                )
                session.add(listing)
                await session.flush()
                session.add(Financial(
                    listing_id=listing.id, payment_scheme=scheme,
                    price_egp=price, price_per_m2=per_m2,
                    down_payment_egp=down, installment_years=years,
                    monthly_payment_egp=monthly,
                ))

            for (loc, ptype, month, avg, minp, maxp, size, count) in SEED_STATS:
                session.add(MarketStat(
                    location_id=loc, property_type=ptype,
                    stat_month=date.fromisoformat(month),
                    avg_price_per_m2=Decimal(avg),
                    min_price_per_m2=Decimal(minp),
                    max_price_per_m2=Decimal(maxp),
                    avg_size_m2=Decimal(size), listing_count=count,
                ))

    await engine.dispose()
    print(f"  fixture seeded: {len(SEED_LOCATIONS)} locations, "
          f"{len(SEED_PROPERTIES)} properties, {len(SEED_LISTINGS)} "
          f"listings+financials, {len(SEED_STATS)} market_stats")


# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify the API stack against the real database."
    )
    parser.add_argument(
        "--database-url",
        help="Target database (default: $DATABASE_URL, then Settings/.env).",
    )
    parser.add_argument(
        "--expect-pg-major", type=int, default=18,
        help="Expected PostgreSQL major version (default: 18).",
    )
    parser.add_argument(
        "--migrate", action="store_true",
        help="Run `alembic upgrade head` before verifying.",
    )
    parser.add_argument(
        "--seed-fixture", action="store_true",
        help="DESTRUCTIVE: truncate + load the small fixture before "
             "verifying (scratch branches only).",
    )
    parser.add_argument(
        "--internal-secret", default="verify-secret",
        help="Value the script configures as INTERNAL_API_SECRET for the "
             "app instance it boots (default: verify-secret).",
    )
    args = parser.parse_args()

    database_url = resolve_target_url(args.database_url)
    asyncpg_url = to_asyncpg_url(database_url)
    # Never print the URL itself (it carries credentials).
    target = urlparse(
        database_url.replace("postgresql+asyncpg://", "postgresql://")
    )
    print(f"── target: {target.hostname or '(local)'}"
          f"{'/' + (target.path or '').lstrip('/') if target.path else ''} ──")

    if args.migrate:
        print("\n── migrations ──")
        run_migrations(asyncpg_url)

    if args.seed_fixture:
        print("\n── seeding fixture (destructive) ──")
        asyncio.run(seed_fixture(asyncpg_url))

    print("\n── server & schema ──")
    asyncio.run(verify_schema(asyncpg_url, expect_major=args.expect_pg_major))

    print("\n── exercising API ──")
    asyncio.run(exercise_api(asyncpg_url, args.internal_secret))

    print(f"\n{'=' * 60}\n{len(PASS)} passed, {len(FAIL)} failed, "
          f"{len(SKIPPED)} skipped")
    for failure in FAIL:
        print(f"  FAILED: {failure}")
    for skipped in SKIPPED:
        print(f"  SKIPPED: {skipped}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())