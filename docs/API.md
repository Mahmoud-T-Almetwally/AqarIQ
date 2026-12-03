# AqarIQ — Core Read API (Phase 2: Read Path)

The core (non-LLM) API for the AqarIQ platform: an extensive property
search, map-first endpoints, location hierarchy, market stats, and
internal ops — all backed by the consolidated Postgres search tier
(FTS + JSONB facets + PostGIS geo + pg_trgm fuzzy) and fronted by
Upstash Redis caching with silent degradation.

Everything below is mounted under the versioned prefix `/api/v1`
(`api_v1_prefix` in settings) and documented interactively at `/docs`
(OpenAPI generated from the single filter model in `src/db/search.py`).

---

## Endpoints

### Properties — the search API

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/properties` | Listing pane: paginated property cards + total |
| `GET /api/v1/properties/map` | Map pane: GeoJSON `FeatureCollection` of located matches |
| `GET /api/v1/properties/facets` | Disjunctive facet counts for the current filter set |
| `GET /api/v1/properties/price-stats` | min/avg/median/p90 price & price/m² for the filter set |
| `GET /api/v1/properties/count` | Total matches only (cheapest badge poll) |
| `GET /api/v1/properties/developers?prefix=` | Developer autocomplete with counts |
| `GET /api/v1/properties/{id}` | Full detail incl. every underlying broker ad + financials |

### Locations — the geospatial hierarchy

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/locations/tree` | Governorate → City → Compound drill-down with counts |
| `GET /api/v1/locations/search?q=` | Typeahead (prefix + pg_trgm typo tolerance) |
| `GET /api/v1/locations/{id}` | One location: centroid, boundary flag, counts |
| `GET /api/v1/locations/{id}/boundary` | Compound polygon as GeoJSON `Feature` (404 if none) |

### Stats & meta

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/stats/market` | Time series of EGP/m² per location × property type (unfiltered requests cap at the 12 busiest series by listing count; explicit filters are never capped) |
| `GET /api/v1/stats/market/summary` | Latest snapshot month, ranked by avg EGP/m² |
| `GET /api/v1/meta` | Frontend bootstrap: vocabularies, price bands, platforms |

### Internal (shared-secret, unlisted)

| Endpoint | Purpose |
|---|---|
| `GET /internal/health` | Deep health: Neon + Upstash probes (Bearer/X-Internal-Secret) |
| `POST /internal/cache/clear` | SCAN+UNLINK the current env's cache namespace |

`/health` (public) stays **static** — no DB/Redis — so UptimeRobot's
5-minute pings never wake Neon.

---

## The search parameters (43 query params)

All parameters are optional; repeatable ones accept multiple values
(OR-within, AND-across groups). Free text is Arabic-normalized exactly
the way the ETL stored it (`etl/arabic.py`), so Arabic-Indic digits,
diacritics and word numerals match.

**Identity** — `property_type`* (18 canonical types), `bedrooms_min/max`,
`bathrooms_min/max`, `size_min_m2`/`size_max_m2`, `plot_size_min_m2`/`max_m2`

**Money (EGP)** — `price_min/max`, `price_per_m2_min/max`,
`down_payment_min/max`, `installment_years_min/max`,
`monthly_payment_min/max`, `payment_scheme`* (cash | installments |
cash_or_installments)

**State** — `finishing`* (7 levels), `furnished`, `delivery_year_min/max`
(1990–2100), `completion_status`* (4), `resale`, `amenities`** (canonical
keys, ALL must be present), `markers`** (extraction markers, ANY),
`developer`*, `platform`* (nawy | property_finder)

**Location** — `location_ids`* (row ids), `governorates`*, `cities`*
(canonical key or display name), `compounds`* (name or key), `lat`+`lng`
(+ `radius_m` 100 m–200 km; PostGIS `ST_DWithin` on the geography GiST
index)

**Text** — `q` (full-text over normalized title+description via the
`tsv` generated column, `simple` config, GIN-indexed),
`developer_prefix` (escaped ILIKE prefix)

**Execution** — `sort` (relevance†, price_asc/desc, size_asc/desc,
newest, delivery_asc/desc, price_per_m2_asc/desc, distance†),
`limit` (1–100), `offset` (0–100,000), `include_inactive`

\* repeatable, OR-within &nbsp;&nbsp; \*\* repeatable &nbsp;&nbsp;
† requires `q` / `lat+lng` respectively (validated, not silently ignored)

Invalid vocabulary values, inverted ranges, half-specified geo points
return the uniform 422 envelope. Unknown query parameters are ignored
(forward-compatible with frontend cache-busters).

### Example calls

```
# Apartments in New Cairo, 2–3 beds, 4–8M EGP, with pool, nearest first
GET /api/v1/properties?cities=new_cairo&property_type=apartment
    &bedrooms_min=2&bedrooms_max=3&price_min=4000000&price_max=8000000
    &amenities=shared_pool&lat=30.03&lng=31.49&radius_m=3000&sort=distance

# Villas for resale in Sheikh Zayed, installments ≤ 5 years
GET /api/v1/properties?compounds=Sheikh%20Zayed&property_type=villa
    &resale=true&payment_scheme=installments&installment_years_max=5

# Arabic full-text search (normalized: digits, diacritics, word numerals)
GET /api/v1/properties?q=شقة ١٠ مليون القاهرة الجديدة

# Map pane around New Cairo with facets for the sidebar
GET /api/v1/properties/map?lat=30.03&lng=31.49&radius_m=5000&limit=100
GET /api/v1/properties/facets?cities=new_cairo
```

---

## Response conventions

* **Money is an exact string** (`"5400000"`), never a float — EGP amounts
  up to 10¹⁴ keep every digit through JSON.
* **Lists are paginated** with `pagination: {total, limit, offset}`.
* **Map responses are GeoJSON** `FeatureCollection`s (RFC 7946) with
  `total`/`next_offset` foreign members; properties without coordinates
  are excluded and the `total` counts only located matches.
* **Errors use the uniform envelope**:
  `{"error": {"code", "message", "details", "request_id"}}` with the
  `X-Request-ID` header for correlation.
* **CORS**: origins from `CORS_ORIGINS` (comma-separated env var).

---

## Caching

Read-heavy endpoints (`search`, `count`, `map`, `facets`, `price-stats`,
`location tree/detail/boundary`, `stats`) check Upstash first and write
back on miss, keyed on the SHA-256 of the *normalized* filter set.
TTLs are minutes (properties) to an hour (locations/stats) — the dataset
is a static snapshot, so TTLs only guard against staleness after a
re-seed. Cache-busting: bump `CACHE_VERSION` (env var) or call
`POST /internal/cache/clear`. Redis outages degrade silently (§1):
a warning is logged and the query executes.

---

## Verification

* `python -m pytest` — the unit suite (SQL compilation, repositories
  over sqlite, endpoints over fake repositories, app wiring, auth).
* `PYTHONPATH=. python scripts/smoke_core.py` — offline smoke incl. the
  API surface against fakes (CI parity).
* `python scripts/verify_api_live.py` — verifies the **real configured
  database** (Neon Postgres 18): the target URL resolves exactly like
  `alembic/env.py` does (`--database-url` > `$DATABASE_URL` > the repo
  `.env` via Settings), the run is **read-only by default**, and every
  expectation is computed from the database itself over a psycopg2
  connection — each API response is compared to SQL that mirrors the
  endpoint's semantics (FTS through the same `tsv` + `simple` config,
  `ST_DWithin`/`ST_Distance`, JSONB `@>`, financial/platform EXISTS,
  facet counts, percentile stats), so the script works against the
  actual seeded data, not a hardcoded fixture. It checks the server
  version (PostgreSQL 18 expected; `--expect-pg-major` to override),
  the four extensions, and the alembic head. Flags: `--migrate`
  (run `alembic upgrade head` first) and `--seed-fixture` (destructive:
  truncate + load a small fixture — scratch branches only).
