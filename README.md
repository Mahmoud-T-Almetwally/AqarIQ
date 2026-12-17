<p align="center">
  <img src="docs/assets/logo.svg" alt="AqarIQ" width="400">
</p>

<h3 align="center">Egyptian real estate, actually analyzed.</h3>

<p align="center">
  <a href="https://github.com/Mahmoud-T-Almetwally/AqarIQ/actions/workflows/ci.yml"><img src="https://github.com/Mahmoud-T-Almetwally/AqarIQ/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE.txt"><img src="https://img.shields.io/badge/license-MIT-teal" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.11%20%7C%203.12-3776ab" alt="Python 3.11 | 3.12">
  <img src="https://img.shields.io/badge/stack-100%25%20free%20tier-14b8a6" alt="100% free tier">
</p>

**AqarIQ** (عقار = property + IQ) is a production-grade, AI-driven real estate
platform for the Egyptian market. It consolidates listings from the country's
biggest portals into one deduplicated dataset, serves it through a
43-parameter faceted search API with geospatial queries and hybrid semantic
search, and puts an LLM agent on top that answers in Arabic or English —
with property carousels, interactive charts, clarifying surveys, and
downloadable market reports.

Everything runs end-to-end on **verified free-tier cloud services — no credit
card anywhere** — and that constraint is treated as a first-class architectural
input, not an afterthought.

---

## The chat analyst in action

Ask a question, watch the agent work — intent routing, tool calls, and every
artifact streaming in live over SSE:

![AqarIQ chat analyst demo](docs/assets/chat-demo.gif)

<details>
<summary><b>More screenshots</b> — every surface of the app</summary>

| | |
|---|---|
| ![Landing page](docs/assets/landing-hero.png) | ![Market leaderboard](docs/assets/landing-leaderboard.png) |
| Landing — the value proposition and live market stats | The leaderboard — supply-weighted avg EGP/m² per compound |
| ![Map-first browsing](docs/assets/browse-map.png) | ![Rows view with facets](docs/assets/browse-rows.png) |
| Map-first browsing — every property plotted at its coordinates | Card rows — faceted filtering with live counts |
| ![Property drawer](docs/assets/property-drawer.png) | ![Mobile browsing](docs/assets/browse-mobile.png) |
| Property drawer — the deduplicated unit with every broker ad one click away | Fully responsive — swipe-up filter sheet on mobile |
| ![Chat property carousel](docs/assets/chat-properties.png) | ![Chart answer](docs/assets/chat-chart.png) |
| Search questions come back as carousels — cards deep-link into browse | Trend questions get Chart.js answers rendered client-side |
| ![Comparison charts](docs/assets/chat-charts-compare.png) | ![Report questionnaire](docs/assets/chat-survey.png) |
| Multi-chart turns — each chart a separate tool call | Missing criteria become surveys, not guesses |
| ![Generated report](docs/assets/chat-report.png) | |
| Market reports with embedded charts, downloadable as .md | |

</details>

---

## What makes it interesting

### A real data pipeline, not a CSV

A one-time local Scrapy + Playwright crawl of **Nawy** and **PropertyFinder**
(12,804 listings), replayable through a 7-stage offline ETL — Pydantic
contracts, bilingual Arabic normalization (`شقة ١٠ مليون` → structured numbers),
LLM extraction of what the portals' dropdowns don't carry, entity resolution
that merged 692 duplicate broker ads into **11,206 real properties**, and
precomputed `market_stats` that keep chart queries off the hot path.

| | Raw crawl | After the pipeline |
|---|---:|---:|
| Rows | 12,804 | 11,206 properties |
| `finishing` coverage | 38.8% | **61.7%** |
| `price_per_m²` coverage | 62.7% | **100%** |
| `governorate` coverage | 62.7% | **100%** |
| `latitude` coverage | 77.7% | **97.1%** |

*Full field-by-field report: [`scripts/data_quality_report.md`](scripts/data_quality_report.md).*

### An agent with a spine

No single do-everything LLM. A dedicated decision model (Jev, via the vLLM-SR
System One protocol) routes intent in one call; LangGraph orchestrates
guardrails → decision → tools → synthesis; chart calls are **model-authored
JSON** validated and auto-repaired in a shared layer — the client never sees
a validation error. When criteria are missing, the agent asks with a survey
instead of guessing.

### Search consolidated on Postgres

No Elasticsearch — Postgres does it all: `tsvector` full text over
Arabic-normalized content, `pg_trgm` fuzzy matching, JSONB facets, PostGIS
radius queries, and pgvector `halfvec(768)` hybrid search fused with full-text
via reciprocal rank fusion. One engine, one free tier.

### Free-tier engineering as a discipline

One Render service doubling as API + worker (750 instance-hrs are per
*workspace*). Health checks that never wake Neon (Redis absorbs cold starts).
A failover LLM pool that rotates keys per model, respects per-provider quota
clocks, and degrades gracefully through Gemini → Groq chains. Every limit
verified against provider docs, every escape hatch documented.

---

## Architecture at a glance

The repo currently runs in **demo mode**: a static dataset snapshot (the
Nov-2026 crawl), seeded idempotently. Live scraping is deferred — portal
cloud-IP blocking made it the honest choice — but the whole pipeline is
replayable, and the full target architecture is documented in
[`docs/Project-Description.md`](docs/Project-Description.md).

```mermaid
flowchart LR
    subgraph offline["Offline · dev machine"]
        SP["Scrapy + Playwright<br/>(Nawy · PropertyFinder)"]
        ETL["ETL pipeline — 7 stages<br/>normalize · LLM extract · dedup · embed"]
        SP -->|unified_output.jsonl| ETL
    end

    subgraph neon["Neon free tier"]
        PG[("PostgreSQL 18<br/>PostGIS · pgvector · pg_trgm")]
        LAKE[("Object storage<br/>raw payload lake")]
    end

    subgraph render["Render free · one service"]
        API["FastAPI read API<br/>43 filters · facets · geo · stats"]
        AGENT["Chat agent<br/>guardrails → Jev → LangGraph → tools"]
        POOL["LLM pool<br/>key rotation · quotas · telemetry"]
    end

    APIR[("Upstash Redis<br/>cache · rate limits")]
    WEB["React SPA<br/>map · rows · chat (SSE)"]
    LLM["Gemini · Groq · vLLM-SR<br/>free-tier quotas"]

    ETL -->|seed_db.py| PG
    LAKE --> ETL
    API --> APIR --> PG
    AGENT --> APIR
    AGENT --> POOL --> LLM
    WEB -->|REST| API
    WEB -->|SSE stream| AGENT
```

**Monorepo layout**

```text
AqarIQ/
├── src/
│   ├── api/            # FastAPI routers — properties, locations, stats, chat, internal
│   ├── agent/          # LangGraph orchestrator, guardrails, intent, tools/
│   │   └── llm/        # failover pool, key rings, quota catalog, SR client, telemetry
│   ├── core/           # config, security (HMAC identity), rate limiting, logging
│   ├── db/             # models, session, search builders, repositories/
│   ├── etl/            # the 7-stage pipeline, arabic.py, dedup, embedder
│   └── services/       # thin provider clients: redis, mq, storage, llm transport
├── alembic/            # 0001 → 0006 — extensions, core/chat tables, stats+HNSW, pivot
├── scrappers/          # dev artifact: Scrapy project (spiders, checkpoints) — never deployed
├── aqariq-web/         # React 19 SPA: Vite, Tailwind v4, Leaflet, Chart.js, SSE chat
├── scripts/            # seed_db, verify_api_live, data-quality reports, smoke tests
├── tests/              # unit (sqlite/fakes) + integration (real-LLM scenarios)
└── docs/               # the documents below
```

---

## Quickstart

### 1 · See the UI with zero infrastructure

The frontend ships with a **stdlib-only mock backend** that serves the full
API surface — read endpoints and the SSE chat protocol — with a scripted
agent and generated data. No database, no keys, no Redis:

```bash
cd aqariq-web
npm install

# terminal 1 — the mock API (serves http://127.0.0.1:8000)
python3 scripts/mock_backend.py

# terminal 2 — the frontend (dev server proxies /api → :8000)
npm run dev            # → http://localhost:3000
```

Want the demo images to be real photos? `python3 scripts/mock_backend.py
--images /path/to/photos` serves any `.jpg/.png/.webp` directory instead of
generated SVG placeholders.

### 2 · Run the real stack

```bash
pip install -r requirements.txt
cp .env.example .env             # fill DATABASE_URL (Neon Postgres + PostGIS/pgvector)
alembic upgrade head             # migrations 0001 → 0006
uvicorn src.main:app --reload    # → http://localhost:8000, OpenAPI docs at /docs
```

Then point the frontend at it (`VITE_API_BASE_URL`, or `public/config.js` at
runtime) and add the frontend origin to `CORS_ORIGINS`.

<details>
<summary><b>Regenerate the dataset</b> (crawl → pipeline → seed)</summary>

```bash
# 1. one-time local crawl from a residential IP (portal sites block datacenter IPs)
pip install -r requirements-scrapers.txt
cd scrappers && scrapy crawl nawy && scrapy crawl property_finder
#    → scrappers/unified_output.jsonl (gitignored)

# 2. offline pipeline: clean + LLM-extract + dedup + compute stats (checkpointed)
python -m src.etl.pipeline --raw scrappers/unified_output.jsonl \
    --out data/processed --llm

# 3. idempotent seed (safe to re-run)
DATABASE_URL=postgres+asyncpg://... python scripts/seed_db.py
```

`scrappers/` is a **development artifact** — kept for reference and dataset
regeneration, never deployed; its dependencies live outside the service's
requirements, and CI keeps it import-clean.

</details>

### 3 · Verify

```bash
python -m pytest                    # offline unit suite (sqlite + fakes)
ruff check . && mypy                # lint + types
python scripts/verify_api_live.py   # full API vs a real Postgres — the CI live-verify tier
```

CI (`.github/workflows/ci.yml`) runs five tiers: ruff, mypy, the test matrix
(Python 3.11/3.12 + optional real-LLM scenarios), a scrapers syntax gate, and
**live-verify** — the whole API against a disposable Postgres 18 + PostGIS +
pgvector service, with SQL-computed expectations.

---

## Documentation

| Document | What's inside |
|---|---|
| [`docs/Project-Description.md`](docs/Project-Description.md) | The full architecture: hosting stack & free-tier limits, database design, ETL stages, agent layers, decisions & trade-offs, roadmap |
| [`docs/API.md`](docs/API.md) | The read API: every endpoint, all 43 search parameters, response conventions, caching, live verification |
| [`docs/Agent-Core.md`](docs/Agent-Core.md) | The agent graph, one message's path, the SSE protocol, tool-call contract, per-user rate limits, degradation posture |
| [`docs/Agent-LLM.md`](docs/Agent-LLM.md) | The LLM layer: quota catalog, key rotation, failover chains, the SR decision client, usage telemetry & the `/internal/usage` dashboard |
| [`aqariq-web/README.md`](aqariq-web/README.md) | The frontend: routes, project layout, design decisions (money-as-string, URL-as-state, SSE over fetch) |

## Stack

**Backend** — Python 3.11+ · FastAPI · SQLAlchemy (async) + geoalchemy2 ·
pgvector · Alembic · Pydantic v2 · LangGraph · Scrapy + Playwright (dev-only)
· pytest / ruff / mypy

**Frontend** — React 19 · TypeScript · Vite · Tailwind CSS v4 ·
react-leaflet · Chart.js · react-router

**Infrastructure** — Neon (Postgres 18 + object storage) · Upstash Redis ·
Render · GitHub Actions · Gemini / Groq / vLLM-SR free tiers — all verified
no-credit-card

## License

[MIT](LICENSE.txt) © Mahmoud Tariq
