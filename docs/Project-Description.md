# RealEstateAnalysis — Project Description

### **Project Overview**

A production-grade, AI-driven real estate platform tailored for the Egyptian market (Primary & Resale). It ingests data from major Egyptian portals (Aqarmap, PropertyFinder) and features an advanced LLM chatbot capable of generating customized charts, market reports, and dynamic surveys (outputting frontend UI data, not generating images) based on natural language queries.

The platform runs end-to-end on a **100% free-tier cloud stack, no credit card required**, and this is treated as a first-class architectural constraint rather than an afterthought: the single-service deployment, the consolidation of the search tier onto Postgres, the in-process ETL consumer, and the choice of Neon's built-in object storage as the data lake all exist to fit verified free-tier limits instead of fighting them. The repository is a monorepo — `scrapers/` and `src/` hold the Python backend described here, and `web/` is reserved for the Next.js frontend deployed on Vercel.

---

### **Data strategy — static-dataset pivot (2026-11)**

Live scraping was **removed from the pipeline**: GitHub Actions runners originate from datacenter IP ranges that the Egyptian portals (PropertyFinder, Nawy) block, so the nightly Scrapy runs, the RabbitMQ stage-2 queue and the in-process consumer are **deferred** (the `mq_client` stays for a future local re-crawl). The data path is now:

1. **One-time local crawl** — `scrappers/` is a **development artifact**: kept in the repo for reference and dataset regeneration, never deployed. Its dependencies live in `requirements-scrapers.txt` (Scrapy, scrapy-playwright, playwright), deliberately outside the service's `requirements.txt`; CI keeps it import-clean (syntax gate + import check) so the artifact cannot rot.
2. **Offline pipeline** — `python -m src.etl.pipeline --raw scrappers/unified_output.jsonl --out data/processed [--llm]`: Stages 1–7 with per-stage checkpoints, then market stats and the run manifest.
3. **Idempotent seed** — `DATABASE_URL=... python scripts/seed_db.py`: locations get-or-create, listings/financials/stats upsert, properties rebuilt deterministically. This is also why migration 0005 can add its `NOT NULL` columns without a `server_default`: a pre-pivot database is never upgraded in place — every environment re-seeds from the static dataset (the accepted trade-off of the pivot).
4. **Live verification** — `python scripts/verify_api_live.py --migrate [--seed-fixture]` runs the whole API against a real database; CI runs it on every push against a disposable Postgres 18 + PostGIS + pgvector service (see `.github/workflows/ci.yml`, job `live-verify`).

Sections 1, 3, 7 and 8 below still describe the *target* live architecture; where they conflict with this note, this note is the current truth.

---

### **1. Hosting & Infrastructure Stack**

All limits below were verified against provider documentation as of November 2026; the two places where public docs are incomplete carry an inline caveat.

| # | Layer | Service · Plan | Verified free-tier limits | Notes |
|---|---|---|---|---|
| 1 | Frontend (`web/`) | Vercel Hobby | 100 GB bandwidth | Never sleeps; serves public listing pages via CDN |
| 2 | API + ETL consumer (one service) | Render Free | 0.1 CPU / 512 MB · 750 instance-hrs per workspace · 5 GB bandwidth · 500 build-min | 15-min idle sleep countered by keep-alive pings (~1 min cold boot) |
| 3 | Database + data lake | Neon Free | 1 GB Postgres · 5 GB S3-compatible object storage · 100 CU-hrs/mo · 10 branches | Left to sleep (5-min autosuspend); cold start absorbed by Redis |
| 4 | Cache & counters | Upstash Redis Free | ~250 MB · 500K commands/mo · 10 GB bandwidth | Never sleeps; sits in front of every hot read |
| 5 | Message queue | CloudAMQP "Loyal Lemming" | 2M msgs/mo · 20K max queued · 40 connections · 200 queues | Shared multi-tenant broker; card policy not listed — verify at signup\* |
| 6 | Scraping, ETL fallback, CI | GitHub Actions (public repo) | Unlimited minutes · 6 h/job | Nightly scrape, queue-drain safety net, keepalive |
| 7 | LLM providers | Gemini · Groq · vLLM-SR | Per-model quotas (§4) | Failover pool with usage accounting |
| 8 | Keep-alive | UptimeRobot Free | 50 monitors · 5-min interval | Pings `GET /health` only — never Neon |

\* CloudAMQP's plans page does not state a card requirement; confirm at signup.

**Hard rules that shape the architecture:**

- **One Render service, two roles.** The 750 free instance-hours are per *workspace*, not per service: one always-on service consumes ~732 h/month, and a second resident process would push the workspace to ~1,460 h and trigger mid-month suspension of every free service. The RabbitMQ consumer therefore runs as an in-process asyncio task started in FastAPI's lifespan (`src/etl/consumer.py`), and a scheduled GitHub Actions workflow drains the queue as a safety net if the consumer ever lags.
- **UptimeRobot never pings Neon.** A 5-minute DB ping would keep Neon's compute awake ~730 h/month ≈ 180 CU-hrs against a 100 CU-hr cap, causing mid-month suspension. `/health` returns a static 200 with no database, Redis, or AMQP calls; Neon's 0.5–1.5 s cold start is absorbed by placing Upstash (never sleeps) in front of all hot reads. Projected steady-state usage is ~45–120 CU-hrs/month — tight but viable, and hitting the cap suspends compute gracefully (no bill) while cached listings and stats keep serving from Redis. Development and CI use a separate free Neon project (100 projects allowed), giving an independent CU and storage budget.
- **No credit card anywhere.** Cloudflare R2 was rejected as the data lake because enabling it requires a payment method even on the free tier. The lake runs on Neon's built-in S3-compatible Object Storage instead, and `src/services/storage_client.py` keeps a single adapter seam so a future R2 (or any S3) swap remains a one-file change.
- **One region.** Render, Neon, Upstash, and CloudAMQP are pinned to a single region (EU/Frankfurt, closest to Egypt) to keep the request path low-latency.
- **Render quirks designed around:** free services cannot send SMTP (reports are delivered as download links, never email); Render's own free Postgres expires after 30 days and is not used (Postgres lives on Neon); property images are hot-linked from portal URLs or served from the lake, never proxied through Render; a bandwidth alert fires at ~4 GB of the 5 GB cap (exceeding it without a card on file suspends services rather than billing).

---

### **2. Database Architecture & Design (Consolidated on Postgres)**

Persistence remains polyglot where it earns its keep — object lake, relational core, cache — but the original four-tier design's dedicated search tier (Elasticsearch/OpenSearch) has been deliberately consolidated onto Postgres: no free, no-credit-card, always-on Elasticsearch exists, and one engine can cover relational, geospatial, full-text, faceted, and vector search at this scale.

*   **Tier 1: Data Lake (Neon Object Storage — S3-compatible)** for immutable storage of raw scraped payloads (compressed JSON extracts, ~5–20 KB/listing) to prevent data loss if cleaning fails. At ~2K listings/night this is 6–12 MB/day → 2–4 GB/year inside the 5 GB cap; full HTML is kept only as a rolling 90-day debug sample, pruned by the nightly job. The lake doubles as the system's backup: raw payloads can replay the entire pipeline.
*   **Tier 2: Relational Source of Truth (PostgreSQL + PostGIS on Neon)** for ACID compliance, structured data, and geospatial mapping (e.g., coordinates for New Cairo, Sheikh Zayed). Extensions created in migration 0001: `postgis`, `vector`, `pg_trgm`, `unaccent`.
*   **Tier 3: Search & Analytics (on Postgres — replaces Elasticsearch/OpenSearch):**
    *   *Text search:* `tsvector` column + GIN index, indexed with the `simple` config after write-time Arabic normalization (§3, Stage 3) — Postgres's built-in `arabic` config has no stemmer, so normalization happens in the pipeline and compound names and bilingual fields then match well.
    *   *Fuzzy matching:* `pg_trgm` GIN on normalized titles and broker names (typo tolerance + dedup similarity).
    *   *Faceted filtering:* btree columns for hot facets (type, beds, price band, compound, delivery year) + GIN on JSONB for long-tail amenities.
    *   *Geo:* PostGIS `geography(Point)` + GiST index; `ST_DWithin` for radius filters around areas like New Cairo and Sheikh Zayed.
    *   *Chart aggregations:* the LLM never runs ad-hoc `GROUP BY` against a freshly woken 0.1-CPU database. A `market_stats` table (average EGP/m² per compound × property type × month) is precomputed nightly and warmed into Redis; the chart tool reads stats-first and falls back to guarded SQL only for exotic slices.
    *   *Hybrid semantic search:* pgvector `halfvec(768)` + HNSW index, fused with full-text search via reciprocal rank fusion.
*   **Tier 4: Caching (Upstash Redis)** for frequent queries and fast-moving UI states, plus rate-limit buckets, LLM usage counters, and pre-warmed `market_stats`. Eviction policy `allkeys-lru`; public listing pages rely on HTTP cache headers and Vercel's CDN so repeat views never touch Redis.

**Core Schema Strategy (Separation of Listings vs. Properties):**
Because the Egyptian market suffers from heavy duplication (multiple brokers listing the same unit), the database separates the ad from the physical unit:
*   **`properties` table:** The deduplicated, actual unit (ID, type, size, beds/baths, finishing status, delivery date, PostGIS point, JSONB features, `halfvec(768)` embedding).
*   **`scraped_listings` table:** The individual broker ads linked to a property (source URL, platform, broker name, raw JSONB attributes, and a unique `content_hash` used for idempotent reprocessing).
*   **`locations` table:** Geospatial hierarchy (Governorate → City → Compound) using PostGIS coordinates.
*   **`financials` table:** Egyptian market specifics (total price in EGP, down payment, installment years, monthly payment, and "over price" — الباقي فوق).
*   **`market_stats` table:** Nightly precomputed aggregates powering the chart tool.
*   **`chat_sessions` / `chat_messages` tables:** Conversation history and LangGraph state snapshots.

Total Postgres footprint at ~20K properties is ~480 MB of the 1 GB cap (storing embeddings as `halfvec` keeps the vector index ~30 MB instead of ~240 MB); `raw_jsonb` is pruned after property merge, with raw payloads kept only in the lake.

---

### **3. Scraping & Data Cleaning Pipeline (Event-Driven ETL/ELT)**

To decouple scraping from database insertion and ensure resilience against website UI changes, we use a 5-stage pipeline:

*   **Stage 1 — Orchestration & Ingestion (GitHub Actions + Scrapy + Playwright):** Apache Airflow was replaced with GitHub Actions (cron schedules + `workflow_run` chaining): scraping needs scheduled execution, not a resident orchestrator, and GHA is free on public repos. `scrapers/` is a real Scrapy project, so AUTOTHROTTLE, retries, and dupefiltering come for free with per-spider tuning. Rotating proxies are a paid service, so the anti-blocking strategy is *polite scraping*: sitemap-driven discovery, hard throttling (~3–5 s/page), off-peak odd-minute crons, realistic browser fingerprints, and content-hash skipping so unchanged pages are not refetched. Bots dump compressed raw JSON into the lake; the Scrapy item pipeline then publishes one queue message per listing.
*   **Stage 2 — Message Queue (RabbitMQ via CloudAMQP):** notifies the system that new raw data is ready for processing. Kafka was dropped as operationally unjustifiable at this volume (~2K messages/night ≈ 6% of the monthly quota). The real constraint is the 20K queued-message cap, so queue depth is checked on a schedule with an alert at 5K, poison messages go to a DLQ, and consumption is idempotent, keyed on `content_hash`.
*   **Stage 3 — Normalization (`etl/normalizer.py` + `etl/arabic.py`):** a consumer listens to the queue and enforces strict Pydantic data contracts. Bilingual cleaning lives in a dedicated, unit-tested `arabic.py` module: Arabic-Indic digits and word numerals ("١٠ مليون" → 10000000), diacritics/tatweel stripping, and alef-form unification — the same normalization is reused before both full-text indexing and deduplication.
*   **Stage 4 — LLM Feature Extraction (`etl/extractor.py` on Groq `gpt-oss-120b`):** parses messy, free-text broker descriptions to extract structured data (finishing status, delivery date, amenities) missing from the source site's dropdowns. Descriptions are batched 8–10 per request against a strict JSON schema and run nightly when chat traffic is zero: 2K listings ÷ 8 ≈ 250 requests, comfortably inside the 1K RPD quota while Gemini's 500 RPD stays reserved for chat. Content-hash skipping (most re-scraped listings are unchanged) cuts nightly LLM spend by ~75–90%.
*   **Stage 5 — Entity Resolution / Deduplication (`etl/deduplicator.py`):** blocking keys (compound × type) + `pg_trgm` similarity + range rules (size ±5%, price ±5%, floor) fuzzy-match each clean listing against existing properties, then either merge it under an existing `property_id` or create a new property record. Only properties — post-dedup, roughly 300–600 new per day — proceed to embedding.

**Runtime model:** the queue consumer is not a separate deployment. It runs in-process (asyncio task, single long-lived aio-pika connection with robust reconnect) inside the one Render service, started from FastAPI's lifespan — the keep-alive pings that keep the web service warm keep the consumer alive too. 512 MB comfortably fits FastAPI + LangGraph + the consumer; PDF generation jobs are serialized one at a time.

---

### **4. Chatbot & AI Architecture (Agentic Loop)**

An advanced, multi-agent AI system avoiding the slow/expensive "single LLM" approach, using state-of-the-art models for speed, safety, and multi-modality. Model assignments with verified (Nov 2026) free quotas:

| Role | Model | Free quota | Notes |
|---|---|---|---|
| Chat synthesis — primary (Layer 4) | `gemini-3.5-flash-lite` | 15 RPM / 500 RPD† | exact numbers to confirm in AI Studio |
| Chat fallback 1 | `gemini-3.1-flash-lite` | separate per-model quota | |
| Chat fallback 2 + ETL extraction (Stage 4) | `groq/openai/gpt-oss-120b` | 30 RPM / 1K RPD / 8K TPM / 200K TPD | replaces Llama-3-70B, which no longer exists on Groq's free plan |
| Intent router "Jev" (Layer 1) | `vllm-sr/d3-ultra` | 540 RPM / 450K TPM / 648K RPD | d3-ultra rejected: 210 RPM / 126K RPD for no routing benefit |
| Injection guardrail assist (optional) | `groq/meta-llama/llama-prompt-guard-2-86m` | 30 RPM / 14.4K RPD / 15K TPM | free injection classifier |
| Embeddings (Layer 3) | `gemini-embedding-2` | ~100 RPM / 1K RPD | multimodal; up to 6 images per request |

† Google no longer publishes per-tier RPM/RPD publicly; treat these as the AI Studio limits-card values.

*   **Layer 1 — Intent Classification & Routing (Jev on d3-ultra):** User messages hit **Jev** first. d3 is a 27B decision model that answers *choice*, *yes/no (noul)*, and *score* questions in a single call with calibrated probabilities — so one request returns the intent choice (`generate_chart`, `property_search`, …), a noul flag for missing criteria, an ambiguity score, and an injection-suspected choice. Two provider constraints shape the design: at most 32K characters of state per request (we send the last message plus a compact state summary, never the full history), and a 64-question cap per request (we use ~5). Exactly one key is used — keys created from one IP share budgets, and the key is shown once and goes straight into secrets management.
*   **Layer 2 — Orchestration (LangGraph):** Based on Jev's JSON output, LangGraph routes the conversation through specific nodes/tools, and every tool emits the versioned response envelope (§5). The tool set (`src/agent/tools/`):
    *   *Survey Tool (`survey_gen.py`):* if Jev flags missing criteria, it outputs strict JSON survey blocks (sliders/dropdowns); the frontend renders them, the answers POST back, and LangGraph resumes from the `awaiting_criteria` state — a clean state machine with one extra round-trip.
    *   *Data Retrieval Tool (`db_search.py`):* builds guarded structured/SQL queries against the consolidated Postgres search tier (replacing the original Elasticsearch-DSL design).
    *   *Stats Tool (`stats_search.py`):* reads the precomputed, Redis-warmed `market_stats` — stats-first, with guarded SQL only for slices the table doesn't cover.
    *   *Display Chart Tool (`chart_gen.py`):* aggregates data and outputs strict Chart.js JSON configuration for the frontend to render interactive graphs (Arabic renders client-side natively; the server never rasterizes charts).
    *   *Generate Report Tool (`report_gen.py`):* creates structured Markdown summaries; PDF export via WeasyPrint (RTL + Noto Naskh Arabic) arrives in a later phase, serialized one job at a time.
    *   *Semantic Search Tool (`semantic_search.py`):* hybrid vector + full-text retrieval (Layer 3).
    Responses stream to the browser over SSE directly from Render (with CORS), never proxied through Vercel functions — proxying would double-count bandwidth and buffer the stream.
*   **Layer 3 — Semantic Search & Embeddings (`gemini-embedding-2`):** a multimodal embedding model — it embeds both property descriptions (text) and property images (up to 6 photos per request, taken straight from portal URLs, so photos are never stored). Its Matryoshka representation-learning support lets us truncate 3072 → 768 dimensions with minimal loss, stored as pgvector `halfvec` (~1.5 KB/row instead of ~12 KB): the 20K-property vector footprint drops from ~240 MB to ~30 MB — decisive under Neon's storage cap. We embed **properties, not listings** (post-dedup that's ~300–600 new/day, so even worst-case single-text requests fit inside ~1K RPD; a 20K-property backfill is ~200 batched calls). Hybrid queries fuse vectors with full-text search via reciprocal rank fusion inside `db/search.py`, powering semantic queries (*"a quiet place for newlyweds"*) and reference-image lookups for visually similar units.
*   **Layer 4 — Final Generation (failover pool, `agent/llm/`):** a generative conversational model receives all retrieved data, tool outputs, and context, and synthesizes a natural, conversational response wrapping the generated chart/survey/report payloads. The chain is `gemini-3.5-flash-lite` → `gemini-3.1-flash-lite` → Groq `gpt-oss-120b`, managed by `llm/pool.py` with retries, JSON-repair, and per-model usage accounting (`llm/usage.py`, also fed by Groq's `x-ratelimit-*` response headers). Two realities are designed for: one user message means 2–4 LLM calls (tool loops), so the effective ceiling is ~150–250 conversations/day on the primary before fallbacks engage — fine for a portfolio demo, and the reason the per-IP rate limiter (§5) exists; and Groq's 8K TPM cap requires a context-trim path that keeps synthesis prompts ≤ ~6K tokens when running on the fallback. Free-tier Gemini uses submitted content for product improvement: only public listing data is routed through it, never user PII.

---

### **5. API Contract & Abuse Protection**

`src/api/router.py` aggregates the `chat`, `properties`, `stats`, and `internal` routers. `api/schemas.py` defines the **response envelope** — the versioned Pydantic contract every agent tool emits and the frontend renders:

```json
{
  "session_id": "...",
  "blocks": [
    {"type": "text",   "md": "Here's the New Cairo resale picture..."},
    {"type": "chart",  "lib": "chartjs", "title": "Avg EGP/m² — New Cairo", "config": {"...": "..."}},
    {"type": "survey", "id": "sq_1", "questions": [
      {"key": "budget", "kind": "slider", "min": 1000000, "max": 25000000, "step": 500000}
    ]},
    {"type": "report", "md": "# Market report...", "pdf_url": null}
  ],
  "usage": {"llm": "gemini-3.5-flash-lite", "ms": 2100}
}
```

*   **Rate limiting (`core/rate_limit.py`):** with a 500 RPD primary LLM, one enthusiastic visitor could drain a day's budget in an hour. A Redis token bucket per IP (e.g., 20 messages/day, 10/hour) plus an exact-match response cache (hash of normalized query + active filters, TTL 1 h) protect the budget.
*   **Internal endpoints (`api/internal.py`):** shared-secret authenticated endpoints used by GitHub Actions (ETL kick, deep health checks) — never publicly listed.
*   **Usage observability:** an `/internal/usage` endpoint aggregates provider rate-limit headers (e.g., Groq `x-ratelimit-*`, Gemini quota responses) into a small admin dashboard.
*   **Text-to-SQL guardrails:** generated SQL runs under a dedicated read-only Postgres role with a table allowlist, `statement_timeout = 5 s`, a forced `LIMIT`, sqlglot AST validation, and full query logging. The LLM proposes; `db/search.py` disposes.

---

### **6. Key Architectural Decisions**

| Decision | Rationale |
|---|---|
| Search tier consolidated onto Postgres (no Elasticsearch/OpenSearch) | No free, no-card, always-on ES exists; FTS + `pg_trgm` + JSONB facets + PostGIS + pgvector cover all Tier-3 duties at this scale |
| Airflow → GitHub Actions | Scraping needs scheduled execution, not a resident orchestrator; GHA is free on public repos with a 6-h job cap |
| RabbitMQ (CloudAMQP), not Kafka | Event decoupling at ~2K messages/night; Kafka is operationally unjustifiable at this volume |
| ETL consumer in-process (FastAPI lifespan), not a second service | Render's 750 instance-hours are per workspace; two always-on services ≈ 1,460 h → mid-month suspension of all free services |
| Data lake on Neon Object Storage, not AWS S3 / Cloudflare R2 | R2 requires a credit card to enable (violates the no-card rule); Neon's 5 GB S3-compatible storage is included, card-free, and zero-egress between lake and database; `storage_client.py` keeps any future swap to one adapter |
| d3-ultra for Jev | Routing needs latency and headroom more than extra accuracy: 540 RPM / 648K RPD vs 210 RPM / 126K RPD, both ~250× the real volume |
| Groq `gpt-oss-120b` instead of Llama-3-70B | Llama generation models no longer exist on Groq's free plan; `gpt-oss-120b` is the direct substitute (and stronger) |
| Charts/reports as JSON UI data, never server-rendered images | The frontend renders interactive Arabic charts natively; sidesteps server-side Arabic text shaping and saves bandwidth |
| Embeddings at 768 dims as `halfvec` | Matryoshka truncation with minimal loss: ~30 MB instead of ~240 MB for 20K properties under a 1 GB cap |

---

### **7. Repository Structure**

```text

RealEstateAnalysis/
├── alembic/
│   ├── versions/
│   │   ├── 0001_extensions.py
│   │   ├── 0002_core_tables.py
│   │   ├── 0003_chat_tables.py
│   │   ├── 0004_market_stats_hnsw.py
│   │   ├── 0005_schema_pivot.py
│   │   └── 0006_agent_core.py
│   ├── env.py
│   └── script.py.mako
├── data/                  # generated, gitignored — regenerate via
│   └── processed/         # `python -m src.etl.pipeline` (see pivot note)
│       ├── 01_validated.jsonl.gz
│       ├── 02_hygiene.jsonl.gz
│       ├── 03_canonical.jsonl.gz
│       ├── 04_located.jsonl.gz
│       ├── 05_financial.jsonl.gz
│       ├── 06_enriched.jsonl.gz
│       ├── 07_merged.jsonl
│       ├── compound_registry.json
│       ├── dedup_review_queue.json
│       ├── dedup_stats.json
│       ├── embeddings_cache.json
│       ├── embeddings.jsonl
│       ├── embeddings_summary.json
│       ├── extraction_cache.json
│       ├── flags_summary.json
│       ├── manifest.json
│       ├── market_stats.json
│       └── properties.jsonl
├── .github/
│   └── workflows/
│       └── ci.yml
├── scrappers/             # development artifact — never deployed (pivot note)
│   ├── checkpoints/       # gitignored crawl state
│   │   ├── nawy.ckpt.json
│   │   └── property_finder.ckpt.json
│   ├── rea/
│   │   ├── spiders/
│   │   │   ├── nawy.py
│   │   │   └── property_finder.py
│   │   ├── checkpoint.py
│   │   ├── dedup.py
│   │   ├── __init__.py
│   │   ├── items.py
│   │   ├── middlewares.py
│   │   ├── pipelines.py
│   │   ├── settings.py
│   │   └── utils.py
│   ├── scrapy.cfg
│   └── unified_output.jsonl   # gitignored — output of the local crawl
├── scripts/
│   ├── build_fixture.py
│   ├── data_quality_report.md
│   ├── data_quality_report.py
│   ├── eda_report.md
│   ├── explore_data.py
│   ├── seed_db.py
│   ├── smoke_core.py
│   └── verify_api_live.py    # live-stack verifier (CI job: live-verify)
├── src/
│   ├── agent/
│   │   ├── llm/
│   │   │   ├── pool.py
│   │   │   └── usage.py
│   │   ├── tools/
│   │   │   ├── chart_gen.py
│   │   │   ├── db_search.py
│   │   │   ├── report_gen.py
│   │   │   ├── semantic_search.py
│   │   │   ├── stats_search.py
│   │   │   └── survey_gen.py
│   │   ├── gaurdrails.py
│   │   ├── graph.py
│   │   ├── intent.py
│   │   ├── prompts.py
│   │   └── state.py
│   ├── api/
│   │   ├── chat.py
│   │   ├── deps.py
│   │   ├── internal.py
│   │   ├── properties.py
│   │   ├── router.py
│   │   ├── schemas.py
│   │   └── stats.py
│   ├── core/
│   │   ├── config.py
│   │   ├── exceptions.py
│   │   ├── __init__.py
│   │   ├── logging.py
│   │   ├── rate_limit.py
│   │   └── security.py
│   ├── db/
│   │   ├── __init__.py
│   │   ├── models.py
│   │   └── session.py
│   ├── etl/
│   │   ├── arabic.py
│   │   ├── contracts.py
│   │   ├── deduplicator.py
│   │   ├── embedder.py
│   │   ├── extractor.py
│   │   ├── financials.py
│   │   ├── flags.py
│   │   ├── geo.py
│   │   ├── __init__.py
│   │   ├── normalizer.py
│   │   ├── pipeline.py
│   │   └── vocab.py
│   ├── services/
│   │   ├── __init__.py
│   │   ├── llm_client.py
│   │   ├── mq_client.py
│   │   ├── rate_limit.py
│   │   ├── redis_client.py
│   │   └── storage_client.py
│   ├── __init__.py
│   └── main.py
├── tests/
│   ├── fixtures/
│   │   └── sample_listings.jsonl
│   ├── integration/
│   ├── unit/
│   │   ├── api/
│   │   │   └── test_lifespan.py
│   │   ├── core/
│   │   │   ├── test_config.py
│   │   │   ├── test_exceptions.py
│   │   │   └── test_logging.py
│   │   ├── db/
│   │   │   ├── test_db_models.py
│   │   │   ├── test_db_session.py
│   │   │   └── test_migrations.py
│   │   ├── etl/
│   │   │   ├── conftest.py
│   │   │   ├── test_arabic.py
│   │   │   ├── test_contracts.py
│   │   │   ├── test_deduplicator.py
│   │   │   ├── test_embedder.py
│   │   │   ├── test_extractor.py
│   │   │   ├── test_financials.py
│   │   │   ├── test_geo.py
│   │   │   ├── test_pipeline.py
│   │   │   └── test_vocab.py
│   │   └── services/
│   │       ├── test_llm_client.py
│   │       ├── test_mq_client.py
│   │       ├── test_rate_limit.py
│   │       ├── test_redis_client.py
│   │       └── test_storage_client.py
│   └── conftest.py
├── web/
├── alembic.ini
├── .gitignore
├── LICENSE.txt
├── mypy.ini
├── Project-Description.md
├── pytest.ini
├── README.md
├── requirements-dev.txt
├── requirements-scrapers.txt   # dev-only (scrappers/ artifact)
├── requirements.txt
└── ruff.toml
```

Package responsibilities:

- **`alembic/`** — migrations: `0001` extensions (`postgis`, `vector`, `pg_trgm`, `unaccent`), `0002` core tables, `0003` chat tables, `0004` `market_stats` + HNSW index. Geometry columns use geoalchemy2-aware migrations.
- **`scrapers/`** — real Scrapy project (`scrapy.cfg` + `rea/` package): `settings/items/pipelines/middlewares` plus the `aqarmap` and `property_finder` spiders. `pipelines.py` owns Stages 1→2: raw dump to the lake, then publish to the queue.
- **`src/agent/`** — LangGraph `graph.py` and `state.py` (history, intent, criteria, artifacts, `awaiting_criteria`), `intent.py` (the Jev client), `guardrails.py` (injection defense, plus the optional prompt-guard classifier), `prompts.py`; `llm/pool.py` (failover chain) and `llm/usage.py` (budget counters → Redis); the six tools.
- **`src/api/`** — FastAPI routers; `schemas.py` owns the response envelope; `internal.py` holds the shared-secret endpoints for GitHub Actions.
- **`src/core/`** — config, exceptions, logging, per-IP rate limiting, security (shared secret, CORS).
- **`src/db/`** — `models.py` (geoalchemy2, pgvector, and JSONB types), `session.py`, `search.py` (the Tier-3 replacement query builder: FTS + trgm + facets + vector hybrid — the deliberate home for query construction so it never accretes inside CRUD code), and `repositories/` split per aggregate (properties, listings, locations, market_stats, chat).
- **`src/etl/`** — `consumer.py` (in-process queue consumer), `pipeline.py` (stage orchestration), `normalizer.py`, `arabic.py`, `extractor.py` (Groq batched extraction), `embedder.py`, `deduplicator.py`.
- **`src/services/`** — thin provider clients (`mq`, `storage`, `redis`, `sr` for Jev, `llm`): the seams that make any provider change an adapter swap, not a rewrite.
- **`src/main.py`** — app factory + lifespan: starts the in-process MQ consumer.
- **`tests/unit` · `tests/integration`** — pytest suites; integration tests run against real service containers.
- **`web/`** — reserved for the Next.js frontend (Vercel); outside this document's scope.

CI and the scheduled scrape, queue-drain, and keepalive workflows live in `.github/workflows/` (GitHub's conventional location, omitted from this tree).

---

### **8. Constraints & Risk Mitigations**

| # | Risk | Mitigation |
|---|---|---|
| 1 | Portals block cloud-runner IPs (rotating proxies are paid) | Sitemap-driven discovery, hard throttling, off-peak crons, realistic Playwright fingerprints, content-hash skip, Aqarmap first; respect robots.txt/ToS and keep volume portfolio-sized; a seeded historical dataset remains as fallback demo data |
| 2 | Free tiers change without notice (proven: Render cut bandwidth 100→5 GB in Apr 2026; Groq removed Llama from the free plan) | Thin `services/*_client.py` seams, monthly limit review, R2 / paid Neon documented as pre-approved escape hatches |
| 3 | Neon Free has no real backups (~6 h restore window) | The lake is the backup: raw JSON can replay the full pipeline; weekly `pg_dump` to the lake via GitHub Actions |
| 4 | LLM budget drain / abuse | Per-IP Redis buckets, response cache, failover pool, usage alerts (§5) |
| 5 | GitHub Actions auto-disables scheduled workflows after 60 days of inactivity | Weekly keepalive workflow re-enables them; natural commit activity helps |
| 6 | Queue backlog hits the 20K-message cap | Depth alert at 5K, scheduled GHA drain workflow, DLQ, idempotent `content_hash` processing |
| 7 | Public repo exposure (scraper logic, endpoints, secrets) | Secrets only in GHA/Render stores and never committed; internal endpoints behind a shared secret; no payloads committed |
| 8 | Gemini free tier trains on submitted content | Public listing data only; user PII never routed to any LLM; disclosed on the privacy page |

---

### **9. Build Roadmap**

| Phase | Deliverable | Why this order |
|---|---|---|
| **0 — Foundations** (week 1) | Repo skeleton (§7), dependencies, Alembic 0001–0002 (extensions + core tables), README | Nothing works without the skeleton |
| **1 — Data in** (weeks 2–3) | Aqarmap spider on GHA → lake → queue → normalizer + `arabic.py` → dedup → Postgres; nightly workflow; no LLM yet | Proves Stages 1–3 + 5 end-to-end and de-risks anti-blocking early with real data |
| **2 — Read path** (week 4) | `properties` search API (facets + geo), `market_stats` precompute, Redis warm-up, Vercel shell consuming it | Establishes the stats-first pattern the agent will lean on |
| **3 — Agent core** (weeks 5–6) | Jev (d3-ultra) → LangGraph → `db_search`/`stats_search` → `chart_gen` + `survey_gen` + `report_gen`; envelope over SSE; rate limiting | The centerpiece: charts, surveys, and reports from chat |
| **4 — LLM ETL** (week 7) | `extractor.py` on Groq (batched) + `embedder.py` → pgvector + hybrid `semantic_search` | The data is only now rich enough to deserve embeddings |
| **5 — Polish** (week 8+) | WeasyPrint PDFs (RTL + Noto Naskh Arabic), image embeddings, usage dashboard, demo GIF, load test against the §1 budgets | The last 10% that makes it look hired-grade |
