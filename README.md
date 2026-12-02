# AqarIQ

A production-grade, AI-driven real estate platform for the Egyptian market
(primary & resale): an extensive property search over a deduplicated
cross-portal dataset, market stats, and an LLM agent that answers in Arabic
or English with property carousels, charts, surveys and market reports.

## Documentation

| Document | Scope |
|---|---|
| `docs/Project-Description.md` | Architecture, infrastructure stack, ETL pipeline, roadmap |
| `docs/API.md` | The core read API (properties, locations, stats, internal) |
| `docs/Agent-Core.md` | The agent graph, chat surface and SSE protocol |
| `docs/Agent-LLM.md` | Key rotation, usage telemetry, model tiering, `/internal/usage/*` |

## Data pipeline (static dataset)

The pipeline runs **offline on a static scraped snapshot**: GitHub Actions
runners use datacenter IPs that the portals (PropertyFinder, Nawy) block,
so scraping runs once, locally, and everything downstream is replayable:

```bash
# 1. regenerate the dataset (developer machine, residential IP):
pip install -r requirements.txt -r requirements-scrapers.txt
cd scrappers && scrapy crawl nawy && scrapy crawl property_finder
#    -> scrappers/unified_output.jsonl (gitignored)

# 2. clean + LLM-extract + dedup + compute stats (offline, checkpointed):
python -m src.etl.pipeline --raw scrappers/unified_output.jsonl \
    --out data/processed --llm

# 3. seed the database (idempotent; safe to re-run):
DATABASE_URL=postgres+asyncpg://... python scripts/seed_db.py
```

The RabbitMQ consumer and nightly workflows are deferred (the `mq_client`
stays for a future local re-crawl). `scrappers/` is a **development
artifact**: kept for reference and dataset regeneration, never deployed —
its dependencies live in `requirements-scrapers.txt`, not the service's
`requirements.txt`, and CI only keeps it import-clean.

## CI

`python -m pytest` (offline: sqlite + fakes) · `ruff` · `mypy` ·
`scripts/smoke_core.py` — plus two tiers wired into
`.github/workflows/ci.yml`:

- **scrapers** — installs the dev-only scraper set and keeps `scrappers/`
  import-clean, so the artifact cannot rot while it sleeps.
- **live-verify** — runs `scripts/verify_api_live.py` against a disposable
  Postgres 18 + PostGIS + pgvector service: real Alembic chain, real
  fixture, real FastAPI app, SQL-computed expectations. This is the tier
  that sees Postgres-specific behavior the sqlite suite cannot.
