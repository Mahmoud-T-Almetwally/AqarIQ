# AqarIQ — Project Description

### **Project Overview**

A production-grade, AI-driven real estate platform tailored for the Egyptian market (Primary & Resale). It ingests data from major Egyptian portals (Aqarmap, PropertyFinder) and features an advanced LLM chatbot capable of generating customized charts, market reports, and dynamic surveys (outputting frontend UI data, not generating images) based on natural language queries.

### **Documentation**

| Document | Scope |
|---|---|
| `Project-Description.md` | Architecture, infrastructure stack, ETL pipeline, roadmap |
| `API.md` | The core read API (Phase 2: properties, locations, stats, internal) |
| `Agent-LLM.md` | The agent/LLM groundwork: key rotation, usage telemetry, model tiering, `/internal/usage/*` |


## Data pipeline (static dataset)
The pipeline runs offline on a static scraped snapshot (portal IPs block
data-center runners) — see `src/etl/pipeline.py` and `scripts/seed_db.py`.
The RabbitMQ consumer and nightly workflows are deferred.
