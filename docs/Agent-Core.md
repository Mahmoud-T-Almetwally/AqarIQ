# AqarIQ — Agent Core (Phase 3)

The agent layer itself, built on the groundwork of `Agent-LLM.md`: the
Jev → graph → tools → synthesis pipeline, the SSE chat surface, and the
per-user rate limits. The core read API (`API.md`) is untouched.

## 1. Module map

```text
src/agent/
├── state.py            # AgentState/Criteria: JSONB-snapshot state machine
├── blocks.py           # the §5 response envelope: Pydantic block models + SSE frames
├── prompts.py          # prompts + the SR decision question set + chart/report markers
├── intent.py           # Jev: SR decision routing + slot floor, heuristic fallback
├── guardrails.py       # prompt-guard models first (loop step 1) + pattern floor
├── graph.py            # the orchestrator: guard → decision → tools → synthesis
└── tools/
    ├── base.py         # ToolContext, ToolError, TOOL_REGISTRY
    ├── db_search.py    # criteria → PropertySearchFilters → PropertiesRepository
    ├── data_query.py   # data queries & summarization (metrics → chart-ready datasets)
    ├── stats_search.py # market_stats reads + location-word resolution
    ├── chart_gen.py    # Chart.js config registry (bar/line/scatter/pie/…)
    ├── survey_gen.py   # missing-criteria surveys (LLM design, template floor)
    ├── report_gen.py   # deep_synthesis report: .md with queries & charts embedded
    └── semantic_search.py  # hybrid vector+FTS (RRF) + QueryEmbedder

src/agent/llm/sr.py     # the vLLM-SR System One decision client
src/services/llm_client.py   # policy-driven OpenAI-compatible transport
src/services/llm_status.py   # per-provider documented status policies
src/api/chat.py         # the HTTP/SSE surface (see §3)
src/api/chat_schemas.py # request models (bounded)
src/api/deps.py         # + ChatDeps bundle, chat limiter, embedder, identity
src/core/security.py    # hashed per-user identity (IP + optional device id)
src/core/rate_limit.py  # declarative per-user limit table + enforcer
src/db/repositories/chat.py  # sessions / messages / reports
src/db/search.py        # + hybrid search builders + reciprocal_rank_fusion
src/db/models.py        # + ChatReport, ChatSession.user_key, ChatMessage.blocks
alembic/versions/0006_agent_core.py
src/main.py             # lifespan: chat limiter, query embedder, storage client
```

## 2. The turn (one message's path)

```
POST /api/v1/chat/sessions/{id}/messages
  → quota check (messages: 10/hour, 20/day per user)
  → user message persisted (crash-safe: lose the answer, never the question)
  → guardrails.screen_with_classifier        [loop step 1: the guard models]
      blatantly-unsafe pattern → block (zero LLM calls)
      every message → Groq llama-prompt-guard-2 (BENIGN/INJECTION/JAILBREAK)
      block   → polite refusal block, no other LLM call
      sanitize→ strip injection phrase, continue
  → Jev: pool.decide on the SR decision model  [loop step 2: the decision]
      intent choice + missing-criteria noul + injection noul
      + ambiguity score + chart-type choice (one System One call)
      slot extraction: regex floor ∪ one utility_json call (search intents)
  → survey resume: awaiting_criteria + structured answers → criteria merge
  → task assignment → tool plan (linear, ≤ agent_max_tool_calls_per_message):
      property_search → db_search  (or survey_gen when criteria are empty)
      semantic_search → semantic_search  (embed query, RRF with FTS leg)
      market_stats    → data_query → chart_gen
      generate_chart  → data_query → chart_gen (decision model's chart type)
      generate_report → report_gen (deep_synthesis: .md file with
                       data queries + ```chart fences embedded, charts
                       also streamed as live chart blocks)
  → synthesis (chat_synthesis chain) wraps tool outputs conversationally
  → assistant message + blocks + state snapshot persisted
  → done event = the authoritative envelope
```

Every step emits an SSE event live (see §3); every LLM call goes through
`LLMPool.chat` with full telemetry attribution (task, tool, user, device,
session), so `/internal/usage` answers per-user volumes.

## 3. SSE protocol

`text/event-stream` straight from Render (never proxied through Vercel).
Events: `message_start` → (`tool_start`, `tool_end`)* → `block`* →
`done` | `error`; `: heartbeat` comments every
`CHAT_STREAM_HEARTBEAT_SECONDS` during slow turns. `done` carries the
complete `ChatEnvelope` (version, session_id, message_id, blocks,
usage{ms, blocks, tool_calls, llm_calls}); live `block` events arrive in
completion order, `done`'s blocks in canonical order (text first).
`stream=false` returns the same envelope as plain JSON.

Block types: `text` (md), `properties` (carousel cards + total + the
canonical `GET /api/v1/properties` query for "see all"), `chart`
(Chart.js config — the server never rasterizes), `survey`
(sliders/selects, answers POST back), `report` (md + report_id +
download link).

## 4. Per-user rate limits

Identity (`core/security.py`): `user_key = HMAC(pepper, device-id or ip)`
— 16 hex chars, no raw PII in keys, logs, or telemetry. Device id
(header, client-generated) wins over IP; both hashed with `SECRET_KEY`
as pepper.

Fixed-window counters in Redis (`INCR` + `EXPIRE` via the existing
`incr_with_ttl`; fail-open on outage, logged) with an in-memory
fallback store for Redis-less environments:

| Action (limit id)     | Default budget | Setting                            |
|-----------------------|----------------|------------------------------------|
| `messages`            | 10/hour, 20/day| `RATE_LIMIT_MESSAGES_PER_*`        |
| `sessions`            | 5/day          | `RATE_LIMIT_SESSIONS_PER_DAY`      |
| `uploads`             | 10/day         | `RATE_LIMIT_UPLOADS_PER_DAY`       |
| `report_downloads`    | 10/day         | `RATE_LIMIT_REPORT_DOWNLOADS_PER_DAY` |
| `reports` (generation)| 3/day          | `RATE_LIMIT_REPORTS_PER_DAY`       |

Rejected actions raise the standard 429 envelope with `Retry-After`.
`GET /chat/quota` exposes remaining budgets (a read) so the UI can
disable the send button honestly.

## 5. Degradation posture (mirrors §1)

| Failure                  | Behavior                                                    |
|--------------------------|-------------------------------------------------------------|
| No LLM credentials/pool  | Heuristic intent + template surveys + artifact-only answers |
| Intent model error       | Heuristic floor answers; never blocks the turn              |
| Synthesis failure        | Artifacts still delivered with a fallback lead-in          |
| Tool error (ToolError)   | Conversational "hit a snag" block; session survives         |
| Redis outage             | Quotas fail open (logged); in-memory store enforces anyway  |
| No database              | Chat API returns the standard 503 envelope                  |
| No object storage        | Uploads fall back to a local store (dev only)               |
| No embedding credentials | Semantic search runs the FTS leg only (RRF over one list)   |

## 6. New environment variables

See `.env.example` § "Agent chat": `RATE_LIMIT_*` (five knobs),
`CHAT_STREAM_HEARTBEAT_SECONDS`, `CHAT_MESSAGE_MAX_LENGTH`,
`CHAT_HISTORY_MAX_MESSAGES`, `AGENT_MAX_TOOL_CALLS_PER_MESSAGE`,
`AGENT_SURVEY_MAX_QUESTIONS`.

## 7. Verification

* `python -m pytest` — the unit suite (grew with each agent session:
  state snapshotting, blocks/SSE frames, heuristic intent over Arabic
  and English, guardrail verdicts, rate-limit windows (memory + Redis),
  RRF fusion, filter projection, chart builders, survey template +
  answer application, graph turns over fakes (search with carousel,
  missing-criteria survey routing, blocked messages, chitchat,
  synthesis-failure degradation, live block events, the report-quota
  gate, intent_hint routing), and 23 HTTP-level chat tests — SSE event
  sequences, 429 + `Retry-After`, uploads/attachment caps, survey
  resume end-to-end, report download (JSON + markdown file) and
  ownership 404s).
* `ruff check src/ tests/` and `mypy` (src/) — clean.
* `PYTHONPATH=. python scripts/smoke_core.py` — offline chat checks
  (sessions, first-turn, survey state machine, SSE framing, quota read,
  429 + `Retry-After`, report ownership) on top of the existing layers.
* Migration chain: 0001 → 0006 renders; drift tests updated (head,
  table set, model↔migration coverage).

## 8. Completeness notes (2026-12-01 second pass)

Everything specified for the chat surface is now wired:

* **Report quota enforced at generation** — the graph's pre-tool gate
  (`QUOTA_GATED_TOOLS`) consumes the `reports` budget before
  `report_gen` runs; a refusal streams as a conversational block with a
  `quota_exceeded` tool event, never a broken turn.
* **Attachments end-to-end** — uploads return tickets; messages
  validate them (per-message cap, ticket ownership, per-chat cap via
  `count_session_attachments`) and persist resolved lake keys on the
  user turn (`attached_files`), never raw URLs.
* **Attachment JSONB null fix (2026-12-06)** — the optional JSONB
  columns (`chat_messages.attached_files`/`blocks`,
  `chat_sessions.state`, `chat_reports.context`) are declared
  `JSONB(none_as_null=True)`: without it, SQLAlchemy's asyncpg dialect
  bound Python `None` as the JSON literal 'null' (a scalar), which the
  `ck_chat_messages_attached_files_limit` check constraint rejects —
  every no-attachment message failed with a CheckViolationError. The
  count query additionally guards `jsonb_typeof(...) = 'array'` against
  legacy scalar rows.
* **Attachments reach the RAG path** — the turn's resolved descriptors
  ride `ToolContext.shared['attachments']`; `semantic_search` reads the
  files back (lake keys decompressed via `get_bytes_gz`, `local://`
  dev keys from the process registry), converts PNG/JPEG attachments
  to downscaled `inline_data` parts, and embeds them with the query
  text in one `batchEmbedContents` call (image-reference search,
  formerly a Phase-5 item). PDF/WebP are skipped (the embedding API is
  PNG/JPEG-only); any read or embed failure degrades to text-only.
* **Web UI attachment wiring** — the chat composer gained an attach
  button (paperclip): files are client-checked (type/size/cap),
  uploaded for tickets, shown as removable chips, and sent as
  `attachments` on both the first-message and follow-up turns.
* **First message persisted** — `POST /chat/sessions` with a message
  stores the user turn before the graph runs, exactly like
  `send_message` (crash-safe ordering held on both entrances).
* **Live `block` SSE events** — every artifact streams the moment its
  tool completes; `done` remains the authoritative order.
* **`intent_hint`** — the structured survey-resume path skips the Jev
  call (one LLM request saved per answered survey).
* **Report download** — `format=md|txt` serves the report as a
  `text/markdown` file with a content-disposition filename.
* **Message length policy** — `chat_message_max_length` (2000) enforced
  with the standard 422 envelope.

Remaining Phase-5 items, as planned in Project-Description §9: PDF
export via WeasyPrint. (Image-reference semantic search — the
`embed_query` seam accepting image parts — landed with the attachment
RAG path above.)
