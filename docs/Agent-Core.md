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
    ├── filters.py      # model-authored filters: alias/coerce/correct/validate
    ├── queries.py      # the intrinsic query engine: (x, y) column model
    ├── stats_search.py # market_stats reads + location-word resolution
    ├── chart_gen.py    # {x, y, type, filters} calls → Chart.js configs
    ├── survey_gen.py   # missing-criteria surveys (LLM design, template floor)
    ├── report_gen.py   # multi-turn report: questionnaire → generate (deep_synthesis)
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
      market_stats    → chart_gen  (the canonical trend call, one leg)
      generate_chart  → the chart phase: plan (utility_json) → per call
                       {validate → repair → execute} × agent_max_charts_per_message
      generate_report → report_gen, multi-turn:
                       first leg  = questionnaire (model picks filter columns,
                                    values produced programmatically from the DB)
                       answers    → awaiting_report_input resume → generate leg
                                    (stats search + charts intrinsically, then
                                    deep_synthesis writes the .md with
                                    ```chart fences embedded; charts also stream
                                    as live chart blocks)
                       later asks = edit turns (regenerate directly, criteria
                                    from the conversation narrow it)
  → synthesis (chat_synthesis chain) wraps tool outputs conversationally
  → assistant message + blocks + state snapshot persisted
  → done event = the authoritative envelope
```

Every step emits an SSE event live (see §3); every LLM call goes through
`LLMPool.chat` with full telemetry attribution (task, tool, user, device,
session), so `/internal/usage` answers per-user volumes.

### 2.1 The tool-call contract (the agent-loop rewrite)

* **Chart calls are model-authored JSON** — `{"x": <dimension>,
  "y": <measure>, "type": <registry type>, "filters": {...}}` — one
  object per chart. `y` can never equal `x`; the (x, y) pair names the
  data source (`queries.VALID_PAIRS`); `filters` uses the same
  vocabulary as browsing/market stats, parsed through `tools/filters.py`
  (aliases resolved, `"5M"`/`"٥ مليون"` coerced to EGP, vocab
  singularized, inverted ranges swapped, everything re-validated through
  `PropertySearchFilters`).
* **The error-feedback loop** — an invalid call's errors go back to the
  model (`prompts.build_chart_repair_messages`) for repair, at most
  `AGENT_TOOL_REPAIR_MAX_ATTEMPTS` rounds; when the budget is spent a
  best-effort floor substitutes defaults (the default measure for x,
  the source's natural chart type). **The client never sees a
  validation error**: failed calls are skipped silently and only the
  synthesized answer mentions, conversationally, what could not be
  built. Raw tool errors are logged server-side and ship as polite
  retry hints, never as error text.
* **Prompts derive from the parser's registry** — the planning and
  repair system prompts are *generated* from `queries.VALID_PAIRS`,
  `queries.DIMENSIONS/MEASURES` and `chart_gen.CHART_TYPES` (lazy
  PEP 562 attributes — the tool layer imports this module, so an eager
  build would be circular). Hand-written vocabularies in the prompts
  drifted from the parser once already: the repair prompt never taught
  the pair table, so the model repaired `y == x` into an invalid pair
  and burned the retry budget; the sync is now mechanical
  (`tests/unit/agent/test_scenario_regressions.py`). Validation errors
  are self-sufficient — the `x == y` error names the default measure
  for x — so a model reading only the errors can fix the call.
* **Stats-slice sources acknowledge filters they cannot express** —
  `month × avg_price_per_m2` (the precomputed stats series) and the
  leaderboard slice narrow only on location ids and property types;
  a corrected filter set carrying anything else (price bounds, rooms,
  finishing …) is not silently dropped: `run_query` runs one bounded
  cached `PropertiesRepository.count` with the full corrected set and
  marks the dataset `partial` (`matching_listings` /
  `partial_filters` ride the summary for synthesis) — the query layer
  provably sees the user's filters and the chart's story stays honest.
* **Multi-chart** — one message may request up to
  `AGENT_MAX_CHARTS_PER_MESSAGE` charts; each is a separate
  `chart_gen` execution with its own `tool_start`/`tool_end` events
  and its own chart block.
* **Intrinsic queries** — there is no separate data-query tool:
  `chart_gen`, `report_gen` and `survey_gen` perform their queries
  through `tools/queries.py` (stats series, facet counts, the stats
  leaderboard, scatter pages) over the same Redis-cached repositories
  the read API uses.
* **The report questionnaire's values are programmatic** — the model
  chooses *which* filter columns to ask about
  (`tools/report_gen.QUESTIONNAIRE_COLUMNS`); every option value comes
  from the database (facet counts, the locations vocabulary) or fixed
  bounds — never from the LLM. Answers map back to criteria slots in
  code (`price_range` labels → budget bounds).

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
| Tool error (ToolError)   | Polite retry-hint block (raw error logged, never shipped); session survives |
| Chart-call misuse        | Error-feedback loop repairs the call; after the retry budget the best-effort floor delivers a chart; the client never sees validation errors |
| Chart planning/repair unavailable | Deterministic trend floor answers (one canonical chart) |
| Report questionnaire LLM unavailable | Deterministic questionnaire floor (location, type, price range) |
| Redis outage             | Quotas fail open (logged); in-memory store enforces anyway  |
| No database              | Chat API returns the standard 503 envelope                  |
| No object storage        | Uploads fall back to a local store (dev only)               |
| No embedding credentials | Semantic search runs the FTS leg only (RRF over one list)   |

## 6. New environment variables

See `.env.example` § "Agent chat": `RATE_LIMIT_*` (five knobs),
`CHAT_STREAM_HEARTBEAT_SECONDS`, `CHAT_MESSAGE_MAX_LENGTH`,
`CHAT_HISTORY_MAX_MESSAGES`, `AGENT_MAX_TOOL_CALLS_PER_MESSAGE`,
`AGENT_MAX_CHARTS_PER_MESSAGE`,
`AGENT_TOOL_REPAIR_MAX_ATTEMPTS`, `AGENT_SURVEY_MAX_QUESTIONS`.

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

## 9. The agent-loop rewrite (2026-12-14)

The tool-call contract changed shape: the chart, report and survey
tools **perform their queries intrinsically** (the stand-alone
`data_query` tool is gone), chart calls are model-authored JSON
validated and corrected in one shared layer, and misuse is repaired by
the model rather than reported to the user.

* **`tools/filters.py`** — every model-authored `filters` object
  passes one guard: alias resolution (``budget`` → ``price_max``,
  ``type`` → ``property_type``, ``location`` → the cities/compounds
  split), money coercion (``"5M"``, ``"٥ مليون"``, ``"5,000,000"`` →
  EGP integers), vocabulary singularization, inverted-range swaps and
  final validation through `PropertySearchFilters` itself. Unknown
  keys drop with a note; nonsense values become retry-worthy errors.
  Session criteria ride as the base — a call narrows the conversation,
  never silently widens it.
* **`tools/queries.py`** — the (x, y) column model: the pair *is* the
  query. `month × avg_price_per_m2` reads the precomputed market-stats
  series; `city|compound|governorate|property_type × count` reads the
  read API's facet counts (the `city` facet was added to
  `build_facets_select` — `data_query`'s old `counts_by_location`
  referenced a facet that never existed); `city|property_type ×
  avg_price_per_m2` reads the stats leaderboard (listing-count
  weighted); `size_m2 × price_egp` reads one bounded search page.
* **`chart_gen.py`** — the call is `{x, y, type, filters}` (the exact
  spec): columns fuzzy-resolve (aliases, plurals, prefixes), swapped
  axes swap, `x == y` and unknown columns/types/pairs are errors the
  feedback loop relays to the model, and the best-effort floor keeps
  what parsed with defaults substituted for what did not.
* **`graph.py`** — the chart phase: one `utility_json` planning hop
  proposes up to `AGENT_MAX_CHARTS_PER_MESSAGE` calls; each runs
  through validate → repair (≤ `AGENT_TOOL_REPAIR_MAX_ATTEMPTS`
  model rounds) → floor → execute. Failures skip silently; the raw
  error is never client copy.
* **`report_gen.py`** — multi-turn: the questionnaire leg is first,
  always (the model picks the filter columns, the DB supplies every
  value); answers resume into the generate leg through
  `awaiting_report_input` (the `/survey` endpoint serves both state
  machines); later report requests regenerate directly (the edit
  path). The generate leg's quota gate fires only on generate — the
  questionnaire spends no report budget.
* **`survey_gen.py`** — the criteria survey's location options come
  from the facets query (live counts) with the static list as the
  no-database floor; the LLM-designed path has its location options
  *replaced* by the programmatic ones.
* **Scenario tests** — `tests/integration/test_agent_scenarios.py`
  runs the same pipeline against the real Gemini API
  (`GEMINI_API_KEY=… pytest tests/integration -m llm`): multi-chart
  requests, filters reaching the query layer, the repair prompt fixing
  a misused call, and the full questionnaire → answers → report
  flow, each asserted against the end-result blocks over a recorded
  fake database. Without the key (or from a region-blocked network)
  the module skips with an explicit reason — nothing silently passes.
