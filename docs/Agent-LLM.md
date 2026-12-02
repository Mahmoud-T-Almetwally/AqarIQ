# AqarIQ — Agent / LLM Architecture (Groundwork)

The groundwork layer for the agent architecture described in
Project-Description §4: **key rotation**, **usage telemetry** and
**model tiering** — everything the Phase-3 agent core (Jev → LangGraph →
tools → synthesis) will sit on. The core read API (see `API.md`) is
untouched; this layer adds the `src/agent/llm/` package, extends
`src/services/llm_client.py` with a multi-account mode, and exposes the
usage data a dashboard will consume later.

The three pieces answer one constraint: **free-tier quotas are per
model, per key (account)** — so throughput comes from spending the
right model's budget on the right task, across as many keys as the
environment provides, and from never spending a request to discover a
budget that is already exhausted.

---

## 1. Module map

```text
src/agent/llm/
├── quotas.py     # static per-model free-tier catalog + provider-day math
├── keys.py       # KeyRing / KeyRingSet: multi-account rotation + admission control
├── telemetry.py  # UsageTracker (dims, windows, events) + RedisUsageStore
├── routing.py    # task profiles → failover chains (env-overridable)
└── pool.py       # LLMPool (task-aware failover) + make_llm_stack factory

src/services/llm_client.py   # + key-ring mode, per-attempt telemetry hook
src/api/usage.py             # /internal/usage/* dashboard endpoints
src/api/internal.py          # mounts the usage router behind the shared secret
src/main.py                  # lifespan wiring: stack, restore, flush loop
src/core/config.py           # GEMINI_API_KEYS / GROQ_API_KEYS, chains, telemetry
```

Layering: `quotas` → `telemetry` → `keys` → `pool`, with
`services/llm_client` consuming the ring/telemetry types through
annotations only (no services→agent runtime import, so no cycles). The
failover pool owns *ordering*; the clients own *transport, retries and
key selection*; the rings own *admission*; the tracker owns
*accounting*.

---

## 2. The quota catalog (`quotas.py`)

The verified free-tier limits (Nov 2026), per **model**, per **key**.
Everything below multiplies by the number of keys found in the
environment.

**Gemini** (daily quotas reset at midnight *Pacific*):

| Model | RPM | TPM | RPD |
|---|---:|---:|---:|
| `gemini-4-hydrogen` | 5 | 250K | 20 |
| `gemini-3.8-flash` | 5 | 250K | 20 |
| `gemini-3.6-flash` | 5 | 250K | 20 |
| `gemini-3.5-flash-lite` | 15 | 250K | 500 |
| `gemini-3.1-flash-lite` | 15 | 250K | 500 |
| `gemini-3-flash` | 5 | 250K | 20 |
| `gemini-2.5-flash` | 5 | 250K | 20 |
| `gemini-2.5-flash-lite` | 10 | 250K | 20 |

**Groq** (daily quotas reset at midnight *UTC*):

| Model | RPM | TPM | RPD | TPD |
|---|---:|---:|---:|---:|
| `meta-llama/llama-prompt-guard-2-22m` | 30 | 15K | 14.4K | 500K |
| `meta-llama/llama-prompt-guard-2-86m` | 30 | 15K | 14.4K | 500K |
| `openai/gpt-oss-120b` | 30 | 8K | 1K | 200K |
| `openai/gpt-oss-20b` | 30 | 8K | 1K | 200K |
| `openai/gpt-oss-safeguard-20b` | 3 | 2K | 1K | 200K |
| `qwen/qwen3.8-27b` | 30 | 8K | 1K | 200K |

Models absent from the catalog (the SR router, brand-new ids) are
**unmanaged**: they rotate keys but carry no local admission control —
provider 429s remain the guard, exactly the pre-rotation behavior.
`gemini-embedding-2` stays out (different quota class; the ETL embedder
paces itself with its own budget settings). When providers change
these numbers, update the table via a normal PR; *swapping models* in
chains stays a deploy-time env change.

Day-window arithmetic is timezone-aware (`DayWindow` /
`seconds_to_next_minute`), so RPD/TPD counters reset on the provider's
clock, not the server's.

---

## 3. Key rotation (`keys.py`)

### Configuration

```bash
# Comma-separated; as many accounts as you have. Aliases are
# position-derived (gemini-1, gemini-2, …) and never secret.
GEMINI_API_KEYS=key-a,key-b,key-c
GROQ_API_KEYS=key-x,key-y

# The singular forms still work and fold into the same pool:
GEMINI_API_KEY=...        # → a one-key ring
```

A ring exists per provider even with one key, so single-account setups
share the same admission-control path as multi-account ones.
`make_llm_clients` (and therefore the ETL extractor) picks ring mode up
automatically when plural keys are configured.

### Selection: least-utilized-first

`KeyRing.acquire(model, est_tokens)` picks, among **admissible** keys,
the one with the lowest current-minute request ratio (ties: lowest
day ratio, then stable index). With 5 RPM per key and 4 keys this
yields a genuine ~20 RPM aggregate instead of draining key 1 then
failing. A key is admissible when:

* it is not disabled (an auth-dead key, see below);
* its per-(key, model) `ProviderQuota` is not cooling down (armed from
  a 429 `Retry-After`, or from a 200 whose
  `x-ratelimit-remaining-requests` hit zero);
* the provider-reported remaining tokens (when sent — Groq does) fit
  the request;
* **our local counters** say the request fits: `minute_requests + 1 ≤
  RPM·s`, `minute_tokens + est ≤ TPM·s`, `day_requests + 1 ≤ RPD·s`,
  `day_tokens + est ≤ TPD·s` — where `s` is
  `LLM_ADMISSION_SAFETY_FACTOR` (0.9 by default: in-flight races and
  estimate drift stay under the real ceiling; provider 429s close the
  remainder).

Local counting is a **reservation**: `acquire` increments the request
counter *before* the HTTP call (concurrent in-flight requests cannot
collectively overshoot RPM) with a rough token estimate
(`chars/3 + completion cap` — conservative for Arabic); the response's
real `usage` **settles** the estimate afterwards. Both the tracker and
a tracker-less ring count with identical `QuotaWindows` semantics, so
standalone runs (the ETL extractor, which builds clients without a
tracker) still rotate and admit correctly.

When no key is admissible, `acquire` raises `LLMRateLimitError`
carrying `retry_after` = seconds until the earliest constraint on any
key releases (minute boundary, provider-day rollover, or cooldown
expiry) — the pool then fails over to the next model with the same
hint the provider itself would have given.

### Failure handling inside one call (`llm_client.chat`)

* **429** → the (key, model) quota arms its cooldown; if another key is
  admissible, the *same logical call* rotates to it immediately — no
  sleep (a different budget, not a retry of the same one), no extra
  provider budget spent. With a single key, behavior is unchanged from
  the original client: fail fast, never retry into a known-exhausted
  budget.
* **401/403** → the key is disabled provider-wide for an hour
  (`AUTH_FAILURE_COOLDOWN_SECONDS`); the call rotates to a healthy key.
  One bad credential never takes the provider down.
* Response envelopes gain `key` (the alias that served the request) and
  `attempts` (HTTP round-trips this call took) for logging and the
  response `usage` block of the chat API.

---

## 4. Model tiering (`routing.py`)

Tasks declare failover chains; the pool walks them. Every chain is
env-overridable (`LLM_CHAIN_*`, comma-separated) and validated at
startup (each model must resolve to a provider; unknown ids fail
fast).

| Task profile | Default chain | Why |
|---|---|---|
| `chat_synthesis` | gemini-3.5-flash-lite → gemini-3.1-flash-lite → groq/gpt-oss-120b → groq/qwen3.8-27b | The Flash-Lite pair is the only *conversational-scale* Gemini budget (15 RPM / 500 RPD per key); Groq's separate 1K-RPD buckets catch the overflow without touching Gemini's 20-RPD flagships. |
| `deep_synthesis` | gemini-4-hydrogen → 3.8-flash → 3.6-flash → 3-flash → 2.5-flash → 2.5-flash-lite → …then the chat chain | Market reports and long analysis are the rare-but-valuable job the 20-RPD-per-key flagships exist for; when spent, it degrades gracefully into the chat chain instead of failing. |
| `etl_extraction` | groq/gpt-oss-120b → gpt-oss-20b → qwen3.8-27b | The nightly batch keeps its Groq-first posture; the two same-quota siblings are fresh fallback buckets (8K TPM / 200K TPD each). |
| `guardrail` | llama-prompt-guard-2-86m → -22m | Injection classification on cheap classifiers with huge daily budgets — never risks the chat budget. |
| `moderation` | gpt-oss-safeguard-20b → guardrail chain | The actual moderation model first (3 RPM is plenty for spot checks), prompt-guard pair behind it. |
| `utility_json` | gpt-oss-20b → qwen3.8-27b → gpt-oss-120b | Small structured side-tasks (titles, JSON repair, labels) spend the *otherwise-idle* budgets first; the workhorse 120b is the last resort — request preservation made explicit. |
| `intent_routing` | the configured `SR_ROUTER_MODEL` | Jev stays on the vLLM-SR decision model; single-key by design (§4), not part of the Gemini/Groq rotation. |

`LLMPool.chat(messages, task=…, tool=…, user_id=…, device_id=…,
session_id=…)` is the single entry point the future chat endpoint and
agent nodes will call: it resolves the chain, calls each model's
provider client (which rotates keys internally), fails over on any
deliberate `LLMError`, records one logical-call telemetry event, and —
when the whole chain is spent — raises a single `LLMError` summarizing
every model's failure code. The pool never *waits* on rate limits;
waiting is a caller policy (the ETL extractor sleeps out TPM windows;
chat fails over instead).

---

## 5. Telemetry (`telemetry.py`)

Two granularities, both recorded on every call:

* **Attempt** (one HTTP round-trip, recorded inside the client): dims
  `model`, `provider`, `key`, `status` **plus the caller's context**
  (`task`, `tool`, `user`, `device`, `session`) — so the dashboard can
  answer "how many requests did this user/device make against this
  model" — with tokens on success. Statuses: `ok`, `rate_limited`,
  `timeout`, `auth_error`, `error`. Direct client calls without a
  context (the ETL extractor) count under task `direct`.
* **Call** (one logical pool invocation): totals (call count, average
  latency) and a bounded event ring (last
  `LLM_TELEMETRY_MAX_EVENTS`=500) carrying the failover chain, final
  key, latency, tokens and error codes — the activity feed.

Counters use fixed UTC windows (`minute` / `hour` / `day`) that reset
lazily on write and read as zero when stale — no pruning job, no
background task. Distinct values per dimension are capped
(`LLM_TELEMETRY_MAX_DIMENSION_VALUES`=256, overflow aggregates under
`"(other)"`) so anonymous-id floods cannot grow memory.

**Storage** follows the free-tier budgets:

* live counters are **in memory** (one process on Render — the whole
  live truth, same argument as `services/rate_limit.py`); dashboard
  reads cost zero Redis commands and zero Neon wake-ups;
* only **daily quota counters persist to Redis**, as a single JSON
  blob (`llm:usage:daily`, one `SET` every
  `LLM_TELEMETRY_FLUSH_SECONDS`=600 plus one final flush on graceful
  shutdown, one `GET` at boot to restore) — RPD/TPD admission control
  survives Render's daily restarts without spending the shared
  500K-commands/month budget on per-request writes. Outages degrade
  silently (the wrapper logs; telemetry becomes process-local until
  Redis returns). `LLM_TELEMETRY_ENABLED=false` disables persistence
  entirely.

**Privacy**: `user_id` / `device_id` / `session_id` are opaque labels
supplied by the caller (the chat API will pass a hashed IP or a
client-generated device id). Raw PII never enters telemetry, mirroring
the project-wide LLM privacy stance (§8).

---

## 6. The usage API (`api/usage.py`)

Mounted under the shared-secret internal router — usage data is
operational, not public: it names models, key aliases and per-user
volumes. A future admin dashboard consumes these server-side; the
secret never reaches the browser. All reads are in-memory: poll as
aggressively as you like.

| Endpoint | Purpose |
|---|---|
| `GET /internal/usage?window=minute\|hour\|day` | Overview: totals, every `by_<dim>` rollup, key-ring health |
| `GET /internal/usage/catalog` | The static quota tables (dashboard limits cards) |
| `GET /internal/usage/profiles` | Task profiles with their effective (env-resolved) chains |
| `GET /internal/usage/keys` | Per-key health: cooldowns, per-model utilization vs limits, provider-reported remaining |
| `GET /internal/usage/models` | Usage by model, joined with catalog limits where known |
| `GET /internal/usage/dimensions/{dimension}` | One rollup: `model, provider, key, status, task, tool, user, device, session` |
| `GET /internal/usage/events?limit=50` | Recent logical-call events (newest first, bounded ring) |

Auth: `Authorization: Bearer <secret>` or `X-Internal-Secret: <secret>`
(same as the other `/internal/*` endpoints). When telemetry is not
configured the endpoints answer `{"status": "disabled"}` with 200 — an
empty dashboard is a state, not a failure.

Example — `GET /internal/usage?window=hour`:

```json
{
  "status": "ok",
  "window": "hour",
  "window_started_at": "2026-11-30T18:00:00+00:00",
  "totals": {"requests": 12, "ok": 10, "errors": 2, "rate_limited": 2,
             "calls": 9, "tokens_in": 18234, "tokens_out": 3910,
             "avg_latency_ms": 1340.2},
  "by_model": [{"value": "gemini-3.5-flash-lite", "requests": 8, "ok": 8, ...}],
  "by_user":  [{"value": "u-3f9a…", "requests": 6, ...}],
  "key_rings": [
    {"provider": "gemini", "keys_configured": 3, "safety_factor": 0.9,
     "keys": [{"alias": "gemini-1", "status": "available", "models": [
        {"model": "gemini-3.5-flash-lite",
         "usage": {"minute_requests": 1, "day_requests": 40, ...},
         "limits": {"rpm": 15, "tpm": 250000, "rpd": 500},
         "provider_reported": {"remaining_requests": null}}]}]}
  ]
}
```

---

## 7. Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEYS` / `GROQ_API_KEYS` | — | Comma-separated account keys; the plural form (a singular `*_API_KEY` still works and folds in) |
| `LLM_CHAIN_CHAT_SYNTHESIS` … `LLM_CHAIN_UTILITY_JSON` | profile defaults | Comma-separated failover chains per task |
| `LLM_TELEMETRY_ENABLED` | `true` | Gates the Redis persistence (tracker always runs) |
| `LLM_TELEMETRY_FLUSH_SECONDS` | `600` | Blob flush interval (min 10) |
| `LLM_TELEMETRY_MAX_EVENTS` | `500` | Event ring bound |
| `LLM_TELEMETRY_MAX_DIMENSION_VALUES` | `256` | Per-dimension cardinality cap |
| `LLM_ADMISSION_SAFETY_FACTOR` | `0.9` | Local admission treats limits as this fraction |

Production validation accepts either key form (`GEMINI_API_KEY` **or**
`GEMINI_API_KEYS`), and `safe_summary` logs the configured key counts.

---

## 8. Wiring & integration

`main.py`'s lifespan builds the stack unconditionally
(`make_llm_stack`) — tracker and rings exist even with no credentials,
so the usage API has a stable surface — and hangs it on
`app.state.llm_tracker` / `llm_rings` / `llm_pool`. Missing providers
are warnings, not boot failures (a local env with only a Groq key gets
a working partial pool; an absent provider's chain models simply fail
over and surface as `unavailable` in telemetry). With Redis
configured, the lifespan restores the day counters and starts the
flush loop; shutdown cancels it and performs the final flush.

The Phase-3 chat endpoint will call exactly one thing:

```python
pool = request.app.state.llm_pool
response = await pool.chat(
    messages,
    task="chat_synthesis",          # or intent_routing / guardrail / …
    tool="chart_gen",               # agent tool that triggered the call
    user_id=user_label,             # hashed IP / device id — opaque
    device_id=device_id,
    session_id=session_id,
    temperature=0.4,
)
# response.content / .model / .key / .attempts / .usage
```

Everything else — chain, keys, admission, failover, quota telemetry,
the `usage` block for the response envelope — is already the pool's
job.

---

## 9. Design decisions & known limitations

| Decision | Rationale |
|---|---|
| Admission control is local + header-fused, never header-only | Headers update only on *our* calls (a second process makes them stale); local counters only know our view. Both must agree; provider 429s close the gap and arm cooldowns — the ground truth either way. |
| Daily counters persist as one JSON blob, not per-request writes | Upstash's 500K commands/month is shared with the response cache; one `SET` per 10 min keeps telemetry ≈free. |
| Blob is per-process (last writer wins, max-merge on restore) | Render runs one process; a concurrent GHA ETL run overwrites for its duration — rare, self-correcting via provider 429s, documented. Cross-process daily budgets land when the ETL moves onto the pool. |
| Aliases are position-derived | No secret material in telemetry; reordering the env list mid-day re-attaches counters to different aliases (rare; admission control self-corrects from headers). |
| A rejected attempt still counts locally | Conservative admission: a 429'd request reserves budget it may not have consumed; better to under-utilize than hammer. |
| The pool never sleeps out rate limits | Failover is the chat-side policy (user-facing latency); waiting is the ETL-side policy (batch throughput). Both exist, in different layers, on purpose. |
| ETL extractor still calls clients directly | Its rolling-minute TPM pacer is load-bearing for the nightly batch; ring-mode clients already give it rotation. Migrating it to `pool.chat(task="etl_extraction")` is a follow-up (it would unify pacing + telemetry + the Redis blob across processes). |

**Follow-ups** (Phase 3+): chat endpoint builds `CallContext` from
request identity; Jev/LangGraph nodes route through the pool per task;
guardrail tool uses the `guardrail`/`moderation` profiles; JSON-repair
uses `utility_json`; the dashboard itself.

---

## 10. Verification

* `python -m pytest` — 809 unit tests (all sessions' additions included;
  catalog, rings, telemetry windows/persistence, routing, pool
  failover, client ring mode, usage API + lifespan wiring).
* `ruff check src/ tests/` and `mypy` (src/) — clean.
* `PYTHONPATH=. python scripts/smoke_core.py` — offline API smoke
  unchanged (8 checks).
