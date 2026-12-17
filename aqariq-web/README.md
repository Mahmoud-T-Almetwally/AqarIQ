# AqarIQ — Web Frontend

The React SPA for **AqarIQ**, an AI-driven Egyptian real-estate platform.
This app consumes the FastAPI backend (repo root: `src/`, `alembic/`, see
`docs/`) and renders its three surfaces:

| Route | What it is |
|---|---|
| `/` | Landing page — frosted panels over an Egypt/Nile backdrop, features, demo warnings, phased tech roadmap, market leaderboard chart |
| `/browse` | Map-first property search (default) with a rows/table alternative, floating filter sidebar, mobile swipe-up filter sheet |
| `/chat` | The AI analyst — SSE streaming chat with live tool activity, property carousels, Chart.js charts, surveys, and report downloads |

**Stack:** React 19 · TypeScript · Vite 8 · Tailwind CSS v4 · react-leaflet 5
(theme-aware Esri gray-canvas tiles) · Chart.js 4 (react-chartjs-2) · react-router 7.
Dark theme by default; the system preference infers the starting mode, and the
top-bar toggle switches between dark and light only.

---

## Getting started

```bash
# 1. install
npm install

# 2. run the backend (repo root — see docs/API.md for full setup)
#    It serves http://localhost:8000 with CORS for localhost:3000.
uvicorn src.main:app --reload

# 3. run the frontend (dev server proxies /api → localhost:8000)
npm run dev
# → http://localhost:3000
```

### Environment variables

The frontend and the backend deploy on **different services with different
domains**, so the deployed app must point at the API explicitly. The base
URL is resolved at startup — first non-empty value wins:

1. **Runtime** — `dist/config.js` (from `public/config.js`) sets
   `window.__AQARIQ_API_BASE_URL__`. Edit that one file on any static host
   after the build to repoint the app at any backend — no rebuild needed.
2. **Build time** — `VITE_API_BASE_URL` (`.env.local`, or the host's build
   env such as the Vercel dashboard).
3. **Same origin** — empty base, valid only in local dev (the Vite proxy).

| Variable | Default | Purpose |
|---|---|---|
| `VITE_API_BASE_URL` | *(empty — same origin)* | Backend base URL at build time. Trailing slashes and a pasted full `/api/v1` path are normalized away. |
| `window.__AQARIQ_API_BASE_URL__` (in `public/config.js`) | *(empty — falls through to the build-time value)* | Backend base URL at runtime; overrides the build-time value. |

The dev proxy in `vite.config.ts` forwards `/api` to `http://localhost:8000`,
so the browser talks to one origin — **SSE streaming included**. In production
the SSE stream must come straight from the backend origin; set one of the two
above (e.g. `VITE_API_BASE_URL=https://your-api.onrender.com`, or edit
`dist/config.js` after a build) and add the frontend origin to the backend's
`CORS_ORIGINS`.

### Mock backend for UI work

A stdlib-only mock of the whole API surface (read endpoints + SSE chat
protocol) lives at `scripts/mock_backend.py`. Run it on port 8000 and the
frontend works with no database, no LLM keys, no Redis — the chat is
keyword-scripted (property search, trend chart, comparison charts, report
questionnaire) and every listing image is a generated SVG placeholder:

```bash
python3 scripts/mock_backend.py   # → http://127.0.0.1:8000
# with real photos instead of SVG placeholders:
python3 scripts/mock_backend.py --images /path/to/photos
```

---

## Project layout

```text
scripts/
└── mock_backend.py      # stdlib-only mock of the entire API surface (above)

src/
├── api/
│   ├── client.ts        # typed fetch client + query builder (X-Device-ID identity)
│   └── stream.ts        # POST + SSE reader for chat turns (session→tool→block→done)
├── components/
│   ├── AppShell.tsx     # nav + footer chrome
│   ├── FilterControls.tsx  # every search knob (shared desktop panel / mobile sheet)
│   ├── MapView.tsx      # Leaflet map, themed dot markers, compound polygon overlays
│   ├── PropertyCard.tsx # the card used by rows view
│   ├── PropertyDrawer.tsx  # detail drawer: gallery, facts, broker listings, financials
│   ├── chat-blocks.tsx  # chat widgets: vertical carousel, Chart.js, survey, report
│   ├── Markdown.tsx     # small safe markdown renderer (chat text + reports)
│   ├── icons.tsx        # inline SVG icon set (no icon dependency)
│   └── ui.tsx           # spinner, skeleton, badge, theme toggle
├── pages/
│   ├── EgyptBackdrop.tsx # fixed Egypt outline + themed Nile, scroll-driven spark
│   ├── CompoundLeaderboard.tsx # market leaderboard horizontal bar chart
│   ├── LandingPage.tsx
│   ├── BrowsePage.tsx   # map/rows views, toolbar, pagination, sheets
│   ├── browse-state.ts  # filters ↔ URL sync, debounced search hooks, meta/tree caches
│   └── ChatPage.tsx     # sessions sidebar, transcript, tool trace, composer, quota
├── lib/format.ts        # money (exact-string → display), vocab labels, misc
├── theme.ts             # dark-first theme manager (system aware)
├── types/api.ts         # wire types mirroring src/api/schemas.py + blocks.py
└── index.css            # Tailwind v4 theme tokens + component classes
```

---

## Design decisions

### Money is a string, end to end
The backend serializes EGP amounts as exact strings (`"5400000"`) because
float64 loses digits past ~15 significant figures. The frontend keeps them as
strings and formats for display (`lib/format.ts`: `5.4M`, `1,234,500/m²`).

### The URL is the filter state
Every filter knob lives in the query string (`?property_type=villa&price_max=…`),
so any view is deep-linkable. The chat carousel's "See all N results" link is
just a URL into `/browse` — no shared state, no context plumbing.

### Map honesty
`GET /properties/map` only returns properties **with coordinates** (the ETL
backfills compound centroids for coordinate-less units), and its `total` counts
located matches only. The toolbar shows that total — never the unfiltered
count — so the badge never lies about what's on screen.

### Charts render client-side
The chart tool emits Chart.js v4 configs as JSON. `ChartWidget` adapts them
(theme colors, fonts) and mounts them via react-chartjs-2 — the server never
rasterizes, matching the backend's architecture decision.

### SSE over fetch, not EventSource
Chat turns are POSTs with `text/event-stream` responses; `EventSource` is
GET-only, so `api/stream.ts` reads the stream manually, parses the frame
protocol (`event:`/`data:` lines, `: heartbeat` comments), and dispatches to
callbacks. Live `block` events render the moment each tool finishes; the
`done` envelope replaces them in canonical order (text first) — exactly the
backend's contract.

### Per-user identity without accounts
The client generates a UUID once (`localStorage`) and sends it as
`X-Device-ID`. The backend hashes it (HMAC) for rate-limit identity: quota
fairness without PII or sign-ups.

### Quota-honest UI
`GET /chat/quota` is a free read; the chat page polls it, renders the daily
budget bars, and disables the send button when messages are exhausted —
instead of letting requests fail with 429s.

### Graceful degradation everywhere
- Backend asleep → landing stats show `—`, filters fall back to built-in
  vocabularies, the location picker falls back to free-text search.
- Portal image hot-links break → cards keep the type emoji placeholder.
- Redis/DB errors → the uniform error envelope renders inline with a retry.

---

## Notes for integration

- The **`view` query param** (`map` default · `rows`) is UI state kept in the
  URL so links stay stable.
- **Compound boundary polygons**: when a single compound is selected the map
  can draw its polygon (`GET /locations/{id}/boundary`). The hook expects the
  location id; wire it from your compound picker when integrating (the mock
  does not serve real polygons).
- **Build**: `npm run build` → `dist/` (deploy to Vercel/Netlify/any static
  host; point at the backend via `VITE_API_BASE_URL` at build time or by
  editing `dist/config.js` afterwards). `tsc -b` gates the build.
- The bundle is ~240 KB gzipped (Leaflet + Chart.js). If it matters later,
  code-split the two pages with `React.lazy`.

## Scripts

```bash
npm run dev       # dev server :3000 (proxies /api → :8000)
npm run build     # tsc + vite build → dist/
npm run preview   # serve the production build locally
npm run lint      # oxlint
```
