/**
 * Landing page — application info, features, demo warnings, and the
 * phased tech roadmap, all floating as frosted panels over the Egypt
 * backdrop (outline + themed Nile + the scroll-driven shining point —
 * see components/EgyptBackdrop.tsx).
 *
 * Pulls live numbers where the API is up (platform coverage, market
 * leaderboard) and degrades to static copy when it isn't — a portfolio
 * demo must look right even with a sleeping free-tier backend.
 */
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { fetchMarketSummary, fetchMeta } from "../api/client";
import type { MarketSummaryResponse, MetaResponse } from "../types/api";
import { formatMonth, vocabLabel } from "../lib/format";
import {
  IconAlert,
  IconChart,
  IconChat,
  IconCpu,
  IconDatabase,
  IconGlobe,
  IconLayers,
  IconMap,
  IconSearch,
  IconShield,
  IconSparkles,
} from "../components/icons";
import { Badge, Skeleton } from "../components/ui";
import { EgyptBackdrop } from "../components/EgyptBackdrop";
import { CompoundLeaderboard } from "../components/CompoundLeaderboard";

const FEATURES = [
  {
    icon: IconMap,
    title: "Map-first browsing",
    body: "Every property plotted on an interactive map at its exact coordinates — or its compound's outline when a listing has none. Faceted filtering with live counts across 43 search parameters.",
  },
  {
    icon: IconChat,
    title: "AI chat analyst",
    body: "Ask in plain Arabic or English. A routing model classifies intent, LangGraph orchestrates the tools, and answers stream back over SSE — properties, charts, surveys, and reports included.",
  },
  {
    icon: IconChart,
    title: "Charts, not screenshots",
    body: "The analyst answers chart questions with Chart.js configurations rendered natively in your browser — interactive, theme-aware, and cheap to serve.",
  },
  {
    icon: IconLayers,
    title: "Deduplicated units",
    body: "The same unit listed by five brokers is one property. Entity resolution fuses listings per compound, type, size, and price, keeping every broker ad one click away.",
  },
  {
    icon: IconSearch,
    title: "Arabic that matches",
    body: "Search normalizes Arabic-Indic digits, diacritics, and word numerals — \"شقة ١٠ مليون\" finds the ten-million apartments. Full-text and semantic search fused with RRF.",
  },
  {
    icon: IconShield,
    title: "Fair-use quotas",
    body: "Per-user rate limits keep the free LLM budget alive for everyone. The UI reads your remaining quota and disables send honestly — no silent failures.",
  },
];

/** The build roadmap (docs/Project-Description.md §9): phases completed
 * by the project, each with the tech it introduced — in build order. */
const PHASES = [
  {
    icon: IconDatabase,
    phase: "Phase 0",
    title: "Foundations",
    when: "Week 1",
    body: "Monorepo skeleton with CI gates (ruff · mypy · pytest), then Alembic 0001–0002: core tables plus the Postgres extension set everything else leans on — PostGIS geometry, pgvector embeddings, pg_trgm fuzzy matching, on Neon's free tier.",
    tech: ["PostgreSQL 18 · Neon", "PostGIS", "pgvector", "pg_trgm", "Alembic", "GitHub Actions · CI"],
  },
  {
    icon: IconLayers,
    phase: "Phase 1",
    title: "Data in",
    when: "Weeks 2–3",
    body: "Nawy and PropertyFinder Scrapy spiders (Playwright fingerprints, polite throttling, content-hash skipping) feeding the 5-stage ETL: Pydantic contracts, Arabic normalization (Arabic-Indic digits, diacritics, word numerals), then entity resolution fusing broker ads into deduplicated units. Cloud-runner IPs are portal-blocked, so the pipeline pivoted to a one-time local crawl plus an idempotent seed — no live re-crawl.",
    tech: ["Scrapy · Playwright", "Pydantic v2", "Arabic normalizer", "Entity resolution", "Idempotent seed + live-verify CI"],
  },
  {
    icon: IconGlobe,
    phase: "Phase 2",
    title: "Read path",
    when: "Week 4",
    body: "The properties search API — facets, geo, price stats — with market_stats precomputed per compound × type × month and warmed into Redis, plus this React SPA shell served from a free CDN tier.",
    tech: ["FastAPI", "SQLAlchemy", "Upstash Redis", "React 19 · Vite · Tailwind v4", "Leaflet"],
  },
  {
    icon: IconCpu,
    phase: "Phase 3",
    title: "Agent core",
    when: "Weeks 5–6",
    body: "The centerpiece: Jev classifies intent with calibrated probabilities, LangGraph routes to the tools (db_search, stats_search, chart_gen, survey_gen, report_gen, semantic_search), and answers stream over SSE as versioned block envelopes. Per-IP Redis token buckets guard the free-tier LLM budget.",
    tech: ["vLLM-SR d3-ultra (Jev)", "LangGraph", "SSE envelope", "Chart.js configs", "Rate limiting"],
  },
  {
    icon: IconSparkles,
    phase: "Phase 4",
    title: "LLM ETL",
    when: "Week 7",
    body: "Groq's gpt-oss-120b parses free-text broker descriptions in batches against strict JSON schemas (finishing, delivery, amenities the dropdowns never had), and Gemini embeddings — Matryoshka-truncated to 768 dims, stored as halfvec — hybrid-fuse with full-text search via reciprocal rank fusion.",
    tech: ["Groq gpt-oss-120b", "gemini-embedding-2", "halfvec(768)", "RRF hybrid search"],
  },
  {
    icon: IconMap,
    phase: "Phase 5",
    title: "Polish — this UI",
    when: "Week 8+ · in progress",
    body: "The second half of the story: map-first browsing with compound outlines on the map, the streaming chat widgets — charts, surveys, reports — quota-honest UX, and this landing page over Egypt's map. Next: PDF market reports with Arabic RTL shaping.",
    tech: ["React 19", "react-leaflet 5", "Chart.js", "WeasyPrint (next)"],
  },
];

export default function LandingPage() {
  const [meta, setMeta] = useState<MetaResponse | null>(null);
  const [summary, setSummary] = useState<MarketSummaryResponse | null>(null);
  const [metaError, setMetaError] = useState(false);

  useEffect(() => {
    let alive = true;
    fetchMeta()
      .then((m) => alive && setMeta(m))
      .catch(() => alive && setMetaError(true));
    // A generous limit: the leaderboard groups per-(compound × type) rows
    // client-side, so it needs the full snapshot to rank by count.
    fetchMarketSummary({ limit: 200 })
      .then((s) => alive && setSummary(s))
      .catch(() => {
        /* leaderboard is optional decoration */
      });
    return () => {
      alive = false;
    };
  }, []);

  const totalListings = meta?.platforms?.reduce((acc, p) => acc + p.listing_count, 0) ?? 0;

  return (
    <div className="relative mx-auto w-full max-w-7xl px-4">
      {/* Egypt's outline + the themed Nile stay fixed behind every
       * section; the shining point on the river tracks scroll progress */}
      <EgyptBackdrop />

      {/* ---------------------------------------------------------------- hero */}
      <section className="relative py-14 sm:py-20">
        <div
          aria-hidden
          className="pointer-events-none absolute -top-40 left-1/2 h-96 w-[42rem] -translate-x-1/2 rounded-full bg-accent/10 blur-3xl"
        />
        <div className="aq-glass relative p-6 sm:p-9">
          <Badge tone="accent" className="mb-5">
            <IconSparkles size={12} /> Demo · static dataset snapshot — not live listings
          </Badge>
          <h1 className="max-w-3xl text-4xl font-bold leading-tight tracking-tight sm:text-5xl">
            Egyptian real estate,{" "}
            <span className="text-accent">actually analyzed</span>
          </h1>
          <p className="mt-5 max-w-2xl text-base leading-relaxed text-muted sm:text-lg">
            AqarIQ aggregates listings from Egypt's major portals, deduplicates them
            into real units, and puts an AI analyst on top: ask for a comparison, a
            chart, or a full market report — in Arabic or English — and watch the
            tools run live.
          </p>
          <div className="mt-8 flex flex-wrap items-center gap-3">
            <Link to="/browse" className="btn-primary px-5 py-2.5 text-[15px]">
              <IconMap size={16} /> Browse the map
            </Link>
            <Link to="/chat" className="btn-soft px-5 py-2.5 text-[15px]">
              <IconChat size={16} /> Ask the analyst
            </Link>
          </div>

          {/* live platform coverage strip */}
          <div className="mt-10 grid grid-cols-2 gap-3 sm:grid-cols-4">
            {[
              { label: "Broker listings", value: totalListings ? totalListings.toLocaleString("en-US") : null },
              ...(meta?.platforms ?? []).map((p) => ({
                label: `${vocabLabel(p.platform)} listings`,
                value: p.listing_count ? p.listing_count.toLocaleString("en-US") : null,
              })),
              {
                label: "Property types",
                value: meta ? String(meta.vocabularies.property_type.length) : null,
              },
            ].map((stat, i) => (
              <div key={i} className="card bg-surface/60 px-4 py-3 backdrop-blur-sm">
                <p className="text-[11px] font-medium uppercase tracking-wide text-faint">
                  {stat.label}
                </p>
                {stat.value ? (
                  <p className="mt-1 text-xl font-semibold tabular-nums">{stat.value}</p>
                ) : metaError ? (
                  <p className="mt-1 text-xl font-semibold text-faint">—</p>
                ) : (
                  <Skeleton className="mt-2 h-6 w-16" />
                )}
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ------------------------------------------------------------ features */}
      <section className="py-8 sm:py-10">
        <div className="aq-glass p-6 sm:p-9">
          <h2 className="text-2xl font-semibold tracking-tight sm:text-3xl">
            What's inside
          </h2>
          <p className="mt-2 max-w-2xl text-muted">
            The backend is complete; this frontend is the second half of the story —
            the map, the filters, the streaming chat, and the widgets that render
            what the agent produces.
          </p>
          <div className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {FEATURES.map(({ icon: Icon, title, body }) => (
              <div
                key={title}
                className="card bg-surface/60 p-5 backdrop-blur-sm transition-colors hover:border-line-strong"
              >
                <span className="mb-3 grid h-10 w-10 place-items-center rounded-lg bg-accent-soft text-accent">
                  <Icon size={19} />
                </span>
                <h3 className="font-semibold">{title}</h3>
                <p className="mt-1.5 text-sm leading-relaxed text-muted">{body}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* --------------------------------------------------- market leaderboard */}
      {summary && summary.rows.length > 0 && (
        <section className="py-8 sm:py-10">
          <div className="aq-glass p-6 sm:p-9">
            <div className="flex items-end justify-between gap-4">
              <div>
                <h2 className="text-2xl font-semibold tracking-tight">
                  Avg EGP/m² by compound
                </h2>
                <p className="mt-1 text-sm text-muted">
                  Snapshot {formatMonth(summary.stat_month)} · ranked by where the
                  inventory is — compounds with the most properties first, then
                  their listing-weighted average price per m²
                </p>
              </div>
            </div>
            <div className="card mt-5 bg-surface/60 p-4 backdrop-blur-sm sm:p-5">
              <CompoundLeaderboard summary={summary} />
            </div>
            <p className="mt-3 text-xs text-faint">
              Averages are supply-weighted per compound across its property types,
              from the same precomputed market_stats snapshot the chat analyst reads.
            </p>
          </div>
        </section>
      )}

      {/* ------------------------------------------------------ demo disclaimer */}
      <section className="py-8 sm:py-10">
        <div className="aq-glass border-amber-500/30 bg-amber-500/[0.06] p-6 sm:p-8">
          <h3 className="flex items-center gap-2 font-semibold text-amber-500">
            <IconAlert size={17} /> Read this before you judge the numbers
          </h3>
          <ul className="mt-3 space-y-2 text-sm leading-relaxed text-muted">
            <li>
              <strong className="text-ink">Static snapshot.</strong> All data comes
              from a one-time local crawl (Nawy, PropertyFinder) executed in
              November 2026. Live scraping was deliberately deferred — cloud
              runner IPs are blocked by the portals — so the dataset is frozen.
            </li>
            <li>
              <strong className="text-ink">Demo budgets.</strong> The chat analyst
              runs on free-tier LLM quotas: 10 messages/hour, 20/day per user, 3
              reports/day. When budgets are spent the UI says so instead of
              pretending to think.
            </li>
            <li>
              <strong className="text-ink">Cold starts.</strong> The free-tier
              backend sleeps after 15 idle minutes; the first request after a
              pause can take ~30–60 s to wake up. Subsequent requests are fast.
            </li>
            <li>
              <strong className="text-ink">Portal images</strong> are hot-linked
              from their original URLs and may break or change over time.
            </li>
          </ul>
        </div>
      </section>

      {/* --------------------------------------------------- technology roadmap */}
      <section className="py-8 pb-20 sm:py-10">
        <div className="aq-glass p-6 sm:p-9">
          <h2 className="text-2xl font-semibold tracking-tight sm:text-3xl">
            The roadmap so far
          </h2>
          <p className="mt-2 max-w-2xl text-muted">
            The phases the project has been built in, and the tech each one
            introduced — foundations to data to the read path to the agent to
            this UI, deployed end-to-end on verified free tiers, no credit card
            anywhere.
          </p>

          <ol className="relative mt-8 space-y-5">
            {/* the timeline rail */}
            <span
              aria-hidden
              className="absolute bottom-3 left-[13px] top-3 w-px bg-line-strong/70"
            />
            {PHASES.map(({ icon: Icon, phase, title, when, body, tech }) => (
              <li key={phase} className="relative flex items-start gap-4">
                <span className="relative z-10 mt-1 grid h-7 w-7 shrink-0 place-items-center rounded-full border border-accent/40 bg-surface text-accent shadow">
                  <Icon size={13} />
                </span>
                <div className="card min-w-0 flex-1 bg-surface/60 p-4 backdrop-blur-sm sm:p-5">
                  <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
                    <h3 className="text-sm font-semibold">
                      {phase} · {title}
                    </h3>
                    <span className="text-[11px] uppercase tracking-wide text-faint">{when}</span>
                  </div>
                  <p className="mt-1.5 text-sm leading-relaxed text-muted">{body}</p>
                  <div className="mt-3 flex flex-wrap gap-1.5">
                    {tech.map((t) => (
                      <span key={t} className="chip">
                        {t}
                      </span>
                    ))}
                  </div>
                </div>
              </li>
            ))}
          </ol>

          {/* architecture summary strip */}
          <div className="card mt-6 bg-surface/60 p-5 backdrop-blur-sm">
            <h3 className="text-sm font-semibold">One turn of the chat analyst</h3>
            <ol className="mt-3 flex flex-col gap-2 text-sm text-muted sm:flex-row sm:items-center sm:gap-0">
              {[
                "Message",
                "Guardrails",
                "Intent (Jev)",
                "LangGraph tools",
                "SSE blocks",
                "Answer + artifacts",
              ].map((step, i, arr) => (
                <li key={step} className="flex items-center">
                  <span className="rounded-lg border border-line bg-surface-2 px-2.5 py-1 text-xs font-medium text-ink">
                    {step}
                  </span>
                  {i < arr.length - 1 && (
                    <span className="mx-2 text-faint" aria-hidden>
                      →
                    </span>
                  )}
                </li>
              ))}
            </ol>
            <p className="mt-3 text-xs leading-relaxed text-faint">
              Tools stream their status live (search, stats, chart, survey, report);
              each artifact renders the moment it is ready — the final{" "}
              <code className="rounded bg-surface-2 px-1">done</code> event carries the
              authoritative envelope. Per-user quotas are enforced server-side and
              surfaced here in the UI.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
