/**
 * Landing page — application info, features, demo warnings, technology.
 *
 * Pulls live numbers where the API is up (platform coverage, market
 * snapshot leaderboard) and degrades to static copy when it isn't —
 * a portfolio demo must look right even with a sleeping free-tier
 * backend.
 */
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  fetchMarketSummary,
  fetchMeta,
} from "../api/client";
import type { MarketSummaryResponse, MetaResponse } from "../types/api";
import { formatMoneyFull, formatMonth, vocabLabel } from "../lib/format";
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

const FEATURES = [
  {
    icon: IconMap,
    title: "Map-first browsing",
    body: "Every property plotted on an interactive map at its exact coordinates — or its compound's centroid when a listing has none. Faceted filtering with live counts across 43 search parameters.",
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

const STACK = [
  { icon: IconCpu, name: "FastAPI + LangGraph", note: "agent orchestration & read API" },
  { icon: IconDatabase, name: "Postgres 18 · PostGIS · pgvector", note: "relational + geo + vector in one engine" },
  { icon: IconGlobe, name: "React 19 · Vite · Tailwind v4", note: "this frontend — SPA, dark-first" },
  { icon: IconLayers, name: "Neon · Upstash · Render", note: "100% free-tier, no credit card" },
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
    fetchMarketSummary({ limit: 8 })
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
    <div className="mx-auto w-full max-w-7xl px-4">
      {/* ---------------------------------------------------------------- hero */}
      <section className="relative overflow-hidden py-16 sm:py-24">
        <div
          aria-hidden
          className="pointer-events-none absolute -top-40 left-1/2 h-96 w-[42rem] -translate-x-1/2 rounded-full bg-accent/10 blur-3xl"
        />
        <div className="relative">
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
          <div className="mt-12 grid grid-cols-2 gap-3 sm:grid-cols-4">
            {[
              { label: "Broker listings", value: totalListings ? formatMonthless(totalListings) : null },
              ...(meta?.platforms ?? []).map((p) => ({
                label: `${vocabLabel(p.platform)} listings`,
                value: p.listing_count ? formatMonthless(p.listing_count) : null,
              })),
              {
                label: "Property types",
                value: meta ? String(meta.vocabularies.property_type.length) : null,
              },
            ].map((stat, i) => (
              <div key={i} className="card px-4 py-3">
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
      <section className="py-12 sm:py-16">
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
            <div key={title} className="card p-5 transition-colors hover:border-line-strong">
              <span className="mb-3 grid h-10 w-10 place-items-center rounded-lg bg-accent-soft text-accent">
                <Icon size={19} />
              </span>
              <h3 className="font-semibold">{title}</h3>
              <p className="mt-1.5 text-sm leading-relaxed text-muted">{body}</p>
            </div>
          ))}
        </div>
      </section>

      {/* --------------------------------------------------- market leaderboard */}
      {summary && summary.rows.length > 0 && (
        <section className="py-8">
          <div className="flex items-end justify-between gap-4">
            <div>
              <h2 className="text-2xl font-semibold tracking-tight">
                Avg EGP/m² by compound
              </h2>
              <p className="mt-1 text-sm text-muted">
                Latest snapshot {formatMonth(summary.stat_month)} · ranked by average
                price per square meter
              </p>
            </div>
          </div>
          <div className="card mt-5 overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-line bg-surface-2 text-left text-xs uppercase tracking-wide text-muted">
                    <th className="px-4 py-2.5 font-medium">#</th>
                    <th className="px-4 py-2.5 font-medium">Location</th>
                    <th className="px-4 py-2.5 font-medium">Type</th>
                    <th className="px-4 py-2.5 text-right font-medium">Avg EGP/m²</th>
                    <th className="hidden px-4 py-2.5 text-right font-medium sm:table-cell">
                      Range
                    </th>
                    <th className="px-4 py-2.5 text-right font-medium">Listings</th>
                  </tr>
                </thead>
                <tbody>
                  {summary.rows.slice(0, 8).map((row, i) => (
                    <tr key={i} className="border-b border-line last:border-0 hover:bg-surface-2/60">
                      <td className="px-4 py-2.5 tabular-nums text-faint">{i + 1}</td>
                      <td className="px-4 py-2.5 font-medium">
                        {row.location.compound ?? row.location.city ?? row.location.governorate}
                      </td>
                      <td className="px-4 py-2.5 text-muted">
                        {row.property_type ? vocabLabel(row.property_type) : "—"}
                      </td>
                      <td className="px-4 py-2.5 text-right font-semibold tabular-nums text-accent">
                        {formatMoneyFull(row.avg_price_per_m2)}
                      </td>
                      <td className="hidden px-4 py-2.5 text-right tabular-nums text-muted sm:table-cell">
                        {formatMoneyFull(row.min_price_per_m2)} – {formatMoneyFull(row.max_price_per_m2)}
                      </td>
                      <td className="px-4 py-2.5 text-right tabular-nums text-muted">
                        {row.listing_count}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
          <p className="mt-2 text-xs text-faint">
            Min–max per m² from the same snapshot; averages are supply-weighted per
            compound × type. Precomputed nightly into market_stats.
          </p>
        </section>
      )}

      {/* ------------------------------------------------------ demo disclaimer */}
      <section className="py-8">
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/[0.07] p-5">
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

      {/* ----------------------------------------------------------- technology */}
      <section className="py-12 pb-16">
        <h2 className="text-2xl font-semibold tracking-tight sm:text-3xl">
          Technology
        </h2>
        <p className="mt-2 max-w-2xl text-muted">
          A monorepo with a Python backend (FastAPI, LangGraph, Postgres 18 with
          PostGIS + pgvector on Neon, Upstash Redis cache) and this React SPA —
          deployed entirely on verified free tiers, no credit card anywhere.
        </p>
        <div className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {STACK.map(({ icon: Icon, name, note }) => (
            <div key={name} className="card p-5">
              <Icon size={20} className="text-accent" />
              <h3 className="mt-3 text-sm font-semibold">{name}</h3>
              <p className="mt-1 text-xs leading-relaxed text-muted">{note}</p>
            </div>
          ))}
        </div>

        {/* architecture summary strip */}
        <div className="card mt-6 p-5">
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
      </section>
    </div>
  );
}

function formatMonthless(n: number): string {
  return n.toLocaleString("en-US");
}
