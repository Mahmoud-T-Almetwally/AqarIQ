/**
 * The market leaderboard — "Avg EGP/m² by compound", re-ranked by where
 * the inventory actually is: compounds ordered by property count (the
 * snapshot's listing counts summed across property types), then the
 * listing-weighted average EGP/m² for each, drawn as a horizontal bar
 * chart — long compound names stay readable and the ranking reads
 * top-down. Theme-aware: colors resolve from the design tokens and the
 * chart remounts when the mode flips.
 */
import { useMemo } from "react";
import {
  BarElement,
  CategoryScale,
  Chart as ChartJS,
  LinearScale,
  Tooltip as ChartTooltip,
  type ChartOptions,
} from "chart.js";
import { Bar } from "react-chartjs-2";
import type { MarketSummaryResponse } from "../types/api";
import { formatMoneyFull } from "../lib/format";
import { useResolvedTheme } from "../theme";

ChartJS.register(CategoryScale, LinearScale, BarElement, ChartTooltip);

/** A design token resolved to a concrete color (canvas cannot consume
 * CSS var() references). */
function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

interface LeaderRow {
  name: string;
  /** Listing-weighted average EGP/m² across the compound's types. */
  avg: number;
  /** Total listings in the snapshot — the ranking key. */
  count: number;
}

/** Group the per-(location × type) summary rows by compound, sum the
 * listing counts, weigh the averages by count, and rank by count. */
function buildRows(summary: MarketSummaryResponse, top = 10): LeaderRow[] {
  const groups = new Map<string, { weighted: number; count: number }>();
  for (const row of summary.rows) {
    const name = row.location.compound ?? row.location.city ?? row.location.governorate;
    if (!name) continue;
    const avg = Number(row.avg_price_per_m2);
    const count = row.listing_count;
    if (!Number.isFinite(avg) || count <= 0) continue;
    const g = groups.get(name) ?? { weighted: 0, count: 0 };
    g.weighted += avg * count;
    g.count += count;
    groups.set(name, g);
  }
  return [...groups.entries()]
    .map(([name, g]) => ({ name, avg: g.weighted / g.count, count: g.count }))
    .sort((a, b) => b.count - a.count)
    .slice(0, top);
}

export function CompoundLeaderboard({
  summary,
  height = 360,
}: {
  summary: MarketSummaryResponse;
  height?: number;
}) {
  const theme = useResolvedTheme();
  const rows = useMemo(() => buildRows(summary), [summary]);

  // Resolved on render (cheap token reads, fresh after every theme flip).
  const colors = {
    accent: cssVar("--accent"),
    grid: cssVar("--line"),
    tick: cssVar("--text-faint"),
    tooltipBg: cssVar("--surface"),
    tooltipText: cssVar("--text"),
    border: cssVar("--line-strong"),
  };

  const data = {
    labels: rows.map((r) => r.name),
    datasets: [
      {
        data: rows.map((r) => r.avg),
        backgroundColor: colors.accent,
        borderRadius: 5,
        maxBarThickness: 16,
      },
    ],
  };

  const options: ChartOptions<"bar"> = {
    indexAxis: "y",
    responsive: true,
    maintainAspectRatio: false,
    animation: { duration: 250 },
    plugins: {
      legend: { display: false },
      tooltip: {
        backgroundColor: colors.tooltipBg,
        titleColor: colors.tooltipText,
        bodyColor: colors.tooltipText,
        borderColor: colors.border,
        borderWidth: 1,
        padding: 10,
        callbacks: {
          label: (ctx) => {
            const r = rows[ctx.dataIndex];
            if (!r) return "";
            return [
              `Avg ${formatMoneyFull(String(Math.round(r.avg)))} EGP/m²`,
              `${r.count.toLocaleString()} listings in the snapshot`,
            ];
          },
        },
      },
    },
    scales: {
      x: {
        grid: { color: colors.grid },
        border: { display: false },
        ticks: {
          color: colors.tick,
          callback: (v) => (Number(v) >= 1000 ? `${Number(v) / 1000}K` : String(v)),
        },
        title: { display: true, text: "Avg EGP/m²", color: colors.tick, font: { size: 11 } },
      },
      y: {
        grid: { display: false },
        border: { display: false },
        ticks: { color: colors.tick },
      },
    },
  };

  if (rows.length === 0) return null;

  return (
    <div className="relative w-full" style={{ height }}>
      {/* keyed by theme so a mode flip re-resolves the canvas colors */}
      <Bar key={theme} data={data} options={options} />
    </div>
  );
}
