/**
 * Chat block renderers — the widgets of the chat page.
 *
 *  - PropertiesBlock → vertical carousel (scroll-snap, one card prominent)
 *  - ChartBlock      → Chart.js v4 config rendered natively (react-chartjs-2)
 *  - SurveyBlock     → interactive form; answers POST back to resume the graph
 *  - ReportBlock     → collapsible markdown + download widget
 */
import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  BarElement,
  Title,
  Tooltip,
  Legend,
  Filler,
  ArcElement,
  type ChartOptions,
} from "chart.js";
import { Bar, Line, Pie, Doughnut } from "react-chartjs-2";
import type {
  ChartBlock,
  PropertiesBlock,
  ReportBlock,
  SurveyBlock,
  SurveyQuestion,
} from "../types/api";
import {
  bedBath,
  formatM2,
  formatMoneyShort,
  formatPerM2,
  queryObjectToSearch,
  vocabLabel,
} from "../lib/format";
import { IconChart, IconChevronDown, IconChevronUp, IconDownload, IconFileText, IconLayers } from "./icons";
import { Markdown } from "./Markdown";
import { reportDownloadUrl } from "../api/client";

ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  BarElement,
  ArcElement,
  Title,
  Tooltip,
  Legend,
  Filler,
);

// ---------------------------------------------------------------------------
// Properties carousel (vertical)
// ---------------------------------------------------------------------------

export function PropertiesCarousel({
  block,
  onOpenProperty,
}: {
  block: PropertiesBlock;
  onOpenProperty: (id: number) => void;
}) {
  const seeAllUrl = useMemo(
    () =>
      Object.keys(block.query ?? {}).length > 0
        ? `/browse?${queryObjectToSearch(block.query as Record<string, unknown>)}`
        : "/browse",
    [block.query],
  );

  if (block.items.length === 0) {
    return (
      <div className="card p-4 text-sm text-muted">
        No properties matched this search.
      </div>
    );
  }

  return (
    <div className="card overflow-hidden">
      <div className="flex items-center justify-between gap-2 border-b border-line px-4 py-2.5">
        <h3 className="flex items-center gap-1.5 text-sm font-semibold">
          <IconLayers size={14} className="text-accent" />
          {block.title ?? "Matching properties"}
        </h3>
        <span className="text-xs tabular-nums text-faint">
          {block.items.length} of {block.total.toLocaleString()}
        </span>
      </div>

      {/* vertical carousel: snap rows, max height with internal scroll */}
      <div className="scroll-thin max-h-96 snap-y snap-mandatory overflow-y-auto overscroll-contain">
        {block.items.map((card) => (
          <button
            key={card.id}
            type="button"
            onClick={() => onOpenProperty(card.id)}
            className="flex w-full snap-start items-center gap-3 border-b border-line px-3 py-2.5 text-left transition-colors last:border-0 hover:bg-surface-2"
          >
            <div className="relative h-16 w-20 shrink-0 overflow-hidden rounded-lg bg-surface-2">
              {card.image_urls?.[0] ? (
                <img
                  src={card.image_urls[0]}
                  alt=""
                  loading="lazy"
                  referrerPolicy="no-referrer"
                  className="h-full w-full object-cover"
                  onError={(e) => ((e.target as HTMLImageElement).style.display = "none")}
                />
              ) : (
                <span className="grid h-full w-full place-items-center text-lg opacity-40">🏠</span>
              )}
            </div>
            <div className="min-w-0 flex-1">
              <div className="flex items-baseline justify-between gap-2">
                <span className="truncate text-[13px] font-medium">
                  {card.compound ?? card.city ?? card.governorate ?? "—"}
                </span>
                {card.price_egp && (
                  <span className="shrink-0 text-sm font-bold tabular-nums text-accent">
                    {formatMoneyShort(card.price_egp)}
                  </span>
                )}
              </div>
              <p className="mt-0.5 line-clamp-1 text-xs text-muted">
                {card.title ?? vocabLabel(card.property_type)}
              </p>
              <p className="mt-1 flex flex-wrap gap-x-2 text-[11px] text-faint">
                <span>{bedBath(card.bedrooms, card.bathrooms)}</span>
                {card.size_m2 && <span>{formatM2(card.size_m2)}</span>}
                {card.price_per_m2 && <span>{formatPerM2(card.price_per_m2)}</span>}
              </p>
            </div>
          </button>
        ))}
      </div>

      <div className="border-t border-line px-4 py-2.5">
        <Link to={seeAllUrl} className="btn-soft w-full text-xs">
          See all {block.total.toLocaleString()} results in Browse
        </Link>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Chart renderer
// ---------------------------------------------------------------------------

/** Adapt the backend's Chart.js config: dark-mode colors + font. */
function themedConfig(config: Record<string, unknown>): Record<string, unknown> {
  const deep = structuredClone(config) as {
    options?: ChartOptions & { scales?: Record<string, Record<string, unknown>> };
    data?: { datasets?: Record<string, unknown>[] };
  };
  const css = getComputedStyle(document.documentElement);
  const text = css.getPropertyValue("--text-muted").trim() || "#9aa8a4";
  const line = css.getPropertyValue("--line").trim() || "#243030";
  const grid = line + "88";

  const options = (deep.options ??= {}) as Record<string, unknown>;
  // Chart.js v4 default font
  (options as { plugins?: Record<string, unknown> }).plugins ??= {};
  ChartJS.defaults.color = text;
  ChartJS.defaults.borderColor = grid;
  ChartJS.defaults.font.family =
    css.getPropertyValue("--font-sans").trim() || "system-ui, sans-serif";

  if (options.scales && typeof options.scales === "object") {
    for (const axis of Object.values(options.scales as Record<string, Record<string, unknown>>)) {
      axis.ticks ??= {};
      (axis.ticks as Record<string, unknown>).color = text;
      axis.grid ??= {};
      (axis.grid as Record<string, unknown>).color = grid;
    }
  }
  return deep as unknown as Record<string, unknown>;
}

export function ChartWidget({ block }: { block: ChartBlock }) {
  const cfg = useMemo(() => themedConfig(block.config), [block.config]);
  const type = (block.config.type as string) ?? "bar";

  const props = { data: cfg.data as never, options: cfg.options as never };
  let chart: React.ReactNode;
  switch (type) {
    case "line":
      chart = <Line {...props} />;
      break;
    case "pie":
      chart = <Pie {...props} />;
      break;
    case "doughnut":
      chart = <Doughnut {...props} />;
      break;
    default:
      chart = <Bar {...props} />;
  }

  return (
    <div className="card overflow-hidden">
      <div className="flex items-center gap-1.5 border-b border-line px-4 py-2.5">
        <IconChart size={14} className="text-accent" />
        <h3 className="text-sm font-semibold">{block.title ?? "Chart"}</h3>
      </div>
      <div className="h-72 p-3 sm:h-80">
        {/* key forces a remount when the theme flips so colors refresh */}
        <ThemeKey>{chart}</ThemeKey>
      </div>
    </div>
  );
}

function ThemeKey({ children }: { children: React.ReactNode }) {
  const [isDark, setIsDark] = useState(() => document.documentElement.classList.contains("dark"));
  useMemo(() => {
    const obs = new MutationObserver(() =>
      setIsDark(document.documentElement.classList.contains("dark")),
    );
    obs.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
    return () => obs.disconnect();
  }, []);
  return (
    <div key={isDark ? "d" : "l"} className="h-full w-full">
      {children}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Survey form
// ---------------------------------------------------------------------------

export function SurveyForm({
  block,
  onSubmit,
  submitting,
}: {
  block: SurveyBlock;
  onSubmit: (answers: Record<string, unknown>) => void;
  submitting: boolean;
}) {
  const [answers, setAnswers] = useState<Record<string, unknown>>({});

  const set = (key: string, value: unknown) => setAnswers((a) => ({ ...a, [key]: value }));

  const answered = block.questions.filter((q) => {
    if (q.optional) return true;
    const v = answers[q.key];
    return v !== undefined && v !== "" && !(Array.isArray(v) && v.length === 0);
  }).length;

  return (
    <div className="card overflow-hidden">
      <div className="border-b border-line bg-accent-soft px-4 py-3">
        <h3 className="text-sm font-semibold text-accent">{block.prompt}</h3>
        <p className="mt-0.5 text-xs text-muted">
          A few quick questions so the search lands on target.
        </p>
      </div>

      <div className="space-y-5 p-4">
        {block.questions.map((q) => (
          <QuestionInput key={q.key} q={q} value={answers[q.key]} onChange={(v) => set(q.key, v)} />
        ))}
      </div>

      <div className="flex items-center justify-between gap-3 border-t border-line px-4 py-3">
        <span className="text-xs text-faint">
          {answered}/{block.questions.length} answered
        </span>
        <button
          type="button"
          className="btn-primary text-xs"
          disabled={submitting || answered < block.questions.length}
          onClick={() => onSubmit(answers)}
        >
          {submitting ? "Searching…" : "Apply answers"}
        </button>
      </div>
    </div>
  );
}

function QuestionInput({
  q,
  value,
  onChange,
}: {
  q: SurveyQuestion;
  value: unknown;
  onChange: (v: unknown) => void;
}) {
  const numValue = typeof value === "number" ? value : (q.max_value ?? 0);
  const sliderDisplay = (v: unknown, unit: string | null) => {
    const money = formatMoneyShort(String(v));
    if (unit === "EGP") return `${money} EGP`;
    if (unit) return `${money} ${unit}`;
    return money;
  };
  switch (q.kind) {
    case "slider":
      return (
        <div>
          <div className="mb-1.5 flex items-baseline justify-between">
            <label className="text-sm font-medium">{q.label}</label>
            <span className="text-sm font-semibold tabular-nums text-accent">
              {value !== undefined ? sliderDisplay(value, q.unit) : "—"}
            </span>
          </div>
          <input
            type="range"
            min={q.min_value ?? 0}
            max={q.max_value ?? 100}
            step={q.step ?? 1}
            value={numValue}
            onChange={(e) => onChange(Number(e.target.value))}
            className="w-full"
            aria-label={q.label}
          />
          <div className="mt-0.5 flex justify-between text-[11px] text-faint tabular-nums">
            <span>{q.min_value !== null ? formatMoneyShort(String(q.min_value)) : ""}</span>
            <span>{q.max_value !== null ? formatMoneyShort(String(q.max_value)) : ""}</span>
          </div>
        </div>
      );
    case "select":
      return (
        <div>
          <label className="label">{q.label}</label>
          <div className="flex flex-wrap gap-1.5">
            {q.options.map((opt) => {
              const selected = value === opt;
              return (
                <button
                  key={opt}
                  type="button"
                  className={`chip cursor-pointer ${selected ? "chip-active" : "hover:border-line-strong"}`}
                  onClick={() => onChange(selected ? undefined : opt)}
                >
                  {vocabLabel(opt)}
                </button>
              );
            })}
          </div>
        </div>
      );
    case "boolean":
      return (
        <div>
          <label className="label">{q.label}</label>
          <div className="inline-flex rounded-lg border border-line bg-surface-2 p-0.5">
            {[true, false].map((b) => (
              <button
                key={String(b)}
                type="button"
                className={`rounded-md px-3 py-1 text-xs font-medium transition-colors ${
                  value === b ? "bg-accent text-accent-contrast" : "text-muted hover:text-ink"
                }`}
                onClick={() => onChange(value === b ? undefined : b)}
              >
                {b ? "Yes" : "No"}
              </button>
            ))}
          </div>
        </div>
      );
    default:
      return null;
  }
}

// ---------------------------------------------------------------------------
// Report widget
// ---------------------------------------------------------------------------

export function ReportWidget({ block }: { block: ReportBlock }) {
  const [open, setOpen] = useState(false);
  const hasDownload = Boolean(block.report_id);

  return (
    <div className="card overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line px-4 py-3">
        <h3 className="flex items-center gap-1.5 text-sm font-semibold">
          <IconFileText size={14} className="text-accent" />
          {block.title ?? "Market report"}
        </h3>
        <div className="flex items-center gap-2">
          {hasDownload && (
            <a
              href={reportDownloadUrl(block.report_id!, "md")}
              className="btn-soft text-xs"
              download
            >
              <IconDownload size={13} /> Download .md
            </a>
          )}
          <button
            type="button"
            className="btn-ghost text-xs"
            onClick={() => setOpen((o) => !o)}
            aria-expanded={open}
          >
            {open ? <IconChevronUp size={13} /> : <IconChevronDown size={13} />}
            {open ? "Collapse" : "Expand"}
          </button>
        </div>
      </div>

      <div className={`${open ? "" : "max-h-40 overflow-hidden"}`}>
        <div className={`p-4 ${open ? "" : "relative"}`}>
          <Markdown md={block.md} className="text-sm" />
          {!open && (
            <div className="pointer-events-none absolute inset-x-0 bottom-0 h-20 bg-gradient-to-t from-[var(--surface)] to-transparent" />
          )}
        </div>
      </div>

      {!open && (
        <button
          type="button"
          className="w-full border-t border-line py-2 text-xs font-medium text-accent hover:bg-surface-2"
          onClick={() => setOpen(true)}
        >
          Read full report
        </button>
      )}
    </div>
  );
}
