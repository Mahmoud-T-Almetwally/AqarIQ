/**
 * ChartWidget — the Chart.js renderer for chart blocks.
 *
 * Lives in its own module (not chat-blocks.tsx) because two surfaces
 * render charts: standalone chart blocks in the chat transcript, and
 * the ```chart fences a report's markdown embeds (Markdown.tsx).
 */
import { useMemo, useState } from "react";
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
import type { ChartBlock } from "../types/api";
import { IconChart } from "./icons";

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
