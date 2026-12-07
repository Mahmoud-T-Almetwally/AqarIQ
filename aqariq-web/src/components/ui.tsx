/** Small shared UI atoms: spinner, skeleton, pill badge, theme toggle. */
import { useEffect, useState } from "react";
import { IconMoon, IconSun } from "./icons";
import { setTheme, resolveTheme, watchSystemTheme } from "../theme";

export function Spinner({ size = 16, className = "" }: { size?: number; className?: string }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      className={`animate-spin ${className}`}
      aria-label="Loading"
      role="status"
    >
      <circle cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" className="opacity-20" />
      <path d="M22 12a10 10 0 0 0-10-10" stroke="currentColor" strokeWidth="4" fill="none" strokeLinecap="round" />
    </svg>
  );
}

export function Skeleton({ className = "" }: { className?: string }) {
  return <div className={`animate-pulse rounded-md bg-surface-2 ${className}`} />;
}

export function Badge({
  tone = "neutral",
  children,
  className = "",
}: {
  tone?: "neutral" | "accent" | "warn" | "danger" | "success";
  children: React.ReactNode;
  className?: string;
}) {
  const tones: Record<string, string> = {
    neutral: "bg-surface-2 text-muted border-line",
    accent: "bg-accent-soft text-accent border-accent/30",
    warn: "bg-amber-500/10 text-amber-500 border-amber-500/30",
    danger: "bg-red-500/10 text-red-500 border-red-500/30",
    success: "bg-emerald-500/10 text-emerald-500 border-emerald-500/30",
  };
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium ${tones[tone]} ${className}`}
    >
      {children}
    </span>
  );
}

/** Theme toggle: switches between dark and light only — no third
 * "system" stop. The system preference infers the starting state (the
 * manager resolves it before first paint); once the user clicks, the
 * explicit choice is stored and wins. */
export function ThemeToggle() {
  const [theme, setThemeState] = useState(() => resolveTheme());

  useEffect(() => {
    // While no explicit override is stored, keep the icon honest when
    // the system preference flips.
    return watchSystemTheme((t) => setThemeState(t));
  }, []);

  const label = theme === "dark" ? "Theme: dark" : "Theme: light";

  return (
    <button
      type="button"
      onClick={() => {
        const next = theme === "dark" ? "light" : "dark";
        setTheme(next);
        setThemeState(next);
      }}
      className="btn-ghost h-9 w-9 !p-0"
      title={label}
      aria-label={label}
    >
      {theme === "light" ? <IconSun size={16} /> : <IconMoon size={16} />}
    </button>
  );
}
