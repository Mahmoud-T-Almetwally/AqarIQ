/** Small shared UI atoms: spinner, skeleton, pill badge, theme toggle. */
import { useEffect, useState } from "react";
import { IconMoon, IconSun } from "./icons";
import { setTheme, watchSystemTheme, type ThemeChoice } from "../theme";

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

/** Theme toggle: system → dark → light cycle, synced with the manager. */
export function ThemeToggle() {
  const [choice, setChoice] = useState<ThemeChoice>(() => {
    const stored = localStorage.getItem("aqariq-theme");
    return stored === "dark" || stored === "light" ? stored : "system";
  });

  useEffect(() => {
    return watchSystemTheme(() => {
      /* the manager applies it; nothing to track in "system" mode */
    });
  }, []);

  const next: Record<ThemeChoice, ThemeChoice> = {
    system: "dark",
    dark: "light",
    light: "system",
  };

  const label = choice === "system" ? "Theme: system" : choice === "dark" ? "Theme: dark" : "Theme: light";

  return (
    <button
      type="button"
      onClick={() => {
        const n = next[choice];
        setTheme(n);
        setChoice(n);
      }}
      className="btn-ghost h-9 w-9 !p-0"
      title={label}
      aria-label={label}
    >
      {choice === "light" ? <IconSun size={16} /> : <IconMoon size={16} />}
    </button>
  );
}
