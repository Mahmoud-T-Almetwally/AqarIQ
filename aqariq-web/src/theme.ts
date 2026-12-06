/**
 * Theme manager — dark-first, system-aware.
 *
 * Resolution order (matching the spec: "clear dark mode (default, but
 * reads from system first)"):
 *   1. A stored user override ("dark" | "light") in localStorage.
 *   2. The system preference (prefers-color-scheme).
 *   3. Dark — the default.
 *
 * An inline script in index.html applies the class before first paint to
 * avoid a flash; this module keeps React state in sync and toggles.
 */

export type ThemeChoice = "dark" | "light" | "system";

const STORAGE_KEY = "aqariq-theme";

export function resolveTheme(): Exclude<ThemeChoice, "system"> {
  if (typeof window === "undefined") return "dark";
  const stored = window.localStorage.getItem(STORAGE_KEY) as ThemeChoice | null;
  if (stored === "dark" || stored === "light") return stored;
  const prefersLight = window.matchMedia("(prefers-color-scheme: light)").matches;
  return prefersLight ? "light" : "dark";
}

export function applyTheme(theme: Exclude<ThemeChoice, "system">) {
  const root = document.documentElement;
  root.classList.toggle("dark", theme === "dark");
  root.style.colorScheme = theme;
}

export function setTheme(choice: ThemeChoice): Exclude<ThemeChoice, "system"> {
  const resolved = choice === "system"
    ? (window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark")
    : choice;
  if (choice === "system") {
    window.localStorage.removeItem(STORAGE_KEY);
  } else {
    window.localStorage.setItem(STORAGE_KEY, choice);
  }
  applyTheme(resolved);
  return resolved;
}

/** Subscribe to system changes while in "system" mode. */
export function watchSystemTheme(onChange: (theme: "dark" | "light") => void) {
  const mq = window.matchMedia("(prefers-color-scheme: light)");
  const handler = (e: MediaQueryListEvent) => {
    const stored = window.localStorage.getItem(STORAGE_KEY);
    if (stored !== "dark" && stored !== "light") {
      applyTheme(e.matches ? "light" : "dark");
      onChange(e.matches ? "light" : "dark");
    }
  };
  mq.addEventListener("change", handler);
  return () => mq.removeEventListener("change", handler);
}
