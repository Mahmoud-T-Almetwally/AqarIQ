/** App shell: top nav with route links + theme toggle. */
import { Link, NavLink, useLocation } from "react-router-dom";
import { IconBuilding, IconChat, IconHome, IconMap } from "./icons";
import { ThemeToggle } from "./ui";

const NAV = [
  { to: "/", label: "Home", icon: IconHome, end: true },
  { to: "/browse", label: "Browse", icon: IconMap, end: false },
  { to: "/chat", label: "Chat Analyst", icon: IconChat, end: false },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const { pathname } = useLocation();
  const isBrowse = pathname.startsWith("/browse");
  // Browse & chat are full-height app surfaces (the map/chat panes size
  // to the viewport below the top bar). A footer after them only creates
  // dead scroll space below the fold, so it renders on the home page
  // only — there it is always in view at the end of the page.
  const isAppPage = pathname.startsWith("/browse") || pathname.startsWith("/chat");
  const showFooter = !isAppPage;

  return (
    <div className="flex min-h-screen flex-col">
      <header className="sticky top-0 z-40 border-b border-line bg-surface/90 backdrop-blur">
        <div className="mx-auto flex h-14 max-w-7xl items-center justify-between gap-3 px-4">
          <Link to="/" className="flex items-center gap-2.5" aria-label="AqarIQ home">
            <span className="grid h-8 w-8 place-items-center rounded-lg bg-accent text-accent-contrast">
              <IconBuilding size={17} />
            </span>
            <span className="text-[17px] font-semibold tracking-tight">
              Aqar<span className="text-accent">IQ</span>
            </span>
          </Link>

          <nav className="flex items-center gap-1" aria-label="Primary">
            {NAV.map(({ to, label, icon: Icon, end }) => (
              <NavLink
                key={to}
                to={to}
                end={end}
                className={({ isActive }) =>
                  `flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition-colors ${
                    isActive
                      ? "bg-accent-soft text-accent"
                      : "text-muted hover:bg-surface-2 hover:text-ink"
                  }`
                }
              >
                <Icon size={15} />
                <span className={isBrowse && to === "/browse" ? "" : "hidden sm:inline"}>{label}</span>
              </NavLink>
            ))}
            <div className="ml-1 border-l border-line pl-2">
              <ThemeToggle />
            </div>
          </nav>
        </div>
      </header>

      <main className="flex flex-1 flex-col">{children}</main>

      {showFooter && (
        <footer className="border-t border-line bg-surface">
          <div className="mx-auto flex max-w-7xl flex-col items-center justify-between gap-2 px-4 py-4 text-xs text-faint sm:flex-row">
            <p>
              AqarIQ — demo portfolio project. Data: a static crawl snapshot
              (Nawy · PropertyFinder), not live listings.
            </p>
            <p className="flex items-center gap-3">
              <a
                href="https://github.com/Mahmoud-T-Almetwally/AqarIQ"
                target="_blank"
                rel="noreferrer noopener"
                className="hover:text-accent"
              >
                GitHub
              </a>
              <span>Free-tier stack · Render · Neon · Upstash</span>
            </p>
          </div>
        </footer>
      )}
    </div>
  );
}
