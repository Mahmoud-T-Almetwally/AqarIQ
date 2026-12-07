/**
 * Browse page — map view (default) & rows view, floating filter sidebar
 * on desktop, swipe-up sheet on mobile. URL-synced filters make every
 * view deep-linkable (chat "see all" links land here).
 */
import { useCallback, useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import {
  countActiveFilters,
  useBrowseFilters,
  useBrowseSearch,
  useLocationTree,
  useMeta,
} from "./browse-state";
import { FilterControls } from "../components/FilterControls";
import { MapView } from "../components/MapView";
import { PropertyCard } from "../components/PropertyCard";
import { PropertyDrawer } from "../components/PropertyDrawer";
import { IconChevronUp, IconRows, IconMap, IconSliders, IconX, IconChevronLeft, IconChevronRight } from "../components/icons";
import { Spinner } from "../components/ui";
import { formatNumber } from "../lib/format";
import type { SortField } from "../types/api";

const ROWS_PER_PAGE = 12;

const SORT_OPTIONS: { value: SortField; label: string; needs?: "q" | "geo" }[] = [
  { value: "newest", label: "Newest" },
  { value: "price_asc", label: "Price ↑" },
  { value: "price_desc", label: "Price ↓" },
  { value: "size_asc", label: "Size ↑" },
  { value: "size_desc", label: "Size ↓" },
  { value: "delivery_asc", label: "Delivery ↑" },
  { value: "delivery_desc", label: "Delivery ↓" },
  { value: "price_per_m2_asc", label: "EGP/m² ↑" },
  { value: "price_per_m2_desc", label: "EGP/m² ↓" },
  { value: "relevance", label: "Relevance", needs: "q" },
  { value: "distance", label: "Distance", needs: "geo" },
];

export default function BrowsePage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const view = (searchParams.get("view") === "rows" ? "rows" : "map") as "map" | "rows";
  const setView = (v: "map" | "rows") => {
    const params = new URLSearchParams(searchParams);
    if (v === "map") params.delete("view");
    else params.set("view", "rows");
    setSearchParams(params, { replace: true });
  };

  const { filters, setFilters, clearFilters } = useBrowseFilters();
  const meta = useMeta();
  const tree = useLocationTree();
  const activeCount = useMemo(() => countActiveFilters(filters), [filters]);

  // page (rows view)
  const page = Math.floor((filters.offset ?? 0) / ROWS_PER_PAGE) + 1;

  const { results, mapData, facets, priceStats, loading, error } = useBrowseSearch(
    filters,
    view,
    ROWS_PER_PAGE,
  );

  // property detail drawer
  const [selectedId, setSelectedId] = useState<number | null>(null);

  // mobile sheet state
  const [sheetOpen, setSheetOpen] = useState(false);

  // desktop sidebar collapse
  const [sidebarOpen, setSidebarOpen] = useState(true);

  const total = view === "map" ? (mapData?.total ?? 0) : (results?.pagination.total ?? 0);

  const sort = filters.sort ?? "newest";
  const availableSorts = SORT_OPTIONS.filter(
    (s) =>
      (s.needs !== "q" || filters.q) &&
      (s.needs !== "geo" || (filters.lat !== undefined && filters.lng !== undefined)),
  );
  const setSort = (s: SortField) => setFilters({ ...filters, sort: s }, { keepPaging: true });

  const goToPage = useCallback(
    (p: number) => {
      setFilters({ ...filters, offset: (p - 1) * ROWS_PER_PAGE }, { keepPaging: true });
      window.scrollTo({ top: 0, behavior: "smooth" });
    },
    [filters, setFilters],
  );

  // keep the body scroll locked while the mobile sheet is open
  useEffect(() => {
    document.body.style.overflow = sheetOpen ? "hidden" : "";
    return () => {
      document.body.style.overflow = "";
    };
  }, [sheetOpen]);

  const filterProps = {
    filters,
    onChange: (next: typeof filters) => setFilters(next),
    onClear: clearFilters,
    facets,
    priceStats,
    meta,
    tree,
    activeCount,
  };

  return (
    <div className="relative flex h-[calc(100vh-3.5rem)] flex-col">
      {/* ------------------------------------------------------------- toolbar */}
      <div className="z-30 flex items-center gap-2 border-b border-line bg-surface px-3 py-2">
        <button
          type="button"
          className="btn-soft lg:hidden"
          onClick={() => setSheetOpen(true)}
          aria-label="Open filters"
        >
          <IconSliders size={15} />
          <span className="text-xs font-medium">Filters</span>
          {activeCount > 0 && (
            <span className="grid h-5 min-w-5 place-items-center rounded-full bg-accent px-1 text-[10px] font-bold text-accent-contrast">
              {activeCount}
            </span>
          )}
        </button>

        <p className="hidden text-sm text-muted sm:block">
          {loading ? (
            <span className="inline-flex items-center gap-2">
              <Spinner size={13} /> Searching…
            </span>
          ) : (
            <>
              <span className="font-semibold tabular-nums text-ink">{formatNumber(total)}</span>{" "}
              {view === "map" ? "located matches" : "matches"}
            </>
          )}
        </p>

        <div className="flex-1" />

        <label className="hidden items-center gap-1.5 text-xs text-muted sm:flex">
          Sort
          <select
            className="input !w-auto !py-1 text-xs"
            value={sort}
            onChange={(e) => setSort(e.target.value as SortField)}
          >
            {availableSorts.map((s) => (
              <option key={s.value} value={s.value}>
                {s.label}
              </option>
            ))}
          </select>
        </label>

        <div className="flex rounded-lg border border-line bg-surface-2 p-0.5">
          <button
            type="button"
            className={`flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
              view === "map" ? "bg-accent text-accent-contrast" : "text-muted hover:text-ink"
            }`}
            onClick={() => setView("map")}
          >
            <IconMap size={13} /> <span className="hidden sm:inline">Map</span>
          </button>
          <button
            type="button"
            className={`flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
              view === "rows" ? "bg-accent text-accent-contrast" : "text-muted hover:text-ink"
            }`}
            onClick={() => setView("rows")}
          >
            <IconRows size={13} /> <span className="hidden sm:inline">Rows</span>
          </button>
        </div>
      </div>

      {/* --------------------------------------------------------------- body */}
      <div className="relative flex min-h-0 flex-1">
        {/* floating sidebar (desktop) */}
        <div className="pointer-events-none absolute inset-y-3 left-3 z-20 hidden w-80 lg:block">
          {/* collapse tab straddling the panel's right edge — a sibling
           * of the overflow-hidden panel (which clipped the old in-panel
           * button in half) */}
          {sidebarOpen && (
            <button
              type="button"
              className="pointer-events-auto absolute left-full top-8 z-10 grid h-7 w-7 -translate-x-1/2 place-items-center rounded-full border border-line bg-surface text-muted shadow hover:text-ink"
              onClick={() => setSidebarOpen(false)}
              aria-label="Collapse filters"
            >
              <IconChevronLeft size={14} />
            </button>
          )}
          <div
            className={`sheet-panel pointer-events-auto flex h-full flex-col overflow-hidden rounded-xl border border-line bg-surface/95 shadow-xl backdrop-blur ${
              sidebarOpen ? "w-80" : "w-14"
            }`}
          >
            {sidebarOpen ? (
              <FilterControls {...filterProps} />
            ) : (
              <button
                type="button"
                className="flex h-full w-14 flex-col items-center gap-3 pt-4 text-muted hover:text-ink"
                onClick={() => setSidebarOpen(true)}
                aria-label="Expand filters"
              >
                <IconSliders size={16} />
                <span className="[writing-mode:vertical-rl] text-xs font-medium">Filters</span>
                {activeCount > 0 && (
                  <span className="grid h-5 min-w-5 place-items-center rounded-full bg-accent px-1 text-[10px] font-bold text-accent-contrast">
                    {activeCount}
                  </span>
                )}
              </button>
            )}
          </div>
        </div>

        {/* main pane — `z-0` gives the map its own stacking context so
         * Leaflet's internal z-index panes (tiles 200, popups 700, zoom
         * control 800) stay inside it, below the floating sidebar and
         * drawers, instead of painting over them */}
        {view === "map" ? (
          <div className="relative z-0 h-full w-full">
            <MapView
              mapData={mapData}
              loading={loading}
              filters={filters}
              selectedId={selectedId}
              onSelect={setSelectedId}
            />
          </div>
        ) : (
          <div className="scroll-thin h-full w-full overflow-y-auto">
            <div className="mx-auto max-w-7xl px-4 pb-10 pt-4 lg:pl-[21.5rem]">
              {error && (
                <div className="card mb-4 border-red-500/40 bg-red-500/5 p-4 text-sm text-red-500">
                  {error}
                  <button
                    type="button"
                    className="ml-3 text-xs font-medium underline"
                    onClick={() => window.location.reload()}
                  >
                    Retry
                  </button>
                </div>
              )}

              {loading && !results ? (
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3">
                  {Array.from({ length: 6 }).map((_, i) => (
                    <div key={i} className="card h-64 animate-pulse bg-surface-2" />
                  ))}
                </div>
              ) : results && results.items.length === 0 ? (
                <div className="card grid place-items-center p-12 text-center">
                  <span className="text-3xl opacity-40">🔍</span>
                  <p className="mt-3 font-medium">No matches</p>
                  <p className="mt-1 max-w-sm text-sm text-muted">
                    Nothing fits this filter set. Try widening the price range or
                    clearing a facet or two.
                  </p>
                  {activeCount > 0 && (
                    <button type="button" className="btn-soft mt-4" onClick={clearFilters}>
                      Clear all filters
                    </button>
                  )}
                </div>
              ) : (
                <>
                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3">
                    {results?.items.map((p) => (
                      <PropertyCard key={p.id} property={p} onSelect={setSelectedId} />
                    ))}
                  </div>

                  {/* pagination */}
                  {results && results.pagination.total > ROWS_PER_PAGE && (
                    <Pagination
                      page={page}
                      totalPages={Math.ceil(results.pagination.total / ROWS_PER_PAGE)}
                      onChange={goToPage}
                    />
                  )}
                </>
              )}
            </div>
          </div>
        )}
      </div>

      {/* ------------------------------------------------- mobile filter sheet */}
      {sheetOpen && (
        <div className="fixed inset-0 z-50 lg:hidden" role="dialog" aria-modal="true">
          <button
            type="button"
            aria-label="Close filters"
            className="absolute inset-0 bg-black/50"
            onClick={() => setSheetOpen(false)}
          />
          <div className="sheet-panel absolute inset-x-0 bottom-0 top-14 flex flex-col overflow-hidden rounded-t-2xl border-t border-line bg-surface shadow-2xl">
            <div className="flex items-center justify-between border-b border-line px-4 py-3">
              <span className="mx-auto h-1 w-10 rounded-full bg-line-strong" aria-hidden />
              <button
                type="button"
                className="absolute right-3 grid h-8 w-8 place-items-center rounded-lg text-muted hover:bg-surface-2 hover:text-ink"
                onClick={() => setSheetOpen(false)}
                aria-label="Close"
              >
                <IconX size={16} />
              </button>
            </div>
            <div className="min-h-0 flex-1">
              <FilterControls {...filterProps} />
            </div>
            <div className="border-t border-line p-3">
              <button type="button" className="btn-primary w-full" onClick={() => setSheetOpen(false)}>
                Show {formatNumber(total)} {view === "map" ? "located " : ""}matches
              </button>
            </div>
          </div>
        </div>
      )}

      {/* floating mobile filter button when sheet closed */}
      {!sheetOpen && (
        <button
          type="button"
          className="btn-primary fixed bottom-5 left-1/2 z-30 -translate-x-1/2 shadow-xl lg:hidden"
          onClick={() => setSheetOpen(true)}
        >
          <IconChevronUp size={15} /> Filters
          {activeCount > 0 && (
            <span className="grid h-5 min-w-5 place-items-center rounded-full bg-accent-contrast/20 px-1 text-[10px] font-bold text-accent-contrast">
              {activeCount}
            </span>
          )}
        </button>
      )}

      {/* property drawer */}
      <PropertyDrawer propertyId={selectedId} onClose={() => setSelectedId(null)} />
    </div>
  );
}

function Pagination({
  page,
  totalPages,
  onChange,
}: {
  page: number;
  totalPages: number;
  onChange: (p: number) => void;
}) {
  const pages = useMemo(() => {
    const out: (number | "…")[] = [];
    const push = (p: number | "…") => out.push(p);
    if (totalPages <= 7) {
      for (let i = 1; i <= totalPages; i++) push(i);
    } else {
      push(1);
      if (page > 3) push("…");
      for (let i = Math.max(2, page - 1); i <= Math.min(totalPages - 1, page + 1); i++) push(i);
      if (page < totalPages - 2) push("…");
      push(totalPages);
    }
    return out;
  }, [page, totalPages]);

  return (
    <nav className="mt-8 flex items-center justify-center gap-1" aria-label="Pagination">
      <button
        type="button"
        className="btn-soft !px-2.5"
        disabled={page <= 1}
        onClick={() => onChange(page - 1)}
        aria-label="Previous page"
      >
        <IconChevronLeft size={15} />
      </button>
      {pages.map((p, i) =>
        p === "…" ? (
          <span key={`e${i}`} className="px-2 text-sm text-faint">
            …
          </span>
        ) : (
          <button
            key={p}
            type="button"
            className={`min-w-9 rounded-lg px-3 py-1.5 text-sm font-medium tabular-nums transition-colors ${
              p === page
                ? "bg-accent text-accent-contrast"
                : "text-muted hover:bg-surface-2 hover:text-ink"
            }`}
            onClick={() => onChange(p)}
            aria-current={p === page ? "page" : undefined}
          >
            {p}
          </button>
        ),
      )}
      <button
        type="button"
        className="btn-soft !px-2.5"
        disabled={page >= totalPages}
        onClick={() => onChange(page + 1)}
        aria-label="Next page"
      >
        <IconChevronRight size={15} />
      </button>
    </nav>
  );
}
