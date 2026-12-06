/**
 * Browse page state: filters ↔ URL search params, debounce, and the
 * data-fetching hook shared by the map and rows views.
 *
 * The URL is the source of truth for filter state — deep-linkable
 * filters ("see all results" from a chat properties block lands here).
 */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import type {
  FacetsResponse,
  MapResponse,
  MetaResponse,
  PriceStats,
  PropertyFilters,
  PropertyListResponse,
} from "../types/api";
import {
  fetchFacets,
  fetchLocationTree,
  fetchMarketStats,
  fetchMeta,
  fetchPriceStats,
  searchMap,
  searchProperties,
} from "../api/client";
import type { MarketStatsResponse } from "../types/api";

// -- filter state ↔ URL --------------------------------------------------------

const LIST_KEYS = new Set([
  "property_type",
  "payment_scheme",
  "finishing",
  "completion_status",
  "amenities",
  "developer",
  "platform",
  "location_ids",
  "governorates",
  "cities",
  "compounds",
]);
const NUM_KEYS = new Set([
  "bedrooms_min", "bedrooms_max", "bathrooms_min", "bathrooms_max",
  "size_min_m2", "size_max_m2",
  "price_min", "price_max",
  "price_per_m2_min", "price_per_m2_max",
  "down_payment_min", "down_payment_max",
  "installment_years_min", "installment_years_max",
  "monthly_payment_min", "monthly_payment_max",
  "delivery_year_min", "delivery_year_max",
  "radius_m",
  "limit",
  "offset",
]);
const FLOAT_KEYS = new Set(["lat", "lng"]);

export function parseFiltersFromUrl(params: URLSearchParams): PropertyFilters {
  const filters: PropertyFilters = {};
  for (const key of LIST_KEYS) {
    const values = params.getAll(key).filter(Boolean);
    if (values.length > 0) {
      if (key === "location_ids") {
        filters.location_ids = values.map(Number).filter((n) => !Number.isNaN(n));
      } else {
        (filters as Record<string, string[]>)[key] = values;
      }
    }
  }
  for (const key of NUM_KEYS) {
    const raw = params.get(key);
    if (raw !== null && raw !== "") {
      const n = Number(raw);
      if (!Number.isNaN(n)) (filters as Record<string, number>)[key] = n;
    }
  }
  for (const key of FLOAT_KEYS) {
    const raw = params.get(key);
    if (raw !== null && raw !== "") {
      const n = Number(raw);
      if (!Number.isNaN(n)) (filters as Record<string, number>)[key] = n;
    }
  }
  const q = params.get("q");
  if (q) filters.q = q;
  const sort = params.get("sort");
  if (sort) filters.sort = sort as PropertyFilters["sort"];
  const resale = params.get("resale");
  if (resale === "true") filters.resale = true;
  if (resale === "false") filters.resale = false;
  const furnished = params.get("furnished");
  if (furnished === "true") filters.furnished = true;
  if (furnished === "false") filters.furnished = false;
  return filters;
}

/** Count active filter knobs (for the mobile badge + "clear all"). */
export function countActiveFilters(f: PropertyFilters): number {
  let n = 0;
  for (const [key, value] of Object.entries(f)) {
    if (key === "sort" || key === "limit" || key === "offset") continue;
    if (value === undefined || value === null || value === "") continue;
    if (Array.isArray(value) && value.length === 0) continue;
    n++;
  }
  return n;
}

export function useBrowseFilters() {
  const [searchParams, setSearchParams] = useSearchParams();
  const filters = useMemo(() => parseFiltersFromUrl(searchParams), [searchParams]);

  /** Replace filter state (optionally keeping pagination + sort). */
  const setFilters = useCallback(
    (next: PropertyFilters, opts: { keepPaging?: boolean } = {}) => {
      const params = new URLSearchParams();
      for (const [key, value] of Object.entries(next)) {
        if (value === undefined || value === null || value === "") continue;
        if (Array.isArray(value)) {
          for (const v of value) params.append(key, String(v));
        } else {
          params.append(key, String(value));
        }
      }
      if (opts.keepPaging) {
        for (const k of ["sort", "limit", "offset", "view"]) {
          const prev = searchParams.get(k);
          if (prev && !params.has(k)) params.set(k, prev);
        }
      } else {
        const prevSort = searchParams.get("sort");
        if (prevSort && !params.has("sort")) params.set("sort", prevSort);
        // view mode is UI state, not a filter — preserved across edits
        const view = searchParams.get("view");
        if (view) params.set("view", view);
      }
      setSearchParams(params, { replace: true });
    },
    [searchParams, setSearchParams],
  );

  const clearFilters = useCallback(() => {
    const params = new URLSearchParams();
    const view = searchParams.get("view");
    if (view) params.set("view", view);
    setSearchParams(params, { replace: true });
  }, [searchParams, setSearchParams]);

  return { filters, setFilters, clearFilters };
}

// -- meta (vocabularies) ----------------------------------------------------------

let metaCache: MetaResponse | null = null;

export function useMeta() {
  const [meta, setMeta] = useState<MetaResponse | null>(metaCache);
  useEffect(() => {
    if (metaCache) return;
    let alive = true;
    fetchMeta()
      .then((m) => {
        metaCache = m;
        if (alive) setMeta(m);
      })
      .catch(() => {
        /* filters fall back to built-in vocabularies */
      });
    return () => {
      alive = false;
    };
  }, []);
  return meta;
}

// -- search + facets + price stats (debounced) --------------------------------------

export interface BrowseData {
  results: PropertyListResponse | null;
  mapData: MapResponse | null;
  facets: FacetsResponse | null;
  priceStats: PriceStats | null;
  loading: boolean;
  error: string | null;
  reload: () => void;
}

export function useBrowseSearch(
  filters: PropertyFilters,
  view: "map" | "rows",
  rowsPerPage = 12,
): BrowseData {
  const [results, setResults] = useState<PropertyListResponse | null>(null);
  const [mapData, setMapData] = useState<MapResponse | null>(null);
  const [facets, setFacets] = useState<FacetsResponse | null>(null);
  const [priceStats, setPriceStats] = useState<PriceStats | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [tick, setTick] = useState(0);
  const requestId = useRef(0);

  useEffect(() => {
    const id = ++requestId.current;
    const timer = window.setTimeout(() => {
      if (id !== requestId.current) return;
      setLoading(true);
      setError(null);

      const base: PropertyFilters = { ...filters };
      delete base.offset;
      if (view === "rows") delete base.limit;

      const jobs: Promise<unknown>[] = [
        // facets + price stats always (sidebar), regardless of view
        fetchFacets(base)
          .then((f) => id === requestId.current && setFacets(f))
          .catch(() => id === requestId.current && setFacets(null)),
        fetchPriceStats(base)
          .then((p) => id === requestId.current && setPriceStats(p))
          .catch(() => id === requestId.current && setPriceStats(null)),
      ];

      if (view === "map") {
        jobs.push(
          searchMap({ ...base, limit: Math.max(base.limit ?? 100, 100) })
            .then((m) => id === requestId.current && setMapData(m))
            .catch((e) => {
              if (id === requestId.current) setError(errText(e));
            }),
        );
      } else {
        jobs.push(
          searchProperties({ ...base, limit: rowsPerPage })
            .then((r) => id === requestId.current && setResults(r))
            .catch((e) => {
              if (id === requestId.current) setError(errText(e));
            }),
        );
      }

      Promise.allSettled(jobs).then(() => {
        if (id === requestId.current) setLoading(false);
      });
    }, 220); // debounce — sliders and typing shouldn't hammer the API

    return () => window.clearTimeout(timer);
  }, [filters, view, rowsPerPage, tick]);

  const reload = useCallback(() => setTick((t) => t + 1), []);
  return { results, mapData, facets, priceStats, loading, error, reload };
}

function errText(e: unknown): string {
  if (e && typeof e === "object" && "message" in e) return String((e as Error).message);
  return "Something went wrong.";
}

// -- location tree -------------------------------------------------------------------

let treeCache: Awaited<ReturnType<typeof fetchLocationTree>> | null = null;

export function useLocationTree() {
  const [tree, setTree] = useState(treeCache);
  useEffect(() => {
    if (treeCache) return;
    let alive = true;
    fetchLocationTree()
      .then((t) => {
        treeCache = t;
        if (alive) setTree(t);
      })
      .catch(() => {
        /* location picker falls back to free-text search */
      });
    return () => {
      alive = false;
    };
  }, []);
  return tree;
}

// -- market stats (for the optional stats drawer) --------------------------------------

export function useMarketStats(locationIds?: number[]) {
  const [stats, setStats] = useState<MarketStatsResponse | null>(null);
  useEffect(() => {
    let alive = true;
    fetchMarketStats({ location_ids: locationIds, months_limit: 24 })
      .then((s) => alive && setStats(s))
      .catch(() => alive && setStats(null));
    return () => {
      alive = false;
    };
  }, [locationIds]);
  return stats;
}
