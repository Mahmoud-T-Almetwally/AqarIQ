/**
 * The AqarIQ API client.
 *
 * One base URL (see `resolveApiBase`), one fetch wrapper with the
 * uniform error envelope, and typed helpers per endpoint. Money stays
 * string end-to-end.
 */

import type {
  ApiErrorEnvelope,
  BoundaryResponse,
  ChatEnvelope,
  ChatHistoryMessage,
  ChatQuota,
  ChatSessionInfo,
  DeveloperSuggestion,
  FacetsResponse,
  LocationAutocompleteItem,
  LocationDetail,
  LocationTreeResponse,
  MapResponse,
  MarketStatsResponse,
  MarketSummaryResponse,
  MetaResponse,
  PriceStats,
  PropertyDetail,
  PropertyFilters,
  PropertyListResponse,
} from "../types/api";

/**
 * Where the backend lives.
 *
 * The frontend and the backend deploy on different services with
 * different domains, so "same origin" is only right in dev (the Vite
 * proxy). Resolution order — first non-empty value wins:
 *
 *  1. `window.__AQARIQ_API_BASE_URL__` — runtime injection. `index.html`
 *     loads `public/config.js` before the bundle; a static host can edit
 *     that one file after the build and repoint the app at any backend
 *     without a rebuild.
 *  2. `VITE_API_BASE_URL` — build-time env (Vercel/Netlify dashboard).
 *  3. `""` — same-origin relative paths (local dev only: the Vite
 *     proxy forwards /api → localhost:8000).
 *
 * A pasted full API URL (`…/api/v1`) or trailing slashes are tolerated
 * — the path below always re-appends `/api/v1` itself.
 */
function resolveApiBase(): string {
  const injected = (globalThis as { __AQARIQ_API_BASE_URL__?: unknown })
    .__AQARIQ_API_BASE_URL__;
  const fromEnv =
    typeof injected === "string" && injected.trim()
      ? injected
      : ((import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "");
  return fromEnv
    .trim()
    .replace(/\/+$/, "")
    .replace(/\/api\/v1$/i, "");
}

export const API_BASE = resolveApiBase();
const V1 = `${API_BASE}/api/v1`;

export class ApiError extends Error {
  code: string;
  status: number;
  details: Record<string, unknown> | null | undefined;

  constructor(status: number, envelope: ApiErrorEnvelope | null) {
    super(envelope?.error?.message ?? `Request failed (${status})`);
    this.name = "ApiError";
    this.status = status;
    this.code = envelope?.error?.code ?? "http_error";
    this.details = envelope?.error?.details;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      "X-Device-ID": getDeviceId(),
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let envelope: ApiErrorEnvelope | null = null;
    try {
      envelope = (await res.json()) as ApiErrorEnvelope;
    } catch {
      envelope = null;
    }
    throw new ApiError(res.status, envelope);
  }
  return (await res.json()) as T;
}

// -- device identity (X-Device-ID → per-user quota fairness) ----------------

const DEVICE_KEY = "aqariq-device-id";

export function getDeviceId(): string {
  let id = localStorage.getItem(DEVICE_KEY);
  if (!id) {
    id =
      typeof crypto !== "undefined" && "randomUUID" in crypto
        ? crypto.randomUUID()
        : `dev-${Math.random().toString(36).slice(2)}${Date.now().toString(36)}`;
    localStorage.setItem(DEVICE_KEY, id);
  }
  return id;
}

// -- query building -----------------------------------------------------------

/** Filters → query string. Repeatable params serialize as repeated keys
 * (OR-within), booleans as true/false, numbers plainly; empty values
 * are dropped. Matches the backend's Query() binding exactly. */
export function buildQuery(filters: PropertyFilters): string {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(filters)) {
    if (value === undefined || value === null || value === "") continue;
    if (Array.isArray(value)) {
      if (value.length === 0) continue;
      for (const v of value) params.append(key, String(v));
    } else {
      params.append(key, String(value));
    }
  }
  return params.toString();
}

// -- properties ---------------------------------------------------------------

export function searchProperties(filters: PropertyFilters) {
  return request<PropertyListResponse>(`${V1}/properties?${buildQuery(filters)}`);
}

export function searchMap(filters: PropertyFilters) {
  return request<MapResponse>(`${V1}/properties/map?${buildQuery(filters)}`);
}

export function fetchFacets(filters: PropertyFilters) {
  return request<FacetsResponse>(`${V1}/properties/facets?${buildQuery(filters)}`);
}

export function fetchPriceStats(filters: PropertyFilters) {
  return request<PriceStats>(`${V1}/properties/price-stats?${buildQuery(filters)}`);
}

export function fetchDevelopers(prefix: string) {
  return request<DeveloperSuggestion[]>(
    `${V1}/properties/developers?prefix=${encodeURIComponent(prefix)}`,
  );
}

export function fetchProperty(id: number) {
  return request<PropertyDetail>(`${V1}/properties/${id}`);
}

// -- locations ------------------------------------------------------------------

export function fetchLocationTree() {
  return request<LocationTreeResponse>(`${V1}/locations/tree`);
}

export function searchLocations(q: string, limit = 10) {
  return request<LocationAutocompleteItem[]>(
    `${V1}/locations/search?q=${encodeURIComponent(q)}&limit=${limit}`,
  );
}

export function fetchLocation(id: number) {
  return request<LocationDetail>(`${V1}/locations/${id}`);
}

export function fetchBoundary(id: number) {
  return request<BoundaryResponse>(`${V1}/locations/${id}/boundary`);
}

// -- stats & meta -----------------------------------------------------------------

export function fetchMarketStats(params: {
  location_ids?: number[];
  property_types?: string[];
  months_start?: string;
  months_end?: string;
  months_limit?: number;
}) {
  const p = new URLSearchParams();
  if (params.location_ids) for (const id of params.location_ids) p.append("location_ids", String(id));
  if (params.property_types) for (const t of params.property_types) p.append("property_types", t);
  if (params.months_start) p.set("months_start", params.months_start);
  if (params.months_end) p.set("months_end", params.months_end);
  p.set("months_limit", String(params.months_limit ?? 24));
  return request<MarketStatsResponse>(`${V1}/stats/market?${p.toString()}`);
}

export function fetchMarketSummary(params: { location_ids?: number[]; property_types?: string[]; limit?: number } = {}) {
  const p = new URLSearchParams();
  if (params.location_ids) for (const id of params.location_ids) p.append("location_ids", String(id));
  if (params.property_types) for (const t of params.property_types) p.append("property_types", t);
  if (params.limit) p.set("limit", String(params.limit));
  return request<MarketSummaryResponse>(`${V1}/stats/market/summary?${p.toString()}`);
}

export function fetchMeta() {
  return request<MetaResponse>(`${V1}/meta`);
}

// -- chat -------------------------------------------------------------------------

export function createSession(message?: string, stream = false) {
  return request<{ session: ChatSessionInfo; envelope: ChatEnvelope | null }>(
    `${V1}/chat/sessions`,
    { method: "POST", body: JSON.stringify({ message: message ?? null, stream }) },
  );
}

export function listSessions() {
  return request<{ sessions: ChatSessionInfo[] }>(`${V1}/chat/sessions`);
}

export function fetchSessionMessages(sessionId: string, limit = 50) {
  return request<{ messages: ChatHistoryMessage[] }>(
    `${V1}/chat/sessions/${sessionId}/messages?limit=${limit}`,
  );
}

export function sendMessageJson(sessionId: string, message: string) {
  return request<ChatEnvelope>(`${V1}/chat/sessions/${sessionId}/messages`, {
    method: "POST",
    body: JSON.stringify({ message, stream: false }),
  });
}

export function submitSurvey(sessionId: string, surveyId: string, answers: Record<string, unknown>) {
  return request<ChatEnvelope>(`${V1}/chat/sessions/${sessionId}/survey`, {
    method: "POST",
    body: JSON.stringify({ survey_id: surveyId, answers }),
  });
}

export function fetchQuota() {
  return request<ChatQuota>(`${V1}/chat/quota`);
}

export function reportDownloadUrl(reportId: number | string, format: "md" | "json" = "md") {
  return `${V1}/chat/reports/${reportId}/download?format=${format}`;
}

/**
 * Download a generated report as a file (Issue 3: the bare-<a> 404).
 *
 * Report ownership is checked against the caller's identity, which the
 * backend derives from the `X-Device-ID` header — a plain <a href> or
 * window.open() navigation sends no headers, so the owner check saw a
 * different (hashed) user and answered 404 "Report not found". This
 * fetch carries the header, turns the body into a Blob and triggers
 * the browser's download with the same filename the endpoint sets in
 * Content-Disposition.
 */
export async function downloadReport(reportId: number | string): Promise<void> {
  const res = await fetch(reportDownloadUrl(reportId, "md"), {
    headers: { "X-Device-ID": getDeviceId() },
  });
  if (!res.ok) {
    let envelope: ApiErrorEnvelope | null = null;
    try {
      envelope = (await res.json()) as ApiErrorEnvelope;
    } catch {
      envelope = null;
    }
    throw new ApiError(res.status, envelope);
  }
  // Prefer the endpoint's filename; fall back to a readable default.
  const disposition = res.headers.get("content-disposition") ?? "";
  const match = /filename="?([^";]+)"?/i.exec(disposition);
  const filename = match?.[1] ?? `aqariq-report-${reportId}.md`;
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5_000);
}

export async function uploadAttachment(file: File): Promise<{
  ticket: string;
  key: string;
  ext: string;
  size_bytes: number;
  stored_bytes: number;
  max_per_message: number;
  max_per_chat: number;
}> {
  const res = await fetch(`${V1}/chat/uploads`, {
    method: "POST",
    headers: {
      "Content-Type": file.type || "application/octet-stream",
      "X-Device-ID": getDeviceId(),
    },
    body: file,
  });
  if (!res.ok) {
    let envelope: ApiErrorEnvelope | null = null;
    try {
      envelope = (await res.json()) as ApiErrorEnvelope;
    } catch {
      envelope = null;
    }
    throw new ApiError(res.status, envelope);
  }
  return res.json();
}
