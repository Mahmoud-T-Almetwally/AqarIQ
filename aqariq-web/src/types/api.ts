/**
 * Wire types — the read API + chat envelope contracts.
 *
 * Mirrors `src/api/schemas.py`, `src/agent/blocks.py` and the chat
 * request schemas verbatim. Rules carried over from the backend:
 *
 *  - Money and measures are **exact strings** ("5400000"), never floats.
 *  - Map responses are GeoJSON FeatureCollections with total/next_offset
 *    foreign members.
 *  - The chat envelope carries typed blocks; `done` is authoritative.
 */

// ---------------------------------------------------------------------------
// Shared
// ---------------------------------------------------------------------------

export interface LocationRef {
  id: number;
  governorate: string | null;
  city: string | null;
  compound: string | null;
  name_normalized: string | null;
}

export interface Pagination {
  total: number;
  limit: number;
  offset: number;
}

/** Uniform error envelope: {error: {code, message, details, request_id}}. */
export interface ApiErrorEnvelope {
  error: {
    code: string;
    message: string;
    details?: Record<string, unknown> | null;
    request_id?: string | null;
  };
}

// ---------------------------------------------------------------------------
// Properties
// ---------------------------------------------------------------------------

export interface PropertySummary {
  id: number;
  property_type: string;
  title: string;
  size_m2: string | null;
  plot_size_m2: string | null;
  bedrooms: number | null;
  bathrooms: number | null;
  finishing: string | null;
  furnished: boolean | null;
  delivery_year: number | null;
  completion_status: string | null;
  resale: boolean | null;
  developer_name: string | null;
  price_egp: string | null;
  price_per_m2: string | null;
  image_urls: string[];
  amenities: string[];
  markers: string[];
  listing_count: number;
  location: LocationRef;
}

export interface FinancialSummary {
  payment_scheme: string | null;
  payment_frequency: string | null;
  price_egp: string | null;
  price_per_m2: string | null;
  down_payment_egp: string | null;
  installment_years: number | null;
  monthly_payment_egp: string | null;
  currency: string;
}

export interface ListingSummary {
  id: number;
  platform: string;
  source_url: string;
  listing_ref: string | null;
  broker_name: string | null;
  agent_name: string | null;
  listed_date: string | null;
  title_raw: string;
  first_seen_at: string;
  last_seen_at: string;
  financials: FinancialSummary | null;
}

export interface PropertyDetail extends PropertySummary {
  description: string | null;
  floor_plan_urls: string[];
  master_plan_url: string | null;
  listings: ListingSummary[];
}

export interface PropertyListResponse {
  items: PropertySummary[];
  pagination: Pagination;
}

export interface MapPointProperties {
  id: number;
  property_type: string;
  bedrooms: number | null;
  bathrooms: number | null;
  size_m2: string | null;
  price_egp: string | null;
  compound: string | null;
  city: string | null;
  governorate: string | null;
}

export interface MapFeature {
  type: "Feature";
  id: number;
  geometry: { type: "Point"; coordinates: [number, number] } | null;
  properties: MapPointProperties;
}

export interface MapResponse {
  type: "FeatureCollection";
  features: MapFeature[];
  /** Matching properties with coordinates (the honest map badge count). */
  total: number;
  limit: number;
  offset: number;
  next_offset: number | null;
}

export interface FacetValue {
  value: string | number | null;
  count: number;
}

export interface FacetsResponse {
  total: number;
  property_type: FacetValue[];
  bedrooms: FacetValue[];
  bathrooms: FacetValue[];
  price_band: FacetValue[];
  delivery_year: FacetValue[];
  finishing: FacetValue[];
  completion_status: FacetValue[];
  compound: FacetValue[];
  governorate: FacetValue[];
}

export interface PriceStats {
  count: number;
  min_price: string | null;
  max_price: string | null;
  avg_price: string | null;
  median_price: string | null;
  p90_price: string | null;
  min_price_per_m2: string | null;
  max_price_per_m2: string | null;
  avg_price_per_m2: string | null;
  median_price_per_m2: string | null;
  p90_price_per_m2: string | null;
}

export interface DeveloperSuggestion {
  developer_name: string;
  property_count: number;
}

// ---------------------------------------------------------------------------
// Locations
// ---------------------------------------------------------------------------

export interface CompoundNode {
  id: number;
  compound: string;
  property_count: number;
  has_boundary: boolean;
}

export interface CityNode {
  city: string | null;
  name_normalized: string | null;
  location_id: number | null;
  property_count: number;
  compounds: CompoundNode[];
}

export interface GovernorateNode {
  governorate: string;
  property_count: number;
  cities: CityNode[];
}

export interface LocationTreeResponse {
  governorates: GovernorateNode[];
  total_properties: number;
}

export interface LocationDetail {
  id: number;
  governorate: string;
  city: string | null;
  compound: string | null;
  name_normalized: string;
  centroid: { lat: number; lng: number } | null;
  has_boundary: boolean;
  property_count: number;
}

export interface LocationAutocompleteItem {
  id: number;
  governorate: string;
  city: string | null;
  compound: string | null;
  name_normalized: string;
  match_type: string;
  property_count: number;
  score: number;
}

export interface BoundaryResponse {
  type: "Feature";
  id: number;
  geometry: Record<string, unknown>;
  properties: Record<string, unknown>;
}

// ---------------------------------------------------------------------------
// Stats & meta
// ---------------------------------------------------------------------------

export interface MarketStatPoint {
  stat_month: string;
  avg_price_per_m2: string | null;
  min_price_per_m2: string | null;
  max_price_per_m2: string | null;
  avg_size_m2: string | null;
  listing_count: number;
}

export interface MarketStatSeries {
  location: LocationRef;
  property_type: string;
  points: MarketStatPoint[];
}

export interface MarketStatsResponse {
  series: MarketStatSeries[];
}

export interface MarketSummaryRow {
  location: LocationRef;
  property_type: string | null;
  stat_month: string;
  avg_price_per_m2: string;
  min_price_per_m2: string;
  max_price_per_m2: string;
  avg_size_m2: string | null;
  listing_count: number;
}

export interface MarketSummaryResponse {
  stat_month: string | null;
  rows: MarketSummaryRow[];
}

export interface PlatformCount {
  platform: string;
  listing_count: number;
}

export interface MetaResponse {
  api_version: string;
  vocabularies: {
    property_type: string[];
    finishing: string[];
    completion_status: string[];
    payment_scheme: string[];
    platform: string[];
    amenities: string[];
    sort: string[];
    [key: string]: string[];
  };
  price_bands: { id: string; min_egp: number; max_egp: number | null }[];
  platforms: PlatformCount[];
  limits: { max_limit: number; max_multi_values: number; max_query_length: number };
}

// ---------------------------------------------------------------------------
// Search filters (query-param form of PropertySearchFilters)
// ---------------------------------------------------------------------------

export type SortField =
  | "relevance"
  | "price_asc"
  | "price_desc"
  | "size_asc"
  | "size_desc"
  | "newest"
  | "delivery_asc"
  | "delivery_desc"
  | "price_per_m2_asc"
  | "price_per_m2_desc"
  | "distance";

export interface PropertyFilters {
  property_type?: string[];
  bedrooms_min?: number;
  bedrooms_max?: number;
  bathrooms_min?: number;
  bathrooms_max?: number;
  size_min_m2?: number;
  size_max_m2?: number;
  price_min?: number;
  price_max?: number;
  price_per_m2_min?: number;
  price_per_m2_max?: number;
  payment_scheme?: string[];
  down_payment_min?: number;
  down_payment_max?: number;
  installment_years_min?: number;
  installment_years_max?: number;
  monthly_payment_min?: number;
  monthly_payment_max?: number;
  finishing?: string[];
  furnished?: boolean;
  delivery_year_min?: number;
  delivery_year_max?: number;
  completion_status?: string[];
  resale?: boolean;
  amenities?: string[];
  developer?: string[];
  platform?: string[];
  location_ids?: number[];
  governorates?: string[];
  cities?: string[];
  compounds?: string[];
  radius_m?: number;
  lat?: number;
  lng?: number;
  q?: string;
  sort?: SortField;
  limit?: number;
  offset?: number;
}

// ---------------------------------------------------------------------------
// Chat envelope (blocks)
// ---------------------------------------------------------------------------

export interface TextBlock {
  type: "text";
  md: string;
}

export interface PropertyCard {
  id: number;
  property_type: string;
  title: string | null;
  size_m2: string | null;
  bedrooms: number | null;
  bathrooms: number | null;
  price_egp: string | null;
  price_per_m2: string | null;
  image_urls: string[];
  amenities: string[];
  compound: string | null;
  city: string | null;
  governorate: string | null;
  listing_count: number;
  href: string | null;
}

export interface PropertiesBlock {
  type: "properties";
  title: string | null;
  items: PropertyCard[];
  total: number;
  query: Record<string, unknown>;
}

export interface ChartBlock {
  type: "chart";
  lib: string;
  title: string | null;
  config: Record<string, unknown>;
}

export interface SurveyQuestion {
  key: string;
  kind: "slider" | "select" | "multi" | "boolean" | "text" | string;
  label: string;
  options: string[];
  min_value: number | null;
  max_value: number | null;
  step: number | null;
  unit: string | null;
  optional: boolean;
  /** Free-text questions (kind="text"): the input's placeholder /
   * pre-fill — the session's standing notes, so the field reminds the
   * user what they already said. */
  placeholder?: string | null;
}

export interface SurveyBlock {
  type: "survey";
  /** Id the resume call echoes. Prefixes name the state machine:
   * `sq_*` — the criteria survey (answers resume a property search);
   * `rq_*` — the report tool's questionnaire (answers resume the
   * report generate leg). Both POST to the same /survey endpoint. */
  id: string;
  prompt: string;
  questions: SurveyQuestion[];
}

export interface CompletedSurveyBlock {
  type: "completed_survey";
  /** The answered survey's id (`sq_*` / `rq_*`). */
  survey_id: string;
  /** Which state machine answered: "criteria" | "report". */
  kind: string;
  /** The survey's prompt line (header copy). */
  prompt: string;
  /** {question key → answer value} — the as-answered payload. */
  answers: Record<string, unknown>;
}

export interface ReportBlock {
  type: "report";
  report_id: string | null;
  title: string | null;
  md: string;
  pdf_url: string | null;
}

export type ChatBlock =
  | TextBlock
  | PropertiesBlock
  | ChartBlock
  | SurveyBlock
  | CompletedSurveyBlock
  | ReportBlock;

export interface UsageBlock {
  model: string | null;
  provider: string | null;
  ms: number;
  blocks: number;
  tool_calls: number;
  llm_calls: number;
}

export interface ChatEnvelope {
  version: number;
  session_id: string;
  message_id: number | null;
  blocks: ChatBlock[];
  usage: UsageBlock;
  created_at: string | null;
}

export interface ToolEvent {
  tool: string;
  status: "ok" | "error" | "quota_exceeded" | "skipped" | string;
  ms: number;
  /** For multi-chart turns: which chart of the request this event
   * tracks (1-based, present only on repeated chart_gen events). */
  chart?: number;
}

// ---------------------------------------------------------------------------
// Chat sessions & quota
// ---------------------------------------------------------------------------

export interface ChatSessionInfo {
  id: string;
  created_at: string | null;
  last_active_at: string | null;
}

export interface ChatQuota {
  user_key: string;
  remaining: Record<string, { hour?: number; day?: number } & Record<string, number>>;
  limits: {
    messages_per_hour: number;
    messages_per_day: number;
    sessions_per_day: number;
    uploads_per_day: number;
    report_downloads_per_day: number;
    reports_per_day: number;
  };
}

export interface ChatHistoryMessage {
  id: number;
  session_id: string;
  role: "user" | "assistant";
  content: string;
  blocks: ChatBlock[] | null;
  attached_files: { key: string; ext: string; size_bytes: number | null }[] | null;
  created_at: string;
}
