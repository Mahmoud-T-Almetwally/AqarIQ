/**
 * Display helpers — money (exact strings → formatted EGP), vocabulary
 * labels (canonical keys → human labels), and misc formatting.
 */

// -- money --------------------------------------------------------------------

/** Exact string money → "5.4M" / "1.2B" style short form (EGP). */
export function formatMoneyShort(value: string | null | undefined): string {
  const n = Number(value);
  if (!value || Number.isNaN(n)) return "—";
  if (n >= 1_000_000_000) return `${trim(n / 1_000_000_000)}B`;
  if (n >= 1_000_000) return `${trim(n / 1_000_000)}M`;
  if (n >= 1_000) return `${trim(n / 1_000)}K`;
  return n.toLocaleString("en-US");
}

function trim(n: number): string {
  const s = n >= 100 ? n.toFixed(0) : n >= 10 ? n.toFixed(1) : n.toFixed(2);
  return s.replace(/\.0+$/, "").replace(/(\.\d*?)0+$/, "$1");
}

/** Exact string money → full locale form "5,400,000". */
export function formatMoneyFull(value: string | null | undefined): string {
  const n = Number(value);
  if (!value || Number.isNaN(n)) return "—";
  return n.toLocaleString("en-US", { maximumFractionDigits: 0 });
}

/** EGP/m² → "18.5K" per meter. */
export function formatPerM2(value: string | null | undefined): string {
  const n = Number(value);
  if (!value || Number.isNaN(n)) return "—";
  return `${formatMoneyShort(value)}/m²`;
}

// -- vocabulary labels ----------------------------------------------------------

/** Canonical vocabulary keys → human labels. Keys not in the map render
 * title-cased with underscores → spaces (e.g. "twin_house" → "Twin House"). */
const LABELS: Record<string, string> = {
  // property types
  apartment: "Apartment",
  studio: "Studio",
  duplex: "Duplex",
  penthouse: "Penthouse",
  loft: "Loft",
  chalet: "Chalet",
  roof: "Roof",
  cabin: "Cabin",
  villa: "Villa",
  twin_house: "Twin House",
  townhouse: "Townhouse",
  family_house: "Family House",
  hotel_apartment: "Hotel Apartment",
  administrative: "Administrative",
  medical: "Medical",
  retail: "Retail",
  office: "Office",
  building: "Building",
  land: "Land",
  // finishing
  core_and_shell: "Core & Shell",
  semi_finished: "Semi Finished",
  finished: "Finished",
  finished_furnished: "Finished & Furnished",
  finished_ultra: "Ultra Finished",
  flexi: "Flexi",
  white_box: "White Box",
  // completion status
  off_plan_primary: "Off-Plan (Primary)",
  completed_primary: "Completed (Primary)",
  off_plan: "Off-Plan",
  ready: "Ready",
  // payment
  cash: "Cash",
  installments: "Installments",
  cash_or_installments: "Cash or Installments",
  monthly: "Monthly",
  quarterly: "Quarterly",
  semi_annually: "Semi-Annually",
  annually: "Annually",
  // platforms
  nawy: "Nawy",
  property_finder: "PropertyFinder",
  // price bands
  "0-1m": "Under 1M",
  "1m-2.5m": "1M – 2.5M",
  "2.5m-5m": "2.5M – 5M",
  "5m-10m": "5M – 10M",
  "10m-20m": "10M – 20M",
  "20m-50m": "20M – 50M",
  "50m-100m": "50M – 100M",
  "100m+": "100M+",
  // sort
  relevance: "Relevance",
  price_asc: "Price ↑",
  price_desc: "Price ↓",
  size_asc: "Size ↑",
  size_desc: "Size ↓",
  newest: "Newest",
  delivery_asc: "Delivery ↑",
  delivery_desc: "Delivery ↓",
  price_per_m2_asc: "EGP/m² ↑",
  price_per_m2_desc: "EGP/m² ↓",
  distance: "Distance",
  // amenities (subset that benefits from custom copy; the rest title-case)
  shared_pool: "Shared Pool",
  private_pool: "Private Pool",
  children_pool: "Children's Pool",
  shared_gym: "Shared Gym",
  private_gym: "Private Gym",
  shared_spa: "Shared Spa",
  private_garden: "Private Garden",
  shared_garden: "Shared Garden",
  builtin_wardrobe: "Built-in Wardrobe",
  kitchen_appliances: "Kitchen Appliances",
  kitchen_cabinets: "Kitchen Cabinets",
  ac: "A/C",
  parking: "Parking",
  ev_charging: "EV Charging",
  nanny_room: "Nanny Room",
  driver_room: "Driver Room",
  dressing_room: "Dressing Room",
  laundry_room: "Laundry Room",
  living_room: "Living Room",
  study: "Study",
  storage_room: "Storage Room",
  service_elevator: "Service Elevator",
  first_row: "First Row",
  second_row: "Second Row",
  third_row: "Third Row",
  fourth_row: "Fourth Row",
  fifth_row: "Fifth Row",
  sea_view: "Sea View",
  lagoon_view: "Lagoon View",
  pool_view: "Pool View",
  garden_view: "Garden View",
  no_sea_view: "No Sea View",
  view_landmark: "Landmark View",
  view_water: "Water View",
  has_roof: "Has Roof",
  jogging_trail: "Jogging Trail",
  bicycle_lanes: "Bicycle Lanes",
  barbecue_area: "BBQ Area",
  business_hub: "Business Hub",
  commercial_strip: "Commercial Strip",
  food_court: "Food Court",
  medical_center: "Medical Center",
  sports: "Sports Courts",
  schools: "Schools",
  mosque: "Mosque",
  concierge: "Concierge",
  accessible: "Accessible",
  double_glazed: "Double Glazed",
  solar_panels: "Solar Panels",
  clubhouse: "Clubhouse",
  elevator: "Elevator",
  lobby: "Lobby",
  terrace: "Terrace",
  // markers
  ivilla: "iVilla",
  palace: "Palace",
  bulk_sale_unit: "Bulk Sale",
  full_floor: "Full Floor",
  furnished_partial: "Partly Furnished",
};

export function vocabLabel(key: string | number | null | undefined): string {
  if (key === null || key === undefined) return "—";
  const s = String(key);
  return LABELS[s] ?? s.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

// -- misc -------------------------------------------------------------------------

export function formatM2(value: string | null | undefined): string {
  const n = Number(value);
  if (!value || Number.isNaN(n)) return "—";
  return `${n.toLocaleString("en-US", { maximumFractionDigits: 0 })} m²`;
}

export function locationName(loc: {
  compound: string | null;
  city: string | null;
  governorate: string | null;
}): string {
  return loc.compound ?? loc.city ?? loc.governorate ?? "—";
}

export function bedBath(beds: number | null, baths: number | null): string {
  const parts: string[] = [];
  if (beds !== null && beds !== undefined) parts.push(`${beds} bed`);
  if (baths !== null && baths !== undefined) parts.push(`${baths} bath`);
  return parts.join(" · ") || "—";
}

export function formatNumber(n: number): string {
  return n.toLocaleString("en-US");
}

export function formatMonth(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleDateString("en-US", { month: "short", year: "numeric" });
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString("en-US", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

/** Query params object (from a properties block) → browse URL. */
export function queryObjectToSearch(obj: Record<string, unknown>): string {
  const params = new URLSearchParams();
  for (const [k, v] of Object.entries(obj)) {
    if (v === null || v === undefined || v === "") continue;
    if (Array.isArray(v)) {
      for (const item of v) params.append(k, String(item));
    } else {
      params.append(k, String(v));
    }
  }
  return params.toString();
}
