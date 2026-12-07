/**
 * The filter sidebar — every search knob of the read API, shared by the
 * map and rows views. On desktop it floats over the map inside a panel;
 * on mobile the same component renders inside a swipe-up bottom sheet.
 *
 * Facet counts (disjunctive: computed without each facet's own filter)
 * annotate the choices; price slider bounds come from /price-stats.
 */
import { useEffect, useMemo, useState } from "react";
import type {
  FacetsResponse,
  LocationTreeResponse,
  MetaResponse,
  PriceStats,
  PropertyFilters,
} from "../types/api";
import { formatMoneyShort, vocabLabel } from "../lib/format";
import { IconChevronDown, IconSearch, IconX } from "./icons";
import { searchLocations } from "../api/client";
import type { LocationAutocompleteItem } from "../types/api";

// Fallback vocabularies when /meta is unreachable (backend asleep).
const FALLBACK_TYPES = [
  "apartment", "villa", "townhouse", "twin_house", "duplex", "penthouse",
  "studio", "chalet", "roof", "cabin", "family_house", "hotel_apartment",
  "administrative", "medical", "retail", "office", "building", "land", "loft",
];
const FALLBACK_FINISHING = [
  "finished", "semi_finished", "core_and_shell", "finished_furnished",
  "finished_ultra", "flexi", "white_box",
];
const FALLBACK_AMENITIES = [
  "shared_pool", "private_pool", "shared_gym", "private_garden", "parking",
  "elevator", "ac", "nanny_room", "sea_view", "lagoon_view", "clubhouse",
  "kitchen_appliances", "security",
];

interface Props {
  filters: PropertyFilters;
  onChange: (next: PropertyFilters) => void;
  onClear: () => void;
  facets: FacetsResponse | null;
  priceStats: PriceStats | null;
  meta: MetaResponse | null;
  tree: LocationTreeResponse | null;
  activeCount: number;
}

type SectionKey = "type" | "price" | "rooms" | "state" | "location" | "more";

export function FilterControls({
  filters,
  onChange,
  onClear,
  facets,
  priceStats,
  meta,
  tree,
  activeCount,
}: Props) {
  const types = meta?.vocabularies.property_type ?? FALLBACK_TYPES;
  const finishings = meta?.vocabularies.finishing ?? FALLBACK_FINISHING;
  const amenities = useMemo(
    () => meta?.vocabularies.amenities ?? FALLBACK_AMENITIES,
    [meta],
  );

  const [open, setOpen] = useState<Record<SectionKey, boolean>>({
    type: true,
    price: true,
    rooms: false,
    state: false,
    location: true,
    more: false,
  });
  const toggle = (k: SectionKey) => setOpen((o) => ({ ...o, [k]: !o[k] }));

  const patch = (p: Partial<PropertyFilters>) => onChange({ ...filters, ...p });

  const typeFacet = useMemo(() => {
    const map = new Map<string, number>();
    for (const f of facets?.property_type ?? []) {
      if (f.value !== null) map.set(String(f.value), f.count);
    }
    return map;
  }, [facets]);

  return (
    <div className="flex h-full flex-col">
      {/* header */}
      <div className="flex items-center justify-between gap-2 border-b border-line px-4 py-3">
        <h2 className="text-sm font-semibold">Filters</h2>
        {activeCount > 0 && (
          <button type="button" className="text-xs font-medium text-accent hover:underline" onClick={onClear}>
            Clear all ({activeCount})
          </button>
        )}
      </div>

      <div className="scroll-thin flex-1 overflow-y-auto overscroll-contain px-4 py-3">
        {/* free text */}
        <div className="relative mb-4">
          <IconSearch size={15} className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-faint" />
          <input
            className="input pl-9"
            placeholder="Search — try شقة القاهرة الجديدة"
            defaultValue={filters.q ?? ""}
            key={filters.q ?? ""}
            onBlur={(e) => patch(e.target.value.trim() ? { q: e.target.value.trim() } : { q: undefined })}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                const v = (e.target as HTMLInputElement).value.trim();
                patch(v ? { q: v } : { q: undefined });
              }
            }}
          />
          {filters.q && (
            <button
              type="button"
              className="absolute right-2 top-1/2 -translate-y-1/2 rounded p-1 text-faint hover:text-ink"
              onClick={() => patch({ q: undefined })}
              aria-label="Clear search text"
            >
              <IconX size={13} />
            </button>
          )}
        </div>

        {/* location */}
        <Section title="Location" open={open.location} onToggle={() => toggle("location")}>
          <LocationPicker filters={filters} patch={patch} tree={tree} />
        </Section>

        {/* property type */}
        <Section
          title="Property type"
          open={open.type}
          onToggle={() => toggle("type")}
          hint={filters.property_type?.length ? `${filters.property_type.length} selected` : undefined}
        >
          <div className="flex flex-wrap gap-1.5">
            {types.map((t) => {
              const selected = filters.property_type?.includes(t) ?? false;
              const count = typeFacet.get(t);
              return (
                <button
                  key={t}
                  type="button"
                  className={`chip cursor-pointer transition-colors ${selected ? "chip-active" : "hover:border-line-strong"}`}
                  onClick={() => {
                    const cur = filters.property_type ?? [];
                    patch({
                      property_type: selected ? cur.filter((x) => x !== t) : [...cur, t],
                    });
                  }}
                >
                  {vocabLabel(t)}
                  {count !== undefined && <span className="text-faint tabular-nums">{count}</span>}
                </button>
              );
            })}
          </div>
        </Section>

        {/* price */}
        <Section title="Price (EGP)" open={open.price} onToggle={() => toggle("price")}>
          <PriceRange filters={filters} patch={patch} priceStats={priceStats} />
        </Section>

        {/* rooms & size */}
        <Section title="Rooms & size" open={open.rooms} onToggle={() => toggle("rooms")}>
          <RangeStepper
            label="Bedrooms"
            minKey="bedrooms_min"
            maxKey="bedrooms_max"
            filters={filters}
            patch={patch}
          />
          <RangeStepper
            label="Bathrooms"
            minKey="bathrooms_min"
            maxKey="bathrooms_max"
            filters={filters}
            patch={patch}
          />
          <div className="mt-3 grid grid-cols-2 gap-2">
            <label className="block">
              <span className="label">Size min (m²)</span>
              <input
                type="number"
                min={0}
                className="input"
                defaultValue={filters.size_min_m2 ?? ""}
                onBlur={(e) => patch({ size_min_m2: numOrUndef(e.target.value) })}
              />
            </label>
            <label className="block">
              <span className="label">Size max (m²)</span>
              <input
                type="number"
                min={0}
                className="input"
                defaultValue={filters.size_max_m2 ?? ""}
                onBlur={(e) => patch({ size_max_m2: numOrUndef(e.target.value) })}
              />
            </label>
          </div>
        </Section>

        {/* finishing & delivery & resale */}
        <Section title="Finishing & delivery" open={open.state} onToggle={() => toggle("state")}>
          <div className="flex flex-wrap gap-1.5">
            {finishings.map((f) => {
              const selected = filters.finishing?.includes(f) ?? false;
              return (
                <button
                  key={f}
                  type="button"
                  className={`chip cursor-pointer ${selected ? "chip-active" : "hover:border-line-strong"}`}
                  onClick={() => {
                    const cur = filters.finishing ?? [];
                    patch({ finishing: selected ? cur.filter((x) => x !== f) : [...cur, f] });
                  }}
                >
                  {vocabLabel(f)}
                </button>
              );
            })}
          </div>

          <div className="mt-3 grid grid-cols-2 gap-2">
            <label>
              <span className="label">Delivery from</span>
              <input
                type="number"
                min={1990}
                max={2100}
                className="input"
                placeholder="2027"
                defaultValue={filters.delivery_year_min ?? ""}
                onBlur={(e) => patch({ delivery_year_min: numOrUndef(e.target.value) })}
              />
            </label>
            <label>
              <span className="label">Delivery to</span>
              <input
                type="number"
                min={1990}
                max={2100}
                className="input"
                placeholder="2030"
                defaultValue={filters.delivery_year_max ?? ""}
                onBlur={(e) => patch({ delivery_year_max: numOrUndef(e.target.value) })}
              />
            </label>
          </div>

          <div className="mt-3 flex flex-wrap gap-1.5">
            <Segmented
              options={[
                { label: "Any", value: "any" },
                { label: "Primary", value: "false" },
                { label: "Resale", value: "true" },
              ]}
              value={
                filters.resale === true ? "true" : filters.resale === false ? "false" : "any"
              }
              onChange={(v) =>
                patch({ resale: v === "any" ? undefined : v === "true" ? true : false })
              }
            />
          </div>
        </Section>

        {/* more: amenities, payment, platform */}
        <Section title="More filters" open={open.more} onToggle={() => toggle("more")}>
          <p className="mb-1.5 text-xs font-medium uppercase tracking-wide text-muted">
            Amenities (all must match)
          </p>
          <div className="flex flex-wrap gap-1.5">
            {amenities.map((a) => {
              const selected = filters.amenities?.includes(a) ?? false;
              return (
                <button
                  key={a}
                  type="button"
                  className={`chip cursor-pointer ${selected ? "chip-active" : "hover:border-line-strong"}`}
                  onClick={() => {
                    const cur = filters.amenities ?? [];
                    patch({ amenities: selected ? cur.filter((x) => x !== a) : [...cur, a] });
                  }}
                >
                  {vocabLabel(a)}
                </button>
              );
            })}
          </div>

          <p className="mb-1.5 mt-4 text-xs font-medium uppercase tracking-wide text-muted">
            Payment
          </p>
          <div className="flex flex-wrap gap-1.5">
            {["cash", "installments", "cash_or_installments"].map((p) => {
              const selected = filters.payment_scheme?.includes(p) ?? false;
              return (
                <button
                  key={p}
                  type="button"
                  className={`chip cursor-pointer ${selected ? "chip-active" : "hover:border-line-strong"}`}
                  onClick={() => {
                    const cur = filters.payment_scheme ?? [];
                    patch({ payment_scheme: selected ? cur.filter((x) => x !== p) : [...cur, p] });
                  }}
                >
                  {vocabLabel(p)}
                </button>
              );
            })}
          </div>

          <p className="mb-1.5 mt-4 text-xs font-medium uppercase tracking-wide text-muted">
            Source platform
          </p>
          <div className="flex flex-wrap gap-1.5">
            {["nawy", "property_finder"].map((p) => {
              const selected = filters.platform?.includes(p) ?? false;
              return (
                <button
                  key={p}
                  type="button"
                  className={`chip cursor-pointer ${selected ? "chip-active" : "hover:border-line-strong"}`}
                  onClick={() => {
                    const cur = filters.platform ?? [];
                    patch({ platform: selected ? cur.filter((x) => x !== p) : [...cur, p] });
                  }}
                >
                  {vocabLabel(p)}
                </button>
              );
            })}
          </div>
        </Section>

        <div className="h-6" />
      </div>
    </div>
  );
}

// -- sub-components ---------------------------------------------------------------

function Section({
  title,
  open,
  onToggle,
  hint,
  children,
}: {
  title: string;
  open: boolean;
  onToggle: () => void;
  hint?: string;
  children: React.ReactNode;
}) {
  return (
    <div className="border-b border-line py-1.5 last:border-0">
      <button
        type="button"
        className="flex w-full items-center justify-between gap-2 rounded px-0.5 py-2 text-left"
        onClick={onToggle}
        aria-expanded={open}
      >
        <span className="text-sm font-medium">{title}</span>
        <span className="flex items-center gap-2">
          {hint && <span className="text-[11px] text-faint">{hint}</span>}
          <IconChevronDown
            size={15}
            className={`text-faint transition-transform ${open ? "" : "-rotate-90"}`}
          />
        </span>
      </button>
      {open && <div className="pb-3">{children}</div>}
    </div>
  );
}

function numOrUndef(raw: string): number | undefined {
  const v = raw.trim();
  if (!v) return undefined;
  const n = Number(v);
  return Number.isNaN(n) ? undefined : n;
}

/** Two numeric inputs (min/max) with a shared label row. */
function RangeStepper({
  label,
  minKey,
  maxKey,
  filters,
  patch,
}: {
  label: string;
  minKey: keyof PropertyFilters;
  maxKey: keyof PropertyFilters;
  filters: PropertyFilters;
  patch: (p: Partial<PropertyFilters>) => void;
}) {
  return (
    <div className="mb-3">
      <span className="label">{label}</span>
      <div className="grid grid-cols-2 gap-2">
        <input
          type="number"
          min={0}
          max={20}
          placeholder="min"
          className="input"
          defaultValue={(filters[minKey] as number | undefined) ?? ""}
          onBlur={(e) => patch({ [minKey]: numOrUndef(e.target.value) } as Partial<PropertyFilters>)}
        />
        <input
          type="number"
          min={0}
          max={20}
          placeholder="max"
          className="input"
          defaultValue={(filters[maxKey] as number | undefined) ?? ""}
          onBlur={(e) => patch({ [maxKey]: numOrUndef(e.target.value) } as Partial<PropertyFilters>)}
        />
      </div>
    </div>
  );
}

function Segmented({
  options,
  value,
  onChange,
}: {
  options: { label: string; value: string }[];
  value: string;
  onChange: (v: string) => void;
}) {
  return (
    <div className="inline-flex rounded-lg border border-line bg-surface-2 p-0.5">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          className={`rounded-md px-3 py-1 text-xs font-medium transition-colors ${
            value === o.value ? "bg-accent text-accent-contrast" : "text-muted hover:text-ink"
          }`}
          onClick={() => onChange(o.value)}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

/** Dual-range price slider with band ticks + numeric fallback. */
function PriceRange({
  filters,
  patch,
  priceStats,
}: {
  filters: PropertyFilters;
  patch: (p: Partial<PropertyFilters>) => void;
  priceStats: PriceStats | null;
}) {
  // Slider bounds: generous fixed range covering the observed market.
  const MIN = 0;
  const MAX = 50_000_000;
  const STEP = 250_000;
  const [lo, setLo] = useState<number>(filters.price_min ?? MIN);
  const [hi, setHi] = useState<number>(filters.price_max ?? MAX);

  useEffect(() => {
    setLo(filters.price_min ?? MIN);
    setHi(filters.price_max ?? MAX);
  }, [filters.price_min, filters.price_max]);

  const commit = (nextLo: number, nextHi: number) => {
    patch({
      price_min: nextLo > MIN ? nextLo : undefined,
      price_max: nextHi < MAX ? nextHi : undefined,
    });
  };

  return (
    <div>
      <div className="flex items-center justify-between text-xs text-muted">
        <span className="tabular-nums">{lo === MIN ? "Any" : formatMoneyShort(String(lo))}</span>
        <span className="tabular-nums">{hi === MAX ? "Any" : formatMoneyShort(String(hi))}</span>
      </div>
      <div className="mt-2 grid grid-cols-2 gap-2 px-0.5">
        <input
          type="range"
          min={MIN}
          max={MAX}
          step={STEP}
          value={lo}
          aria-label="Minimum price"
          onChange={(e) => {
            const v = Math.min(Number(e.target.value), hi - STEP);
            setLo(v);
          }}
          onPointerUp={() => commit(lo, hi)}
          onKeyUp={() => commit(lo, hi)}
        />
        <input
          type="range"
          min={MIN}
          max={MAX}
          step={STEP}
          value={hi}
          aria-label="Maximum price"
          onChange={(e) => {
            const v = Math.max(Number(e.target.value), lo + STEP);
            setHi(v);
          }}
          onPointerUp={() => commit(lo, hi)}
          onKeyUp={() => commit(lo, hi)}
        />
      </div>
      <div className="mt-1.5 grid grid-cols-2 gap-2">
        <input
          type="number"
          min={0}
          step={100000}
          className="input text-xs"
          placeholder="min EGP"
          defaultValue={filters.price_min ?? ""}
          onBlur={(e) => {
            const v = numOrUndef(e.target.value);
            patch({ price_min: v });
            setLo(v ?? MIN);
          }}
        />
        <input
          type="number"
          min={0}
          step={100000}
          className="input text-xs"
          placeholder="max EGP"
          defaultValue={filters.price_max ?? ""}
          onBlur={(e) => {
            const v = numOrUndef(e.target.value);
            patch({ price_max: v });
            setHi(v ?? MAX);
          }}
        />
      </div>
      {priceStats && priceStats.count > 0 && (
        <p className="mt-2 text-[11px] leading-relaxed text-faint">
          {priceStats.count.toLocaleString()} priced matches · median{" "}
          {formatMoneyShort(priceStats.median_price)} · P90 {formatMoneyShort(priceStats.p90_price)}
          {priceStats.min_price && priceStats.max_price && (
            <> · observed {formatMoneyShort(priceStats.min_price)}–{formatMoneyShort(priceStats.max_price)}</>
          )}
        </p>
      )}
    </div>
  );
}

/** Location picker: search typeahead + governorate→city→compound tree. */
function LocationPicker({
  filters,
  patch,
  tree,
}: {
  filters: PropertyFilters;
  patch: (p: Partial<PropertyFilters>) => void;
  tree: LocationTreeResponse | null;
}) {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<LocationAutocompleteItem[] | null>(null);
  const [searching, setSearching] = useState(false);

  useEffect(() => {
    if (query.trim().length < 2) {
      setResults(null);
      return;
    }
    const t = window.setTimeout(() => {
      setSearching(true);
      searchLocations(query.trim(), 6)
        .then((r) => setResults(r))
        .catch(() => setResults(null))
        .finally(() => setSearching(false));
    }, 250);
    return () => window.clearTimeout(t);
  }, [query]);

  const selectedGovernorates = filters.governorates ?? [];
  const selectedCities = filters.cities ?? [];
  const selectedCompounds = filters.compounds ?? [];
  const hasSelection =
    selectedGovernorates.length + selectedCities.length + selectedCompounds.length > 0;

  const toggleGovernorate = (g: string) => {
    patch({
      governorates: selectedGovernorates.includes(g)
        ? selectedGovernorates.filter((x) => x !== g)
        : [...selectedGovernorates, g],
    });
  };
  const toggleCity = (c: string) => {
    patch({
      cities: selectedCities.includes(c)
        ? selectedCities.filter((x) => x !== c)
        : [...selectedCities, c],
    });
  };
  const toggleCompound = (c: string) => {
    patch({
      compounds: selectedCompounds.includes(c)
        ? selectedCompounds.filter((x) => x !== c)
        : [...selectedCompounds, c],
    });
  };

  const applyAutocomplete = (item: LocationAutocompleteItem) => {
    if (item.match_type === "governorate") {
      toggleGovernorate(item.governorate);
    } else if (item.match_type === "city") {
      if (item.city && !selectedCities.includes(item.city)) toggleCity(item.city);
    } else if (item.compound && !selectedCompounds.includes(item.compound)) {
      toggleCompound(item.compound);
    }
    setQuery("");
    setResults(null);
  };

  return (
    <div>
      <div className="relative">
        <IconSearch size={14} className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-faint" />
        <input
          className="input pl-8 text-xs"
          placeholder="Search areas — New Cairo, Sheikh Zayed…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        {searching && (
          <span className="absolute right-3 top-1/2 -translate-y-1/2 text-[10px] text-faint">…</span>
        )}
        {results && results.length > 0 && (
          <div className="absolute z-20 mt-1 w-full overflow-hidden rounded-lg border border-line bg-surface shadow-lg">
            {results.map((r) => (
              <button
                key={r.id}
                type="button"
                className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left text-xs hover:bg-surface-2"
                onClick={() => applyAutocomplete(r)}
              >
                <span className="truncate">
                  {r.compound ?? r.city ?? r.governorate}
                  <span className="text-faint">
                    {" "}
                    · {r.compound ? r.city ?? r.governorate : r.governorate}
                  </span>
                </span>
                <span className="shrink-0 tabular-nums text-faint">{r.property_count}</span>
              </button>
            ))}
          </div>
        )}
      </div>

      {hasSelection && (
        <div className="mt-2 flex flex-wrap gap-1.5">
          {/* One chip per selected value, tagged with the list it lives in:
           * the same name can exist as a city AND as a compound (e.g.
           * "Al Mansoura"), so a chip must only toggle its own list —
           * toggling all three made removing a city re-add the
           * same-named compound. */}
          {selectedGovernorates.map((s) => (
            <button
              key={`gov-${s}`}
              type="button"
              className="chip chip-active cursor-pointer"
              onClick={() => toggleGovernorate(s)}
              title="Remove governorate filter"
            >
              {s} <IconX size={11} />
            </button>
          ))}
          {selectedCities.map((s) => (
            <button
              key={`city-${s}`}
              type="button"
              className="chip chip-active cursor-pointer"
              onClick={() => toggleCity(s)}
              title="Remove city filter"
            >
              {s} <IconX size={11} />
            </button>
          ))}
          {selectedCompounds.map((s) => (
            <button
              key={`cmp-${s}`}
              type="button"
              className="chip chip-active cursor-pointer"
              onClick={() => toggleCompound(s)}
              title="Remove compound filter"
            >
              {s} <IconX size={11} />
            </button>
          ))}
        </div>
      )}

      <div className="scroll-thin mt-2 max-h-52 overflow-y-auto pr-1">
        {!tree && (
          <p className="py-2 text-[11px] text-faint">
            Location tree unavailable — use the search above.
          </p>
        )}
        {tree?.governorates.map((gov) => {
          const govOpen = selectedGovernorates.includes(gov.governorate) || selectedCities.length > 0 || selectedCompounds.length > 0;
          return (
            <details key={gov.governorate} open={govOpen} className="group">
              <summary className="flex cursor-pointer list-none items-center justify-between py-1.5 text-xs font-medium hover:text-accent [&::-webkit-details-marker]:hidden">
                <span className="flex items-center gap-1.5">
                  <IconChevronDown size={12} className="text-faint transition-transform group-open:rotate-0" />
                  {gov.governorate}
                </span>
                <span className="tabular-nums text-faint">{gov.property_count}</span>
              </summary>
              <div className="ml-4 border-l border-line pl-2">
                {gov.cities.map((city) => (
                  <div key={city.city ?? city.location_id} className="py-0.5">
                    <button
                      type="button"
                      className={`flex w-full items-center justify-between rounded px-1.5 py-1 text-left text-xs hover:bg-surface-2 ${
                        city.city && selectedCities.includes(city.city) ? "text-accent" : ""
                      }`}
                      onClick={() => city.city && toggleCity(city.city)}
                    >
                      <span>{city.city ?? "—"}</span>
                      <span className="tabular-nums text-faint">{city.property_count}</span>
                    </button>
                    {city.compounds.length > 0 && (
                      <div className="ml-3">
                        {city.compounds.map((c) => (
                          <button
                            key={c.id}
                            type="button"
                            className={`flex w-full items-center justify-between rounded px-1.5 py-0.5 text-left text-[11px] text-muted hover:bg-surface-2 hover:text-ink ${
                              selectedCompounds.includes(c.compound) ? "text-accent" : ""
                            }`}
                            onClick={() => toggleCompound(c.compound)}
                          >
                            <span className="truncate">{c.compound}</span>
                            <span className="ml-2 shrink-0 tabular-nums text-faint">{c.property_count}</span>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </details>
          );
        })}
      </div>
    </div>
  );
}
