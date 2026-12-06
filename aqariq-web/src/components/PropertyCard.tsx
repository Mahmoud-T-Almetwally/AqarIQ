/** Property card — the shared unit of the rows view, map popups and the
 * chat carousel (chat cards map onto the same shape). */
import type { PropertySummary } from "../types/api";
import { bedBath, formatM2, formatMoneyShort, formatPerM2, vocabLabel } from "../lib/format";
import { IconBed, IconBuilding, IconLayers } from "./icons";

interface Props {
  property: PropertySummary;
  onSelect?: (id: number) => void;
  compact?: boolean;
}

const TYPE_EMOJI: Record<string, string> = {
  apartment: "🏢",
  villa: "🏡",
  townhouse: "🏘️",
  twin_house: "🏘️",
  chalet: "🏖️",
  studio: "🛏️",
  land: "📐",
  office: "💼",
  retail: "🏬",
};

export function PropertyCard({ property, onSelect, compact = false }: Props) {
  const img = property.image_urls?.[0];
  const priceLabel = property.price_egp ? `${formatMoneyShort(property.price_egp)} EGP` : null;

  return (
    <button
      type="button"
      onClick={() => onSelect?.(property.id)}
      className="card group block w-full overflow-hidden text-left transition-all hover:border-accent/40 hover:shadow-lg"
      aria-label={property.title}
    >
      <div className={`relative w-full overflow-hidden bg-surface-2 ${compact ? "h-28" : "h-36"}`}>
        {img ? (
          <img
            src={img}
            alt=""
            loading="lazy"
            referrerPolicy="no-referrer"
            className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-[1.03]"
            onError={(e) => {
              (e.target as HTMLImageElement).style.display = "none";
            }}
          />
        ) : (
          <div className="grid h-full w-full place-items-center text-3xl opacity-40">
            {TYPE_EMOJI[property.property_type] ?? "🏠"}
          </div>
        )}
        <span className="absolute left-2 top-2 rounded-md bg-bg/85 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-muted backdrop-blur">
          {vocabLabel(property.property_type)}
        </span>
        {property.resale && (
          <span className="absolute right-2 top-2 rounded-md bg-amber-500/90 px-1.5 py-0.5 text-[10px] font-semibold uppercase text-white">
            Resale
          </span>
        )}
      </div>

      <div className="p-3">
        <div className="flex items-baseline justify-between gap-2">
          <span className="truncate text-[13px] font-medium text-muted">
            {property.location.compound ?? property.location.city ?? property.location.governorate ?? "—"}
          </span>
          {priceLabel && (
            <span className="shrink-0 text-[15px] font-bold tabular-nums text-accent">
              {priceLabel}
            </span>
          )}
        </div>

        <p className="mt-0.5 line-clamp-1 text-[13px] text-muted">{property.title}</p>

        <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-faint">
          <span className="inline-flex items-center gap-1">
            <IconBed size={12} /> {bedBath(property.bedrooms, property.bathrooms)}
          </span>
          {property.size_m2 && (
            <span className="inline-flex items-center gap-1">
              <IconBuilding size={12} /> {formatM2(property.size_m2)}
            </span>
          )}
          {property.price_per_m2 && (
            <span className="tabular-nums">{formatPerM2(property.price_per_m2)}</span>
          )}
        </div>

        {!compact && (
          <div className="mt-2 flex items-center justify-between gap-2 border-t border-line pt-2 text-[11px] text-faint">
            <span className="inline-flex items-center gap-1">
              <IconLayers size={11} />
              {property.listing_count > 0
                ? `${property.listing_count} listing${property.listing_count > 1 ? "s" : ""}`
                : "—"}
            </span>
            {property.delivery_year && <span>Delivery {property.delivery_year}</span>}
            {property.finishing && <span>{vocabLabel(property.finishing)}</span>}
          </div>
        )}
      </div>
    </button>
  );
}
