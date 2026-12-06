/**
 * The map view — Leaflet + OSM tiles, GeoJSON features from
 * /properties/map as price pins, compound boundary polygons when a
 * single compound is selected, and a graceful empty state.
 *
 * The backend already resolves each property to exact coordinates or
 * its compound's centroid (ETL backfill), so every feature that arrives
 * is plottable; features without geometry are excluded server-side.
 */
import { useEffect, useMemo, useRef } from "react";
import { MapContainer, Marker, Popup, TileLayer, Tooltip, useMap } from "react-leaflet";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import type { MapResponse, PropertyFilters } from "../types/api";
import { formatMoneyShort, formatM2, vocabLabel, bedBath } from "../lib/format";
import { fetchBoundary } from "../api/client";

const CAIRO: [number, number] = [30.0444, 31.2357];

/** A price pill marker built from divIcon. */
function pricePin(price: string | null, active: boolean) {
  return L.divIcon({
    className: "",
    html: `<div class="aq-pin ${active ? "aq-pin-active" : ""}">${price ? formatMoneyShort(price) : "?"}</div>`,
    iconSize: [0, 0],
    iconAnchor: [0, 0],
  });
}

function FitBounds({ features }: { features: MapResponse["features"] }) {
  const map = useMap();
  const first = useRef(true);
  useEffect(() => {
    if (features.length === 0) return;
    const pts = features
      .filter((f) => f.geometry)
      .map((f) => [f.geometry!.coordinates[1], f.geometry!.coordinates[0]]) as [number, number][];
    if (pts.length === 0) return;
    if (first.current && pts.length > 0) {
      map.fitBounds(L.latLngBounds(pts).pad(0.15), { animate: false });
      first.current = false;
    }
  }, [features, map]);
  return null;
}

interface Props {
  mapData: MapResponse | null;
  loading: boolean;
  filters: PropertyFilters;
  selectedId: number | null;
  onSelect: (id: number | null) => void;
}

export function MapView({ mapData, loading, filters, selectedId, onSelect }: Props) {
  const features = mapData?.features ?? [];
  const total = mapData?.total ?? 0;
  const unlocatedNote = total > features.length;

  // Load the boundary polygon when exactly one compound is selected.
  const compound = filters.compounds?.length === 1 ? filters.compounds[0] : null;
  const boundary = useCompoundBoundary(compound, filters);

  return (
    <div className="relative h-full w-full">
      <MapContainer
        center={CAIRO}
        zoom={11}
        className="h-full w-full"
        scrollWheelZoom
        preferCanvas
        zoomControl
      >
        <TileLayer
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
          maxZoom={19}
        />

        {boundary && (
          <BoundaryLayer geojson={boundary} />
        )}

        {features.map((f) =>
          f.geometry ? (
            <Marker
              key={f.id}
              position={[f.geometry.coordinates[1], f.geometry.coordinates[0]]}
              icon={pricePin(f.properties.price_egp, selectedId === f.id)}
              eventHandlers={{ click: () => onSelect(f.id) }}
            >
              <Tooltip direction="top" offset={[0, -8]} opacity={1} className="!border-0 !bg-transparent !shadow-none">
                <PopupContent
                  id={f.id}
                  type={f.properties.property_type}
                  price={f.properties.price_egp}
                  beds={f.properties.bedrooms}
                  baths={f.properties.bathrooms}
                  size={f.properties.size_m2}
                  compound={f.properties.compound}
                  city={f.properties.city}
                  onSelect={onSelect}
                />
              </Tooltip>
              <Popup>
                <PopupContent
                  id={f.id}
                  type={f.properties.property_type}
                  price={f.properties.price_egp}
                  beds={f.properties.bedrooms}
                  baths={f.properties.bathrooms}
                  size={f.properties.size_m2}
                  compound={f.properties.compound}
                  city={f.properties.city}
                  onSelect={onSelect}
                />
              </Popup>
            </Marker>
          ) : null,
        )}

        <FitBounds features={features} />
      </MapContainer>

      {/* status overlays */}
      <div className="pointer-events-none absolute left-1/2 top-3 z-[500] -translate-x-1/2">
        {loading ? (
          <div className="pointer-events-auto flex items-center gap-2 rounded-full border border-line bg-surface/95 px-3 py-1.5 text-xs font-medium text-muted shadow-lg backdrop-blur">
            <span className="inline-block h-2 w-2 animate-pulse rounded-full bg-accent" />
            Searching…
          </div>
        ) : total === 0 ? (
          <div className="pointer-events-auto rounded-full border border-line bg-surface/95 px-3 py-1.5 text-xs text-muted shadow-lg backdrop-blur">
            No located matches — try widening the filters
          </div>
        ) : (
          <div className="pointer-events-auto rounded-full border border-line bg-surface/95 px-3 py-1.5 text-xs text-muted shadow-lg backdrop-blur">
            {features.length.toLocaleString()} pin{features.length === 1 ? "" : "s"} on map
            {unlocatedNote && (
              <span className="text-faint"> · {total.toLocaleString()} located matches total</span>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

function PopupContent(props: {
  id: number;
  type: string;
  price: string | null;
  beds: number | null;
  baths: number | null;
  size: string | null;
  compound: string | null;
  city: string | null;
  onSelect: (id: number | null) => void;
}) {
  return (
    <div className="min-w-40">
      <div className="flex items-baseline justify-between gap-3">
        <span className="text-[11px] font-semibold uppercase tracking-wide text-muted">
          {vocabLabel(props.type)}
        </span>
        {props.price && (
          <span className="text-sm font-bold tabular-nums text-accent">
            {formatMoneyShort(props.price)}
          </span>
        )}
      </div>
      <p className="mt-0.5 text-xs text-muted">
        {props.compound ?? props.city ?? "—"}
      </p>
      <p className="mt-1 text-xs text-faint">
        {bedBath(props.beds, props.baths)}
        {props.size && ` · ${formatM2(props.size)}`}
      </p>
      <button
        type="button"
        className="btn-primary mt-2 w-full !py-1.5 text-xs"
        onClick={() => props.onSelect(props.id)}
      >
        View details
      </button>
    </div>
  );
}

/** Fetch + memo the boundary polygon for the selected compound. */
function useCompoundBoundary(compound: string | null, filters: PropertyFilters) {
  const cacheRef = useRef(new Map<string, Record<string, unknown> | null>());

  // Derive from filters: we need the location id, which the filters don't
  // carry (they carry names). The boundary fetch needs an id, so we look
  // it up via the compounds → id path only when the caller passes one.
  const boundaryId = useMemo(() => (filters as { _boundaryId?: number })._boundaryId ?? null, [filters]);

  useEffect(() => {
    if (!compound || !boundaryId) return;
    if (cacheRef.current.has(compound)) return;
    fetchBoundary(boundaryId)
      .then((b) => cacheRef.current.set(compound, b.geometry))
      .catch(() => cacheRef.current.set(compound, null));
  }, [compound, boundaryId]);

  const cached = compound ? cacheRef.current.get(compound) : undefined;
  return cached === undefined ? null : cached;
}

import { GeoJSON } from "react-leaflet";

function BoundaryLayer({ geojson }: { geojson: Record<string, unknown> }) {
  const data = useMemo(() => {
    // Wrap raw geometry in a Feature for the GeoJSON layer.
    if (geojson.type === "Feature") return geojson as unknown as GeoJSON.Feature;
    return { type: "Feature", geometry: geojson, properties: {} } as unknown as GeoJSON.Feature;
  }, [geojson]);
  return (
    <GeoJSON
      data={data}
      style={() => ({
        color: "var(--accent)",
        weight: 2,
        fillColor: "var(--accent)",
        fillOpacity: 0.08,
        dashArray: "6 4",
      })}
    />
  );
}
