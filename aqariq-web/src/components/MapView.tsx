/**
 * The map view — Leaflet with theme-aware CARTO tiles (dark_all in dark
 * mode, light_all in light), every located property as a simple themed
 * dot, and compound areas as polygon overlays: when the result set is
 * stacked on a compound centroid (the ETL backfills centroid coordinates
 * for coordinate-less units) or a single compound is selected, the
 * compound's boundary polygon is drawn — falling back to a small accent
 * rectangle around the centroid when the compound has no stored polygon.
 *
 * The backend already resolves each property to exact coordinates or
 * its compound's centroid, so every feature that arrives is plottable;
 * features without geometry are excluded server-side.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import {
  GeoJSON,
  MapContainer,
  Marker,
  Rectangle,
  TileLayer,
  Tooltip,
  useMap,
  ZoomControl,
} from "react-leaflet";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import type { MapResponse, PropertyFilters } from "../types/api";
import { formatM2, formatMoneyShort, vocabLabel, bedBath } from "../lib/format";
import { fetchBoundary, searchLocations } from "../api/client";
import { useResolvedTheme } from "../theme";

const CAIRO: [number, number] = [30.0444, 31.2357];

/** Theme-aware basemaps — Esri's gray canvas tiles (key-free, unlike
 * CARTO's basemaps which now watermark anonymous requests). The standard
 * OSM raster is light-only; the dark gray canvas keeps the map in step
 * with the page instead of glowing white in dark mode. Each theme is a
 * Base layer (geometry) plus its transparent Reference layer (labels). */
const TILESETS = {
  light: {
    base: "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
    labels:
      "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
    attribution:
      'Tiles &copy; <a href="https://www.esri.com/">Esri</a> · data &copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
  },
  dark: {
    base: "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
    labels:
      "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
    attribution:
      'Tiles &copy; <a href="https://www.esri.com/">Esri</a> · data &copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
  },
} as const;

/** A simple themed dot marker (divIcon) — price pills replaced by a
 * plain accent dot; details live in the hover tooltip and the drawer. */
function dotIcon(active: boolean) {
  return L.divIcon({
    className: "",
    html: `<span class="aq-dot${active ? " aq-dot-active" : ""}"></span>`,
    iconSize: [12, 12],
    iconAnchor: [6, 6],
  });
}

/** Read a design token as a concrete color — SVG/canvas renderers (the
 * GeoJSON/Rectangle layers run on the canvas renderer below) cannot
 * consume `var(--)` references, so resolve them per theme. */
function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/** Points covering a compound area overlay: the boundary polygon's
 * coordinate bbox when there is one, else the fallback centroid. */
function overlayExtentPoints(overlays: CompoundOverlay[]): [number, number][] {
  const pts: [number, number][] = [];
  const walk = (coords: unknown) => {
    if (!Array.isArray(coords)) return;
    if (typeof coords[0] === "number" && typeof coords[1] === "number") {
      pts.push([coords[1] as number, coords[0] as number]);
      return;
    }
    for (const c of coords) walk(c);
  };
  for (const o of overlays) {
    if (o.geometry) walk(o.geometry.coordinates);
    else if (o.centroid) pts.push(o.centroid);
  }
  return pts;
}

function FitBounds({
  features,
  extra,
  overlaysReady,
}: {
  features: MapResponse["features"];
  extra: [number, number][];
  overlaysReady: boolean;
}) {
  const map = useMap();
  const fitted = useRef(false);
  useEffect(() => {
    if (fitted.current) return;
    const pts = features
      .filter((f) => f.geometry)
      .map((f) => [f.geometry!.coordinates[1], f.geometry!.coordinates[0]] as [number, number]);
    if (pts.length === 0 && extra.length === 0) return;
    if (!overlaysReady) return; // one fit, outlines included: features
    // stacked on a compound centroid alone would zoom to max and push
    // the compound's outline out of frame — and a second fit afterwards
    // leaves vector paths drawn at the pre-fit zoom.
    fitted.current = true;
    map.fitBounds(L.latLngBounds(pts.concat(extra)).pad(0.15), { animate: false });
  }, [features, extra, overlaysReady, map]);
  return null;
}

// -- compound area overlays ------------------------------------------------------

interface CompoundOverlay {
  name: string;
  /** Boundary polygon geometry, or null when the compound has none. */
  geometry: Record<string, unknown> | null;
  /** Fallback anchor when there is no polygon: the stacked centroid. */
  centroid: [number, number] | null;
  count: number;
}

/** One resolved boundary (or null) per compound name, cached for the
 * component's life. The map features carry compound *names*, not ids,
 * so the id is resolved through the location search endpoint. */
function useBoundaryResolver() {
  const cacheRef = useRef(new Map<string, Promise<Record<string, unknown> | null>>());
  return (name: string) => {
    let p = cacheRef.current.get(name);
    if (!p) {
      p = searchLocations(name, 5)
        .then((results) => {
          const hit = results.find(
            (r) => (r.compound ?? "").toLowerCase() === name.toLowerCase(),
          );
          return hit ? fetchBoundary(hit.id).then((b) => b.geometry) : null;
        })
        .catch(() => null);
      cacheRef.current.set(name, p);
    }
    return p;
  };
}

/** Compounds worth drawing as areas: those whose matches all sit on the
 * exact same point (centroid backfill → one dot hiding dozens of units)
 * — capped to the five biggest so the map doesn't fan out fetches. */
function useStackedCompounds(features: MapResponse["features"]) {
  return useMemo(() => {
    const byCompound = new Map<
      string,
      { points: Set<string>; sum: [number, number]; count: number }
    >();
    for (const f of features) {
      if (!f.geometry || !f.properties.compound) continue;
      const name = f.properties.compound;
      const lat = f.geometry.coordinates[1];
      const lng = f.geometry.coordinates[0];
      let e = byCompound.get(name);
      if (!e) {
        e = { points: new Set(), sum: [0, 0], count: 0 };
        byCompound.set(name, e);
      }
      e.points.add(`${lat.toFixed(5)}:${lng.toFixed(5)}`);
      e.sum = [e.sum[0] + lat, e.sum[1] + lng];
      e.count++;
    }
    return [...byCompound.entries()]
      .filter(([, e]) => e.count >= 3 && e.points.size === 1)
      .sort((a, b) => b[1].count - a[1].count)
      .slice(0, 5)
      .map(([name, e]) => ({
        name,
        centroid: [e.sum[0] / e.count, e.sum[1] / e.count] as [number, number],
        count: e.count,
      }));
  }, [features]);
}

/** Mean position of a compound's features — the rectangle fallback
 * anchor for a selected compound whose units have exact coordinates. */
function compoundCentroid(
  features: MapResponse["features"],
  name: string,
): [number, number] | null {
  let lat = 0;
  let lng = 0;
  let n = 0;
  for (const f of features) {
    if (!f.geometry || f.properties.compound !== name) continue;
    lat += f.geometry.coordinates[1];
    lng += f.geometry.coordinates[0];
    n++;
  }
  return n > 0 ? [lat / n, lng / n] : null;
}

/**
 * Compound areas to draw: the single selected compound (when filtering
 * by exactly one) plus stacked-centroid compounds. Each resolves to the
 * compound's boundary polygon, or null for the rectangle fallback.
 * `resolved` flips true once the batch settles (immediately when there
 * are no candidate compounds) so the map can do one initial fit over
 * features + outlines together.
 */
function useCompoundOverlays(
  features: MapResponse["features"],
  selectedCompound: string | null,
): { overlays: CompoundOverlay[]; resolved: boolean } {
  const stacked = useStackedCompounds(features);
  const resolveBoundary = useBoundaryResolver();

  const names = useMemo(() => {
    const set = new Set<string>(stacked.map((c) => c.name));
    if (selectedCompound) set.add(selectedCompound);
    return [...set];
  }, [stacked, selectedCompound]);

  // The current batch: names to resolve + the stacked clusters that
  // feed the fallback centroids. State from an older batch reads as
  // unresolved (derived in render — no reset setState needed).
  const batchKey = useMemo(() => JSON.stringify([names, stacked]), [names, stacked]);
  const [state, setState] = useState<{ key: string; overlays: CompoundOverlay[] }>({
    key: "",
    overlays: [],
  });

  useEffect(() => {
    let alive = true;
    Promise.all(
      names.map((name) =>
        resolveBoundary(name).then((geometry) => {
          const cluster = stacked.find((c) => c.name === name);
          return {
            name,
            geometry,
            centroid: cluster?.centroid ?? compoundCentroid(features, name),
            count: cluster?.count ?? 0,
          } satisfies CompoundOverlay;
        }),
      ),
    ).then((o) => {
      if (alive) setState({ key: batchKey, overlays: o });
    });
    return () => {
      alive = false;
    };
    // features/resolveBoundary excluded on purpose: `stacked`/`names`/
    // `batchKey` already change when features do; the resolver is stable.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [names, stacked, batchKey]);

  return state.key === batchKey
    ? { overlays: state.overlays, resolved: true }
    : { overlays: [], resolved: false };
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

  const theme = useResolvedTheme();
  const tiles = TILESETS[theme];

  // Concrete palette for the canvas-rendered overlay shapes — resolved
  // on render (cheap token reads, fresh after every theme flip).
  const colors = {
    accent: cssVar("--accent"),
    surface: cssVar("--surface"),
  };

  // Compound areas: the selected compound (if filtering by exactly one)
  // plus stacked-centroid clusters.
  const selectedCompound = filters.compounds?.length === 1 ? filters.compounds[0] : null;
  const { overlays, resolved: overlaysReady } = useCompoundOverlays(features, selectedCompound);
  const overlayPoints = useMemo(() => overlayExtentPoints(overlays), [overlays]);

  return (
    <div className="relative h-full w-full">
      <MapContainer
        center={CAIRO}
        zoom={11}
        className="z-0 h-full w-full"
        scrollWheelZoom
        preferCanvas
        zoomControl={false}
      >
        {/* zoom on the right — the floating filter sidebar covers the
         * map's top-left corner where the control sits by default */}
        <ZoomControl position="topright" />
        {/* keyed by theme so a mode flip swaps the rasters cleanly; the
         * gray canvas rasters stop at z16 — maxNativeZoom lets Leaflet
         * upscale them beyond that instead of showing error tiles */}
        <TileLayer
          key={`${theme}-base`}
          attribution={tiles.attribution}
          url={tiles.base}
          maxZoom={19}
          maxNativeZoom={16}
        />
        <TileLayer
          key={`${theme}-labels`}
          url={tiles.labels}
          maxZoom={19}
          maxNativeZoom={16}
          zIndex={650} /* above vector panes, below markers */
        />

        {/* compound areas: boundary polygon when the location has one,
         * a small accent rectangle around the centroid when not */}
        {overlays.map((o) =>
          o.geometry ? (
            <BoundaryLayer key={o.name} geojson={o.geometry} color={colors.accent} />
          ) : o.centroid ? (
            <Rectangle
              key={o.name}
              bounds={centroidRect(o.centroid)}
              pathOptions={overlayStyle(colors.accent)}
              interactive={false}
            />
          ) : null,
        )}

        {features.map((f) =>
          f.geometry ? (
            <Marker
              key={f.id}
              position={[f.geometry.coordinates[1], f.geometry.coordinates[0]]}
              icon={dotIcon(selectedId === f.id)}
              eventHandlers={{ click: () => onSelect(f.id) }}
            >
              <Tooltip
                direction="top"
                offset={[0, -8]}
                opacity={1}
                className="!border-0 !bg-transparent !shadow-none"
              >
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
            </Marker>
          ) : null,
        )}

        <FitBounds features={features} extra={overlayPoints} overlaysReady={overlaysReady} />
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
            {features.length.toLocaleString()} propert{features.length === 1 ? "y" : "ies"} on the map
            {overlays.length > 0 && (
              <span className="text-faint"> · {overlays.length} compound area{overlays.length === 1 ? "" : "s"} outlined</span>
            )}
            {unlocatedNote && (
              <span className="text-faint"> · {total.toLocaleString()} located matches total</span>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

/** ~450 m square around a centroid — the rectangle shown for a compound
 * that has no stored boundary polygon. */
function centroidRect([lat, lng]: [number, number]): [[number, number], [number, number]] {
  const dLat = 0.004;
  const dLng = 0.004 / Math.cos((lat * Math.PI) / 180);
  return [
    [lat - dLat / 2, lng - dLng / 2],
    [lat + dLat / 2, lng + dLng / 2],
  ];
}

function overlayStyle(color: string): L.PathOptions {
  return {
    color,
    weight: 2,
    fillColor: color,
    fillOpacity: 0.12,
    dashArray: "6 4",
  };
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

/** A compound's boundary polygon as a GeoJSON layer. */
function BoundaryLayer({
  geojson,
  color,
}: {
  geojson: Record<string, unknown>;
  color: string;
}) {
  const data = useMemo(() => {
    // Wrap raw geometry in a Feature for the GeoJSON layer.
    if (geojson.type === "Feature") return geojson as unknown as GeoJSON.Feature;
    return { type: "Feature", geometry: geojson, properties: {} } as unknown as GeoJSON.Feature;
  }, [geojson]);
  return <GeoJSON data={data} style={() => overlayStyle(color)} interactive={false} />;
}
