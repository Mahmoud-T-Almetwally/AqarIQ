/** Property detail drawer — full property + every underlying broker ad. */
import { useEffect, useState } from "react";
import type { PropertyDetail } from "../types/api";
import { fetchProperty } from "../api/client";
import {
  formatMoneyFull,
  formatMoneyShort,
  formatPerM2,
  vocabLabel,
} from "../lib/format";
import { IconExternal, IconX } from "./icons";
import { Badge, Skeleton } from "./ui";
import { Markdown } from "./Markdown";

export function PropertyDrawer({
  propertyId,
  onClose,
}: {
  propertyId: number | null;
  onClose: () => void;
}) {
  const [detail, setDetail] = useState<PropertyDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [imgIndex, setImgIndex] = useState(0);

  useEffect(() => {
    setDetail(null);
    setError(null);
    setImgIndex(0);
    if (propertyId === null) return;
    let alive = true;
    fetchProperty(propertyId)
      .then((d) => alive && setDetail(d))
      .catch((e) => alive && setError(e instanceof Error ? e.message : "Failed to load"));
    return () => {
      alive = false;
    };
  }, [propertyId]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  if (propertyId === null) return null;

  return (
    <div className="fixed inset-0 z-50 flex justify-end" role="dialog" aria-modal="true">
      <button
        type="button"
        aria-label="Close"
        className="absolute inset-0 bg-black/50 backdrop-blur-[2px]"
        onClick={onClose}
      />
      <aside className="sheet-panel relative flex h-full w-full max-w-xl flex-col border-l border-line bg-surface shadow-2xl">
        {/* header */}
        <div className="flex items-center justify-between border-b border-line px-5 py-3">
          <h2 className="text-sm font-semibold">
            {detail ? detail.title || vocabLabel(detail.property_type) : "Property"}
          </h2>
          <button type="button" className="btn-ghost h-8 w-8 !p-0" onClick={onClose} aria-label="Close drawer">
            <IconX size={16} />
          </button>
        </div>

        <div className="scroll-thin flex-1 overflow-y-auto overscroll-contain">
          {error && (
            <div className="p-5 text-sm text-red-500">{error}</div>
          )}
          {!detail && !error && (
            <div className="space-y-3 p-5">
              <Skeleton className="h-56 w-full" />
              <Skeleton className="h-5 w-2/3" />
              <Skeleton className="h-5 w-1/2" />
              <Skeleton className="h-24 w-full" />
            </div>
          )}

          {detail && (
            <>
              {/* image gallery */}
              {detail.image_urls.length > 0 ? (
                <div className="relative">
                  <img
                    src={detail.image_urls[imgIndex]}
                    alt=""
                    referrerPolicy="no-referrer"
                    className="h-60 w-full bg-surface-2 object-cover"
                    onError={(e) => ((e.target as HTMLImageElement).style.visibility = "hidden")}
                  />
                  {detail.image_urls.length > 1 && (
                    <>
                      <button
                        type="button"
                        className="absolute left-2 top-1/2 -translate-y-1/2 rounded-full bg-bg/80 p-1.5 text-ink hover:bg-bg"
                        onClick={() => setImgIndex((i) => (i - 1 + detail.image_urls.length) % detail.image_urls.length)}
                        aria-label="Previous image"
                      >
                        ‹
                      </button>
                      <button
                        type="button"
                        className="absolute right-2 top-1/2 -translate-y-1/2 rounded-full bg-bg/80 p-1.5 text-ink hover:bg-bg"
                        onClick={() => setImgIndex((i) => (i + 1) % detail.image_urls.length)}
                        aria-label="Next image"
                      >
                        ›
                      </button>
                      <span className="absolute bottom-2 right-2 rounded-md bg-bg/80 px-2 py-0.5 text-[11px] tabular-nums text-muted">
                        {imgIndex + 1}/{detail.image_urls.length}
                      </span>
                    </>
                  )}
                </div>
              ) : (
                <div className="grid h-40 place-items-center bg-surface-2 text-4xl opacity-40">🏠</div>
              )}

              <div className="space-y-5 p-5">
                {/* price + key facts */}
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <span className="text-2xl font-bold tabular-nums text-accent">
                    {detail.price_egp ? `${formatMoneyFull(detail.price_egp)} EGP` : "Price on request"}
                  </span>
                  {detail.price_per_m2 && (
                    <span className="text-sm text-muted">{formatPerM2(detail.price_per_m2)}</span>
                  )}
                </div>

                <div className="flex flex-wrap gap-1.5">
                  <Badge tone="accent">{vocabLabel(detail.property_type)}</Badge>
                  {detail.resale ? <Badge tone="warn">Resale</Badge> : <Badge>Primary</Badge>}
                  {detail.finishing && <Badge>{vocabLabel(detail.finishing)}</Badge>}
                  {detail.completion_status && <Badge>{vocabLabel(detail.completion_status)}</Badge>}
                  {detail.delivery_year && <Badge>Delivery {detail.delivery_year}</Badge>}
                  {detail.furnished && <Badge>Furnished</Badge>}
                  {detail.developer_name && <Badge>{detail.developer_name}</Badge>}
                </div>

                <dl className="grid grid-cols-2 gap-x-4 gap-y-2 rounded-lg border border-line bg-surface-2 p-4 text-sm sm:grid-cols-3">
                  <Fact label="Location" value={detail.location.compound ?? detail.location.city ?? detail.location.governorate ?? "—"} />
                  <Fact label="Bedrooms" value={detail.bedrooms !== null ? String(detail.bedrooms) : "—"} />
                  <Fact label="Bathrooms" value={detail.bathrooms !== null ? String(detail.bathrooms) : "—"} />
                  <Fact label="Size" value={detail.size_m2 ? `${formatMoneyShort(detail.size_m2)} m²` : "—"} />
                  <Fact label="Plot size" value={detail.plot_size_m2 ? `${formatMoneyShort(detail.plot_size_m2)} m²` : "—"} />
                  <Fact label="Listings" value={String(detail.listing_count)} />
                </dl>

                {detail.amenities.length > 0 && (
                  <div>
                    <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">Amenities</h3>
                    <div className="flex flex-wrap gap-1.5">
                      {detail.amenities.map((a) => (
                        <span key={a} className="chip">{vocabLabel(a)}</span>
                      ))}
                    </div>
                  </div>
                )}

                {detail.description && (
                  <div>
                    <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">Description</h3>
                    <Markdown md={detail.description} className="text-sm text-muted" />
                  </div>
                )}

                {/* broker listings */}
                {detail.listings.length > 0 && (
                  <div>
                    <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">
                      Broker listings ({detail.listings.length})
                    </h3>
                    <div className="space-y-3">
                      {detail.listings.map((l) => (
                        <div key={l.id} className="rounded-lg border border-line p-3 text-sm">
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-medium">{vocabLabel(l.platform)}</span>
                            <a
                              href={l.source_url}
                              target="_blank"
                              rel="noreferrer noopener"
                              className="inline-flex items-center gap-1 text-xs font-medium text-accent hover:underline"
                            >
                              Open <IconExternal size={11} />
                            </a>
                          </div>
                          <p className="mt-1 line-clamp-2 text-xs text-muted">{l.title_raw}</p>
                          <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-faint">
                            {(l.broker_name || l.agent_name) && (
                              <span>{l.agent_name ?? l.broker_name}</span>
                            )}
                            {l.listed_date && <span>Listed {new Date(l.listed_date).toLocaleDateString()}</span>}
                          </div>
                          {l.financials && (
                            <div className="mt-2 flex flex-wrap gap-1.5">
                              {l.financials.price_egp && (
                                <span className="chip">{formatMoneyFull(l.financials.price_egp)} EGP</span>
                              )}
                              {l.financials.payment_scheme && (
                                <span className="chip">{vocabLabel(l.financials.payment_scheme)}</span>
                              )}
                              {l.financials.down_payment_egp && (
                                <span className="chip">DP {formatMoneyShort(l.financials.down_payment_egp)}</span>
                              )}
                              {l.financials.installment_years && (
                                <span className="chip">{l.financials.installment_years} yrs</span>
                              )}
                              {l.financials.monthly_payment_egp && (
                                <span className="chip">{formatMoneyShort(l.financials.monthly_payment_egp)}/mo</span>
                              )}
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      </aside>
    </div>
  );
}

function Fact({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <dt className="text-[11px] uppercase tracking-wide text-faint">{label}</dt>
      <dd className="mt-0.5 font-medium">{value}</dd>
    </div>
  );
}
