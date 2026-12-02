"""API response schemas — the read-path contracts (§5, §7).

Distinct from the *chat* response envelope (blocks of text/chart/survey
payloads, owned by the future agent layer): these models shape the
property/location/stats read API the frontend consumes directly. Design
rules:

* **Map payloads are GeoJSON.** Map libraries (MapLibre, Leaflet, Google
  Maps via a 5-line adapter) consume ``FeatureCollection`` natively, and
  GeoJSON is the one format that survives a CDN cache verbatim. Extra
  members (``total``, ``next_offset``) ride along as foreign members —
  legal per RFC 7946 §6.1.
* **Money is a string.** EGP amounts up to 10^14 overflow neither
  Postgres ``NUMERIC`` nor Python ``Decimal``, but *do* overflow JSON
  numbers in some JS runtimes (float64 keeps ~15 significant digits).
  Serializing money as strings keeps every digit exact; the frontend
  formats for display.
* **Decimals are serialized once, here** — Pydantic field serializers
  are the single place money/coordinate formatting happens, so the
  repositories can pass ORM values through untouched.
* **Every list response is paginated with a total**, so the map and the
  listing pane can show "1,234 matches" without a second request.
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_serializer

from src.db.search import PRICE_BANDS


def _dec(value: Decimal | str | None) -> str | None:
    """Exact JSON form of a money/measure value (no float rounding).

    Accepts ``Decimal`` (repository path) and plain ``str`` (cached
    payloads deserialize as strings) — the cached and fresh forms of a
    response are byte-identical by construction.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, float):
        value = Decimal(str(value))
    return format(value.normalize(), "f")


class LocationRef(BaseModel):
    """Location context embedded in every property payload."""

    id: int
    governorate: str | None
    city: str | None
    compound: str | None
    name_normalized: str | None


class PropertySummary(BaseModel):
    """One property card: the listing pane and search results."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    property_type: str
    title: str = Field(serialization_alias="title")
    size_m2: str | None = None
    plot_size_m2: str | None = None
    bedrooms: int | None = None
    bathrooms: int | None = None
    finishing: str | None = None
    furnished: bool | None = None
    delivery_year: int | None = None
    completion_status: str | None = None
    resale: bool | None = None
    developer_name: str | None = None
    price_egp: str | None = None
    price_per_m2: str | None = None
    image_urls: list[str] = Field(default_factory=list)
    amenities: list[str] = Field(default_factory=list)
    markers: list[str] = Field(default_factory=list)
    listing_count: int = 0
    location: LocationRef

    @field_serializer(
        "size_m2", "plot_size_m2", "price_egp", "price_per_m2", mode="plain"
    )
    @classmethod
    def _serialize_decimal(cls, value: Decimal | None) -> str | None:
        return _dec(value)


class FinancialSummary(BaseModel):
    """Egyptian payment terms of one broker ad (§2 ``financials``)."""

    model_config = ConfigDict(from_attributes=True)

    payment_scheme: str | None = None
    payment_frequency: str | None = None
    price_egp: str | None = None
    price_per_m2: str | None = None
    down_payment_egp: str | None = None
    installment_years: int | None = None
    monthly_payment_egp: str | None = None
    currency: str

    @field_serializer(
        "price_egp", "price_per_m2", "down_payment_egp", "monthly_payment_egp",
        mode="plain",
    )
    @classmethod
    def _serialize_decimal(cls, value: Decimal | None) -> str | None:
        return _dec(value)


class ListingSummary(BaseModel):
    """One broker ad under a property — the click-through to the portal."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    platform: str
    source_url: str
    listing_ref: str | None = None
    broker_name: str | None = None
    agent_name: str | None = None
    listed_date: datetime | None = None
    title_raw: str
    first_seen_at: datetime
    last_seen_at: datetime
    financials: FinancialSummary | None = None


class PropertyDetail(PropertySummary):
    """Full property view: description, plans, and every underlying ad."""

    description: str | None = None
    floor_plan_urls: list[str] = Field(default_factory=list)
    master_plan_url: str | None = None
    listings: list[ListingSummary] = Field(default_factory=list)


class Pagination(BaseModel):
    """Standard pagination envelope member."""

    total: int
    limit: int
    offset: int

    @property
    def has_more(self) -> bool:
        return self.offset + self.limit < self.total


class PropertyListResponse(BaseModel):
    """``GET /properties`` — the listing pane."""

    items: list[PropertySummary]
    pagination: Pagination


class MapPointProperties(BaseModel):
    """The ``properties`` member of one GeoJSON map feature."""

    id: int
    property_type: str
    bedrooms: int | None = None
    bathrooms: int | None = None
    size_m2: str | None = None
    price_egp: str | None = None
    compound: str | None = None
    city: str | None = None
    governorate: str | None = None

    @field_serializer("size_m2", "price_egp", mode="plain")
    @classmethod
    def _serialize_decimal(cls, value: Decimal | None) -> str | None:
        return _dec(value)


class MapFeature(BaseModel):
    """One property on the map: GeoJSON Feature (RFC 7946 §3.2)."""

    type: str = "Feature"
    id: int
    geometry: dict[str, Any] | None = Field(
        default=None,
        description="Point geometry; None when the property has no coordinates.",
    )
    properties: MapPointProperties


class MapResponse(BaseModel):
    """``GET /properties/map`` — GeoJSON FeatureCollection for the map pane.

    ``total`` counts every matching property (including coordinate-less
    ones is *wrong* for a map, so it counts only located properties);
    ``next_offset`` enables scroll-tile loading of dense areas.
    """

    type: str = "FeatureCollection"
    features: list[MapFeature]
    total: int = Field(description="Matching properties with coordinates.")
    limit: int
    offset: int
    next_offset: int | None = None


class FacetValue(BaseModel):
    """One facet bucket: the value and how many results *would* match."""

    value: str | int | None
    count: int


class FacetsResponse(BaseModel):
    """``GET /properties/facets`` — disjunctive facet counts.

    Every facet is computed *without* its own filter but *with* all the
    others, so counts answer "what if I added this value?" — selecting a
    value never zeroes out its siblings.
    """

    total: int
    property_type: list[FacetValue] = Field(default_factory=list)
    bedrooms: list[FacetValue] = Field(default_factory=list)
    bathrooms: list[FacetValue] = Field(default_factory=list)
    price_band: list[FacetValue] = Field(default_factory=list)
    delivery_year: list[FacetValue] = Field(default_factory=list)
    finishing: list[FacetValue] = Field(default_factory=list)
    completion_status: list[FacetValue] = Field(default_factory=list)
    compound: list[FacetValue] = Field(default_factory=list)
    governorate: list[FacetValue] = Field(default_factory=list)


class PriceStats(BaseModel):
    """``GET /properties/price-stats`` — the number line of the current
    filter set, powering the price slider's min/max labels.

    Fields accept ``Decimal`` (fresh from the aggregation) or ``str``
    (a cached payload) and always serialize to exact strings.
    """

    model_config = ConfigDict(coerce_numbers_to_str=True)

    count: int
    min_price: Decimal | str | None = None
    max_price: Decimal | str | None = None
    avg_price: Decimal | str | None = None
    median_price: Decimal | str | None = None
    p90_price: Decimal | str | None = None
    min_price_per_m2: Decimal | str | None = None
    max_price_per_m2: Decimal | str | None = None
    avg_price_per_m2: Decimal | str | None = None
    median_price_per_m2: Decimal | str | None = None
    p90_price_per_m2: Decimal | str | None = None

    @field_serializer(
        "min_price", "max_price", "avg_price", "median_price", "p90_price",
        "min_price_per_m2", "max_price_per_m2", "avg_price_per_m2",
        "median_price_per_m2", "p90_price_per_m2", mode="plain",
    )
    @classmethod
    def _serialize_decimal(cls, value: Decimal | str | None) -> str | None:
        return _dec(value)


class DeveloperSuggestion(BaseModel):
    """``GET /properties/developers`` — autocomplete entry."""

    developer_name: str
    property_count: int


# ---------------------------------------------------------------------------
# Locations
# ---------------------------------------------------------------------------


class CompoundNode(BaseModel):
    """A compound leaf in the location tree."""

    id: int
    compound: str
    property_count: int = 0
    has_boundary: bool = False


class CityNode(BaseModel):
    """A city (with its compounds) in the location tree."""

    city: str | None
    name_normalized: str | None
    location_id: int | None = Field(
        default=None, description="Row id of the city itself (no compound)."
    )
    property_count: int = 0
    compounds: list[CompoundNode] = Field(default_factory=list)


class GovernorateNode(BaseModel):
    """The root of the location drill-down."""

    governorate: str
    property_count: int = 0
    cities: list[CityNode] = Field(default_factory=list)


class LocationTreeResponse(BaseModel):
    """``GET /locations/tree`` — the full drill-down in one payload."""

    governorates: list[GovernorateNode]
    total_properties: int = 0


class LocationDetail(BaseModel):
    """``GET /locations/{id}`` — one row of the geospatial hierarchy."""

    id: int
    governorate: str
    city: str | None
    compound: str | None
    name_normalized: str
    centroid: dict[str, float] | None = Field(
        default=None, description="{'lat': .., 'lng': ..} of the compound."
    )
    has_boundary: bool = False
    property_count: int = 0


class LocationAutocompleteItem(BaseModel):
    """``GET /locations/search`` — one autocomplete suggestion."""

    id: int
    governorate: str
    city: str | None
    compound: str | None
    name_normalized: str
    match_type: str = Field(description="compound | city | governorate")
    property_count: int = 0
    score: float = Field(description="Similarity score (1 = exact).")


class BoundaryResponse(BaseModel):
    """``GET /locations/{id}/boundary`` — GeoJSON Feature (RFC 7946)."""

    type: str = "Feature"
    id: int
    geometry: dict[str, Any]
    properties: dict[str, Any]


# ---------------------------------------------------------------------------
# Market stats
# ---------------------------------------------------------------------------


class MarketStatPoint(BaseModel):
    """One month of a compound × type time series."""

    stat_month: date
    avg_price_per_m2: str | None = None
    min_price_per_m2: str | None = None
    max_price_per_m2: str | None = None
    avg_size_m2: str | None = None
    listing_count: int

    @field_serializer(
        "avg_price_per_m2", "min_price_per_m2", "max_price_per_m2", "avg_size_m2",
        mode="plain",
    )
    @classmethod
    def _serialize_decimal(cls, value: Decimal | None) -> str | None:
        return _dec(value)


class MarketStatSeries(BaseModel):
    """One location × property-type series."""

    location: LocationRef
    property_type: str
    points: list[MarketStatPoint]


class MarketStatsResponse(BaseModel):
    """``GET /stats/market`` — time series for the chart tool & UI."""

    series: list[MarketStatSeries]


class MarketSummaryRow(BaseModel):
    """One row of ``GET /stats/summary`` — the latest month per location."""

    location: LocationRef
    property_type: str | None
    stat_month: date
    avg_price_per_m2: str
    min_price_per_m2: str
    max_price_per_m2: str
    avg_size_m2: str | None = None
    listing_count: int

    @field_serializer(
        "avg_price_per_m2", "min_price_per_m2", "max_price_per_m2", "avg_size_m2",
        mode="plain",
    )
    @classmethod
    def _serialize_decimal(cls, value: Decimal | None) -> str | None:
        return _dec(value)


class MarketSummaryResponse(BaseModel):
    """``GET /stats/summary`` — latest snapshot, ranked by price/m²."""

    stat_month: date | None
    rows: list[MarketSummaryRow]


# ---------------------------------------------------------------------------
# Meta
# ---------------------------------------------------------------------------


class PlatformCount(BaseModel):
    platform: str
    listing_count: int


class MetaResponse(BaseModel):
    """``GET /meta`` — the frontend bootstrap: vocabularies, price bands,
    platform coverage. One request configures every dropdown."""

    api_version: str
    vocabularies: dict[str, list[str]] = Field(
        description="property_type, finishing, completion_status, payment_scheme, "
        "platform, amenities, price_bands (band ids)."
    )
    price_bands: list[dict[str, Any]] = Field(
        description="[{id, min_egp, max_egp}] — max is null for the open band."
    )
    platforms: list[PlatformCount] = Field(default_factory=list)
    limits: dict[str, int] = Field(description="max limit, max multi-values, …")


__all__ = [
    "BoundaryResponse",
    "CityNode",
    "CompoundNode",
    "DeveloperSuggestion",
    "FacetValue",
    "FacetsResponse",
    "FinancialSummary",
    "GovernorateNode",
    "ListingSummary",
    "LocationAutocompleteItem",
    "LocationDetail",
    "LocationRef",
    "LocationTreeResponse",
    "MapFeature",
    "MapPointProperties",
    "MapResponse",
    "MarketStatPoint",
    "MarketStatSeries",
    "MarketStatsResponse",
    "MarketSummaryResponse",
    "MarketSummaryRow",
    "MetaResponse",
    "Pagination",
    "PlatformCount",
    "PriceStats",
    "PropertyDetail",
    "PropertyListResponse",
    "PropertySummary",
    "PRICE_BANDS",
]
