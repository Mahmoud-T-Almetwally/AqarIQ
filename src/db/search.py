"""Tier-3 search — the deliberate home for every property query (§2, §7).

The consolidated search tier lives here instead of accreting inside CRUD
code: one module owns the translation from a validated filter set to
SQLAlchemy selects against the indexed columns of ``properties`` (btree
facets, GIN tsvector, GIN JSONB amenities, GiST geography, pg_trgm).

Design rules:

* **Filters are data, not code.** :class:`PropertySearchFilters` is the
  one Pydantic contract behind ``GET /api/v1/properties`` — the API layer,
  the future agent tool (``agent/tools/db_search.py``) and the response
  cache all speak it. It is deliberately *extensive*: every indexed facet
  of the schema has a tunable parameter, so map view, listing view and
  the LLM data-retrieval tool are all projections of one builder.
* **Postgres-only, by design.** The builders target the production
  dialect and nothing else: full-text goes through the ``tsv`` generated
  column (indexed with the ``simple`` config — normalization happened at
  write time, §3 Stage 3), never ``ILIKE`` over free text; geo radius is
  ``ST_DWithin(geography, …)`` so the GiST index on ``geom`` stays
  usable; amenity filters use GIN-indexable JSONB containment (``@>``).
  Unit tests compile the statements against the postgres dialect (no
  server needed); the live verification script runs them against a real
  Postgres + PostGIS.
* **The query is built, never executed, here.** Builders return a
  ``Select``; repositories own sessions, caching and error mapping. That
  keeps this module pure and unit-testable by SQL compilation.
* **NULLs never match a bound.** A property with unknown bedrooms is
  excluded by both ``bedrooms_min`` and ``bedrooms_max`` filters —
  silently treating NULL as 0 or +inf would return wrong homes. The
  facets expose the null counts so the UI can say "unknown: N".
* **No pattern-injection surface.** Free text never reaches ``LIKE``;
  the only pattern parameter (developer prefix) is escaped before the
  prefix match.
"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from enum import Enum
from typing import Any, Self

from geoalchemy2 import Geography
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy import ColumnElement, Select, and_, case, func, literal, or_, select
from sqlalchemy.dialects import postgresql

from src.db.models import Financial, Location, Property, ScrapedListing
from src.etl.arabic import normalize_name_key, normalize_text

# ---------------------------------------------------------------------------
# Vocabulary constants (single import point for the API layer & docs)
# ---------------------------------------------------------------------------

# The 19 canonical property types of etl/vocab.py.
PROPERTY_TYPES: frozenset[str] = frozenset(
    {
        "apartment", "studio", "duplex", "penthouse", "loft", "chalet", "roof",
        "cabin", "villa", "twin_house", "townhouse", "family_house",
        "hotel_apartment", "administrative", "medical", "retail", "office",
        "building", "land",
    }
)
FINISHINGS: frozenset[str] = frozenset(
    {
        "core_and_shell", "semi_finished", "finished", "finished_furnished",
        "finished_ultra", "flexi", "white_box",
    }
)
COMPLETION_STATUSES: frozenset[str] = frozenset(
    {"off_plan_primary", "completed_primary", "off_plan", "ready"}
)
PAYMENT_SCHEMES: frozenset[str] = frozenset(
    {"cash", "installments", "cash_or_installments"}
)
PLATFORMS: frozenset[str] = frozenset({"nawy", "property_finder"})

# Maximum distinct values per multi-select filter. Generous enough for the
# whole location vocabulary (~130 rows), small enough that one request can
# never degenerate into a scan over a 10,000-element IN list.
MAX_MULTI_VALUES = 200

# Cache only shallow pages: deep offsets churn the LRU (Upstash ~250 MB)
# without ever being hit again.
CACHE_MAX_OFFSET = 200

# EGP price bands for the price histogram — chosen to bracket the Egyptian
# primary & resale market in the snapshot (1M–100M+ EGP).
PRICE_BANDS: list[tuple[Decimal, Decimal | None, str]] = [
    (Decimal(0), Decimal(1_000_000), "0-1m"),
    (Decimal(1_000_000), Decimal(2_500_000), "1m-2.5m"),
    (Decimal(2_500_000), Decimal(5_000_000), "2.5m-5m"),
    (Decimal(5_000_000), Decimal(10_000_000), "5m-10m"),
    (Decimal(10_000_000), Decimal(20_000_000), "10m-20m"),
    (Decimal(20_000_000), Decimal(50_000_000), "20m-50m"),
    (Decimal(50_000_000), Decimal(100_000_000), "50m-100m"),
    (Decimal(100_000_000), None, "100m+"),
]

_GEOGRAPHY_POINT = Geography(geometry_type="POINT", srid=4326)


class SortField(str, Enum):
    """Stable sort keys. ``relevance`` requires ``q``; ``distance`` requires
    ``lat``/``lng`` (both fall back with a validation error, not silently)."""

    RELEVANCE = "relevance"
    PRICE_ASC = "price_asc"
    PRICE_DESC = "price_desc"
    SIZE_ASC = "size_asc"
    SIZE_DESC = "size_desc"
    NEWEST = "newest"
    DELIVERY_ASC = "delivery_asc"
    DELIVERY_DESC = "delivery_desc"
    PRICE_PER_M2_ASC = "price_per_m2_asc"
    PRICE_PER_M2_DESC = "price_per_m2_desc"
    DISTANCE = "distance"


# ---------------------------------------------------------------------------
# The filter contract
# ---------------------------------------------------------------------------


class PropertySearchFilters(BaseModel):
    """Every tunable parameter of the property search (§2 Tier 3).

    Grouped semantically: identity facets first (type, size, rooms), then
    money (price, price/m², installments), then state (finishing,
    delivery, resale), then location (ids, names, geo), then text, then
    execution knobs (sort/limit/offset). Field metadata doubles as the
    OpenAPI documentation — the API layer instantiates this model from
    query parameters, so the docs stay in one place.

    Money fields are EGP and accept plain numbers only: a thousands
    separator (``4,500,000``) fails validation loudly instead of silently
    searching for a wrong price. Free-text fields are Arabic-normalized
    exactly the way the pipeline stored the data (``etl/arabic.py``), so
    a query typed with Arabic-Indic digits or diacritics still matches.
    """

    model_config = ConfigDict(
        # Unknown query parameters are ignored, not 422: a frontend
        # cache-buster (`?_=123`) or a not-yet-deployed parameter must
        # never break a search.
        extra="ignore",
    )

    # -- identity facets ---------------------------------------------------
    property_type: list[str] | None = Field(
        default=None, description="Canonical property types (OR over the list)."
    )
    bedrooms_min: int | None = Field(default=None, ge=0, le=20)
    bedrooms_max: int | None = Field(default=None, ge=0, le=20)
    bathrooms_min: int | None = Field(default=None, ge=0, le=20)
    bathrooms_max: int | None = Field(default=None, ge=0, le=20)
    size_min_m2: Decimal | None = Field(default=None, ge=0, le=100_000)
    size_max_m2: Decimal | None = Field(default=None, ge=0, le=100_000)
    plot_size_min_m2: Decimal | None = Field(default=None, ge=0, le=1_000_000)
    plot_size_max_m2: Decimal | None = Field(default=None, ge=0, le=1_000_000)

    # -- money ---------------------------------------------------------------
    price_min: Decimal | None = Field(
        default=None, ge=0, description="Ask price lower bound, EGP."
    )
    price_max: Decimal | None = Field(
        default=None, ge=0, description="Ask price upper bound, EGP."
    )
    price_per_m2_min: Decimal | None = Field(default=None, ge=0)
    price_per_m2_max: Decimal | None = Field(default=None, ge=0)
    payment_scheme: list[str] | None = Field(
        default=None, description="cash | installments | cash_or_installments (OR)."
    )
    down_payment_min: Decimal | None = Field(default=None, ge=0)
    down_payment_max: Decimal | None = Field(default=None, ge=0)
    installment_years_min: int | None = Field(default=None, ge=0, le=30)
    installment_years_max: int | None = Field(default=None, ge=0, le=30)
    monthly_payment_min: Decimal | None = Field(default=None, ge=0)
    monthly_payment_max: Decimal | None = Field(default=None, ge=0)

    # -- state -----------------------------------------------------------------
    finishing: list[str] | None = Field(
        default=None, description="Finishing levels (OR over the list)."
    )
    furnished: bool | None = Field(
        default=None, description="True = furnished only; false = unfurnished only."
    )
    delivery_year_min: int | None = Field(default=None, ge=1990, le=2100)
    delivery_year_max: int | None = Field(default=None, ge=1990, le=2100)
    completion_status: list[str] | None = Field(default=None)
    resale: bool | None = Field(
        default=None, description="True = resale; false = primary only."
    )
    amenities: list[str] | None = Field(
        default=None,
        description="Canonical amenity keys; property must offer *all* of them.",
    )
    markers: list[str] | None = Field(
        default=None,
        description="Extraction markers (ivilla, palace, …); any-of semantics.",
    )
    developer: list[str] | None = Field(
        default=None, description="Developer names, exact (OR over the list)."
    )
    platform: list[str] | None = Field(
        default=None,
        description="Only properties with at least one listing from these platforms.",
    )

    # -- location -----------------------------------------------------------------
    location_ids: list[int] | None = Field(
        default=None,
        description="Location ids (governorate/city/compound rows), OR over the list.",
    )
    governorates: list[str] | None = Field(default=None)
    cities: list[str] | None = Field(
        default=None,
        description="Canonical city keys or display names, e.g. new_cairo / New Cairo.",
    )
    compounds: list[str] | None = Field(
        default=None,
        description="Compound names or normalized keys, e.g. Palm Hills / palm hills.",
    )
    radius_m: int | None = Field(
        default=None, ge=100, le=200_000, description="Radius around lat/lng, meters."
    )
    lat: float | None = Field(default=None, ge=-90, le=90)
    lng: float | None = Field(default=None, ge=-180, le=180)

    # -- text ------------------------------------------------------------------------
    q: str | None = Field(
        default=None,
        max_length=300,
        description="Full-text query over normalized title+description.",
    )
    developer_prefix: str | None = Field(
        default=None, max_length=80, description="Developer name prefix (autocomplete)."
    )

    # -- execution ----------------------------------------------------------------------
    sort: SortField = SortField.NEWEST
    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0, le=100_000)
    include_inactive: bool = Field(
        default=False, description="Include deactivated properties (internal)."
    )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @field_validator(
        "property_type", "finishing", "completion_status", "payment_scheme", "platform"
    )
    @classmethod
    def _validate_vocab(cls, value: list[str] | None, info: Any) -> list[str] | None:
        vocab: dict[str, frozenset[str]] = {
            "property_type": PROPERTY_TYPES,
            "finishing": FINISHINGS,
            "completion_status": COMPLETION_STATUSES,
            "payment_scheme": PAYMENT_SCHEMES,
            "platform": PLATFORMS,
        }
        allowed = vocab[info.field_name]
        if not value:
            return None  # None and [] both mean "no filter", never "match nothing"
        unknown = [item for item in value if item not in allowed]
        if unknown:
            raise ValueError(
                f"unknown {info.field_name} value(s): {unknown}; allowed: "
                f"{sorted(allowed)}"
            )
        return sorted(set(value))

    @field_validator("amenities", "markers", "developer", "governorates",
                     "cities", "compounds")
    @classmethod
    def _validate_free_list(cls, value: list[str] | None, info: Any) -> list[str] | None:
        """Dedup + cap multi-selects; blank entries are dropped."""
        if not value:
            return None
        cleaned = {item.strip() for item in value if item and item.strip()}
        if not cleaned:
            return None
        if len(cleaned) > MAX_MULTI_VALUES:
            raise ValueError(
                f"too many {info.field_name} values ({len(cleaned)}); "
                f"max {MAX_MULTI_VALUES}"
            )
        return sorted(cleaned)

    @field_validator("location_ids")
    @classmethod
    def _validate_location_ids(cls, value: list[int] | None) -> list[int] | None:
        if not value:
            return None
        cleaned = sorted(set(value))
        if len(cleaned) > MAX_MULTI_VALUES:
            raise ValueError(
                f"too many location_ids ({len(cleaned)}); max {MAX_MULTI_VALUES}"
            )
        return cleaned

    @field_validator("q", "developer_prefix")
    @classmethod
    def _normalize_text_fields(cls, value: str | None) -> str | None:
        """Arabic-normalize free text exactly the way the pipeline stored it."""
        if value is None:
            return None
        normalized = normalize_text(value)
        return normalized or None

    @model_validator(mode="after")
    def _validate_ranges(self) -> Self:
        """min <= max for every range pair; geo parameters arrive complete."""
        pairs: list[tuple[str, str]] = [
            ("bedrooms_min", "bedrooms_max"),
            ("bathrooms_min", "bathrooms_max"),
            ("size_min_m2", "size_max_m2"),
            ("plot_size_min_m2", "plot_size_max_m2"),
            ("price_min", "price_max"),
            ("price_per_m2_min", "price_per_m2_max"),
            ("down_payment_min", "down_payment_max"),
            ("installment_years_min", "installment_years_max"),
            ("monthly_payment_min", "monthly_payment_max"),
            ("delivery_year_min", "delivery_year_max"),
        ]
        for min_field, max_field in pairs:
            low = getattr(self, min_field)
            high = getattr(self, max_field)
            if low is not None and high is not None and low > high:
                raise ValueError(f"{min_field} must be <= {max_field}")
        if (self.lat is None) != (self.lng is None):
            raise ValueError("lat and lng must be provided together")
        if self.radius_m is not None and (self.lat is None or self.lng is None):
            raise ValueError("radius_m requires lat and lng")
        if self.sort is SortField.RELEVANCE and not self.q:
            raise ValueError("sort=relevance requires q")
        if self.sort is SortField.DISTANCE and (self.lat is None or self.lng is None):
            raise ValueError("sort=distance requires lat and lng")
        return self

    # ------------------------------------------------------------------
    # Derived helpers
    # ------------------------------------------------------------------

    @property
    def has_geo_point(self) -> bool:
        return self.lat is not None and self.lng is not None

    def cache_key(self) -> str:
        """Stable cache key: canonical JSON of the *normalized* filters.

        ``exclude_defaults`` makes an explicit default and an omitted
        parameter produce the same key (semantic equality), and the text
        fields are already normalization-stable — two requests the API
        deems identical share one Upstash entry.
        """
        payload = self.model_dump(mode="json", exclude_defaults=True)
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def is_cacheable(self) -> bool:
        """Shallow pages only: deep offsets churn the LRU without hits."""
        return self.offset <= CACHE_MAX_OFFSET


# ---------------------------------------------------------------------------
# Small SQL helpers
# ---------------------------------------------------------------------------


def _point_geography(lat: float, lng: float) -> ColumnElement[Any]:
    """``ST_SetSRID(ST_MakePoint(lng, lat), 4326)::geography`` — the
    index-friendly right-hand side for ``ST_DWithin``/``ST_Distance``."""
    return func.ST_SetSRID(func.ST_MakePoint(lng, lat), 4326).cast(_GEOGRAPHY_POINT)


def _distance_meters(lat: float, lng: float) -> ColumnElement[Any]:
    return func.ST_Distance(Property.geom, _point_geography(lat, lng))


def _escape_like(value: str) -> str:
    """Escape LIKE wildcards in user input (``%``/``_``/``\\``)."""
    return (
        value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    )


def _price_per_m2() -> ColumnElement[Any]:
    """``price_egp / NULLIF(size_m2, 0)`` — NULL when either side is
    unknown or the size is zero; NULL never matches a bound and sorts
    last, which is exactly the wanted semantics."""
    return Property.price_egp / func.nullif(Property.size_m2, 0)


# ---------------------------------------------------------------------------
# WHERE-clause construction (pure; the single source of every predicate)
# ---------------------------------------------------------------------------


def build_where(filters: PropertySearchFilters) -> list[ColumnElement[bool]]:
    """Every active filter as one predicate list (AND across, OR within).

    Each block maps one filter group to the SQL operator its index was
    designed for. Cross-table conditions (financials, listings, locations)
    are correlated EXISTS predicates so the property row appears once no
    matter how many child rows match — the repositories never need
    DISTINCT, and the count select stays a plain ``count(properties.id)``.
    """
    where: list[ColumnElement[bool]] = []

    if not filters.include_inactive:
        where.append(Property.is_active.is_(True))

    # -- identity facets (btree: ix_properties_type_bedrooms) --------------
    if filters.property_type:
        where.append(Property.property_type.in_(filters.property_type))
    if filters.bedrooms_min is not None:
        where.append(Property.bedrooms >= filters.bedrooms_min)
    if filters.bedrooms_max is not None:
        where.append(Property.bedrooms <= filters.bedrooms_max)
    if filters.bathrooms_min is not None:
        where.append(Property.bathrooms >= filters.bathrooms_min)
    if filters.bathrooms_max is not None:
        where.append(Property.bathrooms <= filters.bathrooms_max)
    if filters.size_min_m2 is not None:
        where.append(Property.size_m2 >= filters.size_min_m2)
    if filters.size_max_m2 is not None:
        where.append(Property.size_m2 <= filters.size_max_m2)
    if filters.plot_size_min_m2 is not None:
        where.append(Property.plot_size_m2 >= filters.plot_size_min_m2)
    if filters.plot_size_max_m2 is not None:
        where.append(Property.plot_size_m2 <= filters.plot_size_max_m2)

    # -- money (representative price on the property; payment terms on the
    #    1:1 financials of the property's linked listings) ------------------
    if filters.price_min is not None:
        where.append(Property.price_egp >= filters.price_min)
    if filters.price_max is not None:
        where.append(Property.price_egp <= filters.price_max)

    financial_terms: list[ColumnElement[bool]] = []
    if filters.price_per_m2_min is not None:
        financial_terms.append(Financial.price_per_m2 >= filters.price_per_m2_min)
    if filters.price_per_m2_max is not None:
        financial_terms.append(Financial.price_per_m2 <= filters.price_per_m2_max)
    if filters.payment_scheme:
        financial_terms.append(Financial.payment_scheme.in_(filters.payment_scheme))
    if filters.down_payment_min is not None:
        financial_terms.append(Financial.down_payment_egp >= filters.down_payment_min)
    if filters.down_payment_max is not None:
        financial_terms.append(Financial.down_payment_egp <= filters.down_payment_max)
    if filters.installment_years_min is not None:
        financial_terms.append(
            Financial.installment_years >= filters.installment_years_min
        )
    if filters.installment_years_max is not None:
        financial_terms.append(
            Financial.installment_years <= filters.installment_years_max
        )
    if filters.monthly_payment_min is not None:
        financial_terms.append(
            Financial.monthly_payment_egp >= filters.monthly_payment_min
        )
    if filters.monthly_payment_max is not None:
        financial_terms.append(
            Financial.monthly_payment_egp <= filters.monthly_payment_max
        )
    if financial_terms:
        where.append(_financial_exists(financial_terms))

    # -- state (btree: ix_properties_delivery_year) -------------------------
    if filters.finishing:
        where.append(Property.finishing.in_(filters.finishing))
    if filters.furnished is not None:
        where.append(Property.furnished.is_(filters.furnished))
    if filters.delivery_year_min is not None:
        where.append(Property.delivery_year >= filters.delivery_year_min)
    if filters.delivery_year_max is not None:
        where.append(Property.delivery_year <= filters.delivery_year_max)
    if filters.completion_status:
        where.append(Property.completion_status.in_(filters.completion_status))
    if filters.resale is not None:
        where.append(Property.resale.is_(filters.resale))

    # -- JSONB features (GIN: ix_properties_features) ------------------------
    if filters.amenities:
        where.append(_amenities_all(filters.amenities))
    if filters.markers:
        where.append(_markers_any(filters.markers))

    # -- developer / platform --------------------------------------------------
    if filters.developer:
        where.append(Property.developer_name.in_(filters.developer))
    if filters.developer_prefix:
        prefix = _escape_like(filters.developer_prefix)
        where.append(
            Property.developer_name.ilike(f"{prefix}%", escape="\\")
        )
    if filters.platform:
        where.append(_platform_any(filters.platform))

    # -- location (btree: ix_properties_location_id; EXISTS for names) -------
    if filters.location_ids:
        where.append(Property.location_id.in_(filters.location_ids))
    if filters.governorates or filters.cities or filters.compounds:
        where.append(_location_any(filters.governorates, filters.cities, filters.compounds))

    # -- geo (GiST: ix_properties_geom) -----------------------------------------
    if filters.has_geo_point and filters.radius_m is not None:
        assert filters.lat is not None and filters.lng is not None  # has_geo_point
        where.append(
            func.ST_DWithin(
                Property.geom,
                _point_geography(filters.lat, filters.lng),
                filters.radius_m,
            )
        )

    # -- full text (GIN: ix_properties_tsv) ---------------------------------------
    if filters.q:
        where.append(Property.tsv.op("@@")(func.plainto_tsquery("simple", filters.q)))

    return where


def _financial_exists(terms: list[ColumnElement[bool]]) -> ColumnElement[bool]:
    """Financial filters reach into the 1:1 ``financials`` of *any* listing
    linked to the property — a correlated EXISTS so the property row is
    returned once regardless of how many listings match."""
    return (
        select(literal(1))
        .select_from(Financial)
        .join(ScrapedListing, Financial.listing_id == ScrapedListing.id)
        .where(ScrapedListing.property_id == Property.id, *terms)
        .correlate(Property)  # keep financials/listings in the inner FROM even
        .exists()             # if the outer query ever joins them
    )


def _amenities_all(amenities: list[str]) -> ColumnElement[bool]:
    """Property offers *all* requested amenities: JSONB containment
    ``features @> '{"amenities": [...]}'`` — array containment means
    "contains every element", and the GIN index on ``features`` serves it."""
    return Property.features.contains({"amenities": amenities})


def _markers_any(markers: list[str]) -> ColumnElement[bool]:
    """Any-of over ``features->'markers'``: an OR of single-element
    containments (one GIN-probe per marker — the marker list is tiny)."""
    return or_(
        *(Property.features.contains({"markers": [marker]}) for marker in markers)
    )


def _platform_any(platforms: list[str]) -> ColumnElement[bool]:
    """At least one listing of the property comes from these platforms."""
    return (
        select(literal(1))
        .select_from(ScrapedListing)
        .where(
            ScrapedListing.property_id == Property.id,
            ScrapedListing.platform.in_(platforms),
        )
        .correlate(Property)
        .exists()
    )


def _canonical_city_key(value: str) -> str:
    """``New Cairo`` / ``new cairo`` → ``new_cairo`` (the CITY_CANONICAL
    key form — underscored, lowercased)."""
    return value.strip().lower().replace(" ", "_")


def _location_any(
    governorates: list[str] | None,
    cities: list[str] | None,
    compounds: list[str] | None,
) -> ColumnElement[bool]:
    """One EXISTS against the property's ``locations`` row: the value may
    match the governorate, the canonical city key, or a compound name.

    ``locations`` is a ~130-row table, so the small ``lower()``/
    ``replace()`` expressions on the display columns cost nothing and
    free the API from knowing which form the caller typed
    (``new_cairo`` / ``New Cairo`` / ``palm hills``). The city match
    compares the *canonical key form* on both sides: a compound row's
    ``name_normalized`` is its compound key, so the city is matched via
    its display column normalized to the underscore form (``New Cairo``
    → ``new_cairo``) — exactly how ``CITY_CANONICAL`` keys look.
    """
    conditions: list[ColumnElement[bool]] = []
    if governorates:
        conditions.append(
            or_(
                func.lower(Location.governorate).in_(
                    [g.lower() for g in governorates]
                ),
                func.lower(Location.city).in_([g.lower() for g in governorates]),
            )
        )
    if cities:
        city_keys = [_canonical_city_key(c) for c in cities]
        conditions.append(
            or_(
                # city-only rows: name_normalized *is* the city key
                Location.name_normalized.in_(city_keys),
                # compound rows: normalize the display city to key form
                func.replace(func.lower(Location.city), " ", "_").in_(city_keys),
            )
        )
    if compounds:
        compound_keys = [normalize_name_key(c) or c for c in compounds]
        conditions.append(
            or_(
                Location.name_normalized.in_(compound_keys),
                func.lower(Location.compound).in_([c.lower() for c in compounds]),
            )
        )
    return (
        select(literal(1))
        .select_from(Location)
        .where(Location.id == Property.location_id, or_(*conditions))
        .correlate(Property)  # explicit: the outer query may join locations
        .exists()
    )


# ---------------------------------------------------------------------------
# ORDER BY
# ---------------------------------------------------------------------------


def build_order(filters: PropertySearchFilters) -> list[Any]:
    """ORDER BY list; every branch appends ``id`` as a deterministic
    tie-breaker so pagination never shuffles equal rows.

    Typed ``list[Any]``: ORDER BY terms are a mix of column attributes,
    computed expressions and nulls-last modifiers — a precise union here
    buys nothing (the select() call site accepts them all)."""
    sort = filters.sort
    if sort is SortField.RELEVANCE:
        rank = func.ts_rank(Property.tsv, func.plainto_tsquery("simple", filters.q))
        return [rank.desc().nulls_last(), Property.id]
    if sort is SortField.PRICE_ASC:
        return [Property.price_egp.asc().nulls_last(), Property.id]
    if sort is SortField.PRICE_DESC:
        return [Property.price_egp.desc().nulls_last(), Property.id]
    if sort is SortField.SIZE_ASC:
        return [Property.size_m2.asc().nulls_last(), Property.id]
    if sort is SortField.SIZE_DESC:
        return [Property.size_m2.desc().nulls_last(), Property.id]
    if sort is SortField.NEWEST:
        return [Property.created_at.desc(), Property.id]
    if sort is SortField.DELIVERY_ASC:
        return [Property.delivery_year.asc().nulls_last(), Property.id]
    if sort is SortField.DELIVERY_DESC:
        return [Property.delivery_year.desc().nulls_last(), Property.id]
    if sort is SortField.PRICE_PER_M2_ASC:
        return [_price_per_m2().asc().nulls_last(), Property.id]
    if sort is SortField.PRICE_PER_M2_DESC:
        return [_price_per_m2().desc().nulls_last(), Property.id]
    if sort is SortField.DISTANCE:
        assert filters.lat is not None and filters.lng is not None  # validated
        return [
            _distance_meters(filters.lat, filters.lng).asc().nulls_last(),
            Property.id,
        ]
    return [Property.id]


# ---------------------------------------------------------------------------
# Select builders (one per endpoint shape)
# ---------------------------------------------------------------------------


def build_property_select(filters: PropertySearchFilters) -> Select:
    """The listing-view select: the property row + its location columns +
    the count of underlying ads (the "5 listings for this unit" signal)."""
    listing_count = (
        select(func.count(ScrapedListing.id))
        .where(ScrapedListing.property_id == Property.id)
        .correlate(Property)
        .scalar_subquery()
    )
    return (
        select(
            Property,
            Location.governorate,
            Location.city,
            Location.compound,
            Location.name_normalized,
            listing_count.label("listing_count"),
        )
        .join(Location, Property.location_id == Location.id)
        .where(*build_where(filters))
        .order_by(*build_order(filters))
        .limit(filters.limit)
        .offset(filters.offset)
    )


def build_map_select(filters: PropertySearchFilters) -> Select:
    """The map-view select: light columns only — no descriptions, no
    features, no embedding — so a full map pane stays a small payload
    (§1: the 5 GB Render bandwidth cap is a first-class constraint)."""
    return (
        select(
            Property.id,
            Property.property_type,
            Property.bedrooms,
            Property.bathrooms,
            Property.size_m2,
            Property.price_egp,
            Property.geom,
            Location.compound,
            Location.city,
            Location.governorate,
        )
        .join(Location, Property.location_id == Location.id)
        .where(*build_where(filters))
        .order_by(*build_order(filters))
        .limit(filters.limit)
        .offset(filters.offset)
    )


def build_count_select(filters: PropertySearchFilters) -> Select:
    """Total matches for the filter set (no joins needed — every
    cross-table predicate is a correlated EXISTS)."""
    return select(func.count(Property.id)).where(*build_where(filters))


def build_facets_select(
    filters: PropertySearchFilters,
) -> dict[str, Select]:
    """Facet counts *within* the current filter set, minus each facet's own
    constraint — standard faceted-search semantics, where every count
    answers "what if I added this value on top of what I already
    filtered?".

    Implemented by rebuilding the WHERE list from a copy of the filters
    with that one group removed (never by predicate identity games): each
    facet is exactly ``build_where(filters minus this facet)``, so facet
    counts and result counts can never drift apart.
    """
    def without(**clear: Any) -> list[ColumnElement[bool]]:
        return build_where(filters.model_copy(update=clear))

    price_band_expr = case(
        *[
            (
                (
                    and_(Property.price_egp >= low, Property.price_egp < high)
                    if high is not None
                    else Property.price_egp >= low
                ),
                label,
            )
            for low, high, label in PRICE_BANDS
        ],
        else_=None,
    )

    def facet(column: Any, where: list[ColumnElement[bool]]) -> Select:
        return (
            select(column, func.count(Property.id))
            .where(*where)
            .group_by(column)
        )

    facets: dict[str, Select] = {
        "property_type": facet(
            Property.property_type, without(property_type=None)
        ),
        "bedrooms": facet(Property.bedrooms, without(bedrooms_min=None, bedrooms_max=None)),
        "bathrooms": facet(
            Property.bathrooms, without(bathrooms_min=None, bathrooms_max=None)
        ),
        "price_band": facet(price_band_expr, without(price_min=None, price_max=None)),
        "delivery_year": facet(
            Property.delivery_year, without(delivery_year_min=None, delivery_year_max=None)
        ),
        "finishing": facet(Property.finishing, without(finishing=None)),
        "completion_status": facet(
            Property.completion_status, without(completion_status=None)
        ),
    }

    # Compound facet: its own filter (the compound list) is cleared, but
    # the sibling location constraints — city and governorate — stay
    # active, so "compounds within New Cairo" does not degrade into
    # "compounds across the whole country" (disjunctive semantics: each
    # facet answers "what if I added this value on top of what is
    # already selected?", minus only its own constraint).
    compound_where = without(compounds=None, location_ids=None)
    facets["compound"] = (
        select(Location.compound, func.count(Property.id))
        .join(Property, Property.location_id == Location.id)
        .where(*compound_where)
        .group_by(Location.compound)
    )

    # City facet: same disjunctive rule — clear the city list only, keep
    # the compound/governorate filters. (The agent's query engine reads
    # it for "supply by city" charts; the read API may expose it too.)
    city_where = without(cities=None, location_ids=None)
    facets["city"] = (
        select(Location.city, func.count(Property.id))
        .join(Property, Property.location_id == Location.id)
        .where(*city_where)
        .group_by(Location.city)
    )

    # Governorate facet: same rule — clear the governorate list only,
    # keep the city/compound filters (choosing a city should narrow the
    # governorate facet to that city's governorate, not the country).
    governorate_where = without(governorates=None)
    facets["governorate"] = (
        select(Location.governorate, func.count(Property.id))
        .join(Property, Property.location_id == Location.id)
        .where(*governorate_where)
        .group_by(Location.governorate)
    )
    return facets


def build_price_stats_select(filters: PropertySearchFilters) -> Select:
    """min/avg/median/p90 of price and price/m² for the current filter set
    — the number line under the price slider. Medians and percentiles use
    ``percentile_cont`` (a plain sort-based aggregate, no extension)."""
    price_m2 = _price_per_m2()
    return select(
        func.count(Property.id).label("count"),
        func.min(Property.price_egp).label("min_price"),
        func.max(Property.price_egp).label("max_price"),
        func.avg(Property.price_egp).label("avg_price"),
        func.percentile_cont(0.5).within_group(Property.price_egp).label(
            "median_price"
        ),
        func.percentile_cont(0.9).within_group(Property.price_egp).label("p90_price"),
        func.min(price_m2).label("min_price_per_m2"),
        func.max(price_m2).label("max_price_per_m2"),
        func.avg(price_m2).label("avg_price_per_m2"),
        func.percentile_cont(0.5).within_group(price_m2).label("median_price_per_m2"),
        # API.md documents p90 for price/m² too (M13) — same aggregate,
        # same expression, one more label.
        func.percentile_cont(0.9).within_group(price_m2).label("p90_price_per_m2"),
    ).where(*build_where(filters))


def build_developer_prefix_query(prefix: str) -> Select:
    """Developer autocomplete: escaped prefix match + property counts."""
    escaped = _escape_like(prefix)
    return (
        select(
            Property.developer_name,
            func.count(Property.id).label("property_count"),
        )
        .where(
            Property.is_active.is_(True),
            Property.developer_name.isnot(None),
            Property.developer_name.ilike(f"{escaped}%", escape="\\"),
        )
        .group_by(Property.developer_name)
        .order_by(func.count(Property.id).desc())
        .limit(10)
    )


def build_platform_count_select() -> Select:
    """Listing counts per platform — the /meta endpoint's coverage table."""
    return select(ScrapedListing.platform, func.count(ScrapedListing.id)).group_by(
        ScrapedListing.platform
    )


# ---------------------------------------------------------------------------
# Hybrid semantic search (§4 Layer 3): vector + full-text, fused with RRF
# ---------------------------------------------------------------------------


def build_semantic_candidates_select(
    query: str, *, limit: int = 100
) -> Select:
    """Full-text candidate leg of the hybrid query.

    Ranked by ``ts_rank`` over the ``tsv`` generated column (GIN,
    ``simple`` config — normalization happened at write time); returns
    (id, rank) pairs the fuser combines with the vector leg's scores.
    """
    ts_query = func.plainto_tsquery("simple", query)
    return (
        select(Property.id, func.ts_rank(Property.tsv, ts_query).label("rank"))
        .where(Property.is_active.is_(True), Property.tsv.op("@@")(ts_query))
        .order_by(func.ts_rank(Property.tsv, ts_query).desc())
        .limit(limit)
    )


def build_semantic_vector_select(
    embedding: list[float], *, limit: int = 100
) -> Select:
    """Vector candidate leg: cosine distance over the HNSW halfvec index.

    The embedding arrives already truncated to 768 dims (the query-side
    half of the Matryoshka contract, §4 Layer 3); the cast mirrors the
    stored column type so the HNSW index serves the comparison.
    """
    vector = _halfvec_literal(embedding)
    return (
        select(
            Property.id,
            (literal(1.0) - Property.embedding.cosine_distance(vector)).label(
                "score"
            ),
        )
        .where(Property.is_active.is_(True))
        .order_by(Property.embedding.cosine_distance(vector))
        .limit(limit)
    )


def _halfvec_literal(embedding: list[float]) -> ColumnElement[Any]:
    """A parameterized ``halfvec`` bind from a float list.

    Rendered as a typed bind parameter (``%(param)s`` with a HALFVEC
    cast on the column comparison) so pgvector's bind processor formats
    the vector while the value stays a bound parameter — injection-safe
    by construction, and the HNSW index serves the comparison.
    """
    from pgvector.sqlalchemy.halfvec import HALFVEC

    dim = embedding_dimensions()
    return literal(embedding, type_=HALFVEC(dim)).self_group()


# The stored halfvec dimension (import kept local: models imports nothing
# from this module, and search imports models — the dimension constant is
# duplicated nowhere else).
def embedding_dimensions() -> int:
    from src.db.models import EMBEDDING_DIMENSIONS

    return EMBEDDING_DIMENSIONS


def reciprocal_rank_fusion(
    text_ranks: list[tuple[int, float]],
    vector_scores: list[tuple[int, float]],
    *,
    k: int = 60,
    limit: int = 20,
) -> list[tuple[int, float]]:
    """Fuse two ranked lists into one (RRF, §4 Layer 3).

    ``score(d) = Σ 1 / (k + rank_i(d))`` over both legs — rank-based, so
    incomparable score scales (ts_rank vs cosine similarity) never meet;
    ``k=60`` is the literature default, damping the head of either list
    so one leg cannot dominate. Pure function: unit-tested directly.
    """
    fused: dict[int, float] = {}
    for rank, (property_id, _score) in enumerate(text_ranks, start=1):
        fused[property_id] = fused.get(property_id, 0.0) + 1.0 / (k + rank)
    for rank, (property_id, _score) in enumerate(vector_scores, start=1):
        fused[property_id] = fused.get(property_id, 0.0) + 1.0 / (k + rank)
    ranked = sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))
    return ranked[:limit]


def compile_statement(statement: Select) -> str:
    """Compile to postgres SQL — used by unit tests and the live
    verification script to assert which predicates reach the database."""
    return str(
        statement.compile(
            dialect=postgresql.dialect(), compile_kwargs={"literal_binds": False}
        )
    )


__all__ = [
    "CACHE_MAX_OFFSET",
    "COMPLETION_STATUSES",
    "FINISHINGS",
    "MAX_MULTI_VALUES",
    "PAYMENT_SCHEMES",
    "PLATFORMS",
    "PRICE_BANDS",
    "PROPERTY_TYPES",
    "PropertySearchFilters",
    "SortField",
    "build_count_select",
    "build_developer_prefix_query",
    "build_facets_select",
    "build_map_select",
    "build_order",
    "build_platform_count_select",
    "build_price_stats_select",
    "build_property_select",
    "build_semantic_candidates_select",
    "build_semantic_vector_select",
    "build_where",
    "compile_statement",
    "reciprocal_rank_fusion",
]
