"""Tests for src/db/search.py — the filter contract and query builders.

Compiled against the postgres dialect (no server needed): each test
asserts *which predicates reach the WHERE clause* and that the
index-designed operators (tsv @@, ST_DWithin, JSONB @>, EXISTS) are the
ones emitted. Live execution against real Postgres+PostGIS happens in
the verification script, not here.
"""

from __future__ import annotations

from decimal import Decimal

import pytest

from src.db.search import (
    MAX_MULTI_VALUES,
    PRICE_BANDS,
    PropertySearchFilters,
    SortField,
    build_count_select,
    build_developer_prefix_query,
    build_facets_select,
    build_map_select,
    build_price_stats_select,
    build_property_select,
    build_where,
    compile_statement,
)


def sql_of(filters: PropertySearchFilters, builder=build_property_select) -> str:
    return compile_statement(builder(filters))


class TestFilterValidation:
    def test_empty_filters_are_valid(self):
        filters = PropertySearchFilters()
        assert filters.property_type is None
        assert filters.sort is SortField.NEWEST

    def test_unknown_property_type_rejected(self):
        with pytest.raises(Exception, match="unknown property_type"):
            PropertySearchFilters(property_type=["castle"])

    def test_unknown_finishing_rejected(self):
        with pytest.raises(Exception, match="unknown finishing"):
            PropertySearchFilters(finishing=["gold_plated"])

    def test_unknown_platform_rejected(self):
        with pytest.raises(Exception, match="unknown platform"):
            PropertySearchFilters(platform=["aqarmap"])

    def test_empty_list_means_no_filter(self):
        filters = PropertySearchFilters(property_type=[])
        assert filters.property_type is None

    def test_multi_values_deduplicated_and_sorted(self):
        filters = PropertySearchFilters(property_type=["villa", "apartment", "villa"])
        assert filters.property_type == ["apartment", "villa"]

    def test_price_min_above_max_rejected(self):
        with pytest.raises(Exception, match="price_min must be <= price_max"):
            PropertySearchFilters(price_min=5_000_000, price_max=1_000_000)

    @pytest.mark.parametrize(
        ("min_field", "max_field", "low", "high"),
        [
            ("bedrooms_min", "bedrooms_max", 10, 5),
            ("size_min_m2", "size_max_m2", 500, 100),
            ("down_payment_min", "down_payment_max", 10, 5),
            ("delivery_year_min", "delivery_year_max", 2035, 2020),
        ],
    )
    def test_all_ranges_checked(
        self, min_field: str, max_field: str, low: int, high: int
    ):
        with pytest.raises(Exception, match="must be <="):
            PropertySearchFilters(**{min_field: low, max_field: high})

    def test_lat_without_lng_rejected(self):
        with pytest.raises(Exception, match="lat and lng must be provided together"):
            PropertySearchFilters(lat=30.05)

    def test_radius_without_point_rejected(self):
        with pytest.raises(Exception, match="radius_m requires lat and lng"):
            PropertySearchFilters(radius_m=1000)

    def test_relevance_sort_requires_q(self):
        with pytest.raises(Exception, match="sort=relevance requires q"):
            PropertySearchFilters(sort=SortField.RELEVANCE)

    def test_distance_sort_requires_point(self):
        with pytest.raises(Exception, match="sort=distance requires lat and lng"):
            PropertySearchFilters(sort=SortField.DISTANCE)

    def test_q_is_arabic_normalized(self):
        # Arabic-Indic digits + diacritics + tatweel normalize away, and
        # word numerals fold into digits ("١٠ مليون" → 10000000).
        filters = PropertySearchFilters(q="شـقــة ١٠ مليون")
        assert filters.q == "شقة 10000000"

    def test_developer_prefix_normalized(self):
        filters = PropertySearchFilters(developer_prefix="Palm  Hills")
        assert filters.developer_prefix == "Palm Hills"

    def test_multi_select_cap_enforced(self):
        with pytest.raises(Exception, match="too many"):
            PropertySearchFilters(compounds=[f"c{i}" for i in range(MAX_MULTI_VALUES + 1)])

    def test_blank_entries_dropped(self):
        filters = PropertySearchFilters(compounds=["  ", "Palm Hills", ""])
        assert filters.compounds == ["Palm Hills"]

    def test_limit_bounds(self):
        with pytest.raises(Exception):
            PropertySearchFilters(limit=101)
        with pytest.raises(Exception):
            PropertySearchFilters(limit=0)

    def test_unknown_query_params_ignored(self):
        # A cache-buster must not break the search (extra="ignore").
        filters = PropertySearchFilters.model_validate(
            {"price_min": 100, "_": "12345"}  # type: ignore[dict-item]
        )
        assert filters.price_min == Decimal(100)

    def test_cache_key_is_deterministic_and_normalization_stable(self):
        a = PropertySearchFilters(price_min="1000000", q="شقة ١٠")
        b = PropertySearchFilters(price_min=1_000_000, q="شقة 10")
        assert a.cache_key() == b.cache_key()

    def test_cache_key_distinguishes_filters(self):
        a = PropertySearchFilters(price_min=1_000_000)
        b = PropertySearchFilters(price_min=2_000_000)
        assert a.cache_key() != b.cache_key()

    def test_cacheability_shallow_pages_only(self):
        assert PropertySearchFilters(offset=0).is_cacheable()
        assert not PropertySearchFilters(offset=500).is_cacheable()


class TestWherePredicates:
    def test_default_filters_active_only(self):
        sql = sql_of(PropertySearchFilters())
        assert "properties.is_active IS true" in sql

    def test_include_inactive_drops_predicate(self):
        sql = sql_of(PropertySearchFilters(include_inactive=True))
        # The only is_active reference must be gone from WHERE.
        assert "properties.is_active IS true" not in sql

    def test_property_type_in_list(self):
        sql = sql_of(PropertySearchFilters(property_type=["apartment", "villa"]))
        assert "properties.property_type IN" in sql

    def test_price_bounds(self):
        sql = sql_of(PropertySearchFilters(price_min=1_000_000, price_max=5_000_000))
        assert "properties.price_egp >=" in sql
        assert "properties.price_egp <=" in sql

    def test_amenities_use_jsonb_containment(self):
        sql = sql_of(PropertySearchFilters(amenities=["pool", "elevator"]))
        assert "features @>" in sql  # GIN-indexable containment, no ILIKE
        assert "ILIKE" not in sql

    def test_markers_use_jsonb_containment(self):
        sql = sql_of(PropertySearchFilters(markers=["ivilla"]))
        assert "features @>" in sql

    def test_full_text_uses_tsv(self):
        sql = sql_of(PropertySearchFilters(q="شقة"))
        assert "tsv @@" in sql
        assert "plainto_tsquery" in sql
        assert "ILIKE" not in sql

    def test_geo_radius_uses_st_dwithin(self):
        sql = sql_of(PropertySearchFilters(lat=30.05, lng=31.47, radius_m=5000))
        assert "ST_DWithin" in sql
        assert "ST_SetSRID(ST_MakePoint" in sql

    def test_finishing_in_list(self):
        sql = sql_of(PropertySearchFilters(finishing=["finished"]))
        assert "properties.finishing IN" in sql

    def test_resale_boolean(self):
        sql = sql_of(PropertySearchFilters(resale=True))
        assert "properties.resale IS true" in sql

    def test_financial_filters_reach_exists(self):
        filters = PropertySearchFilters(
            payment_scheme=["installments"], installment_years_min=5
        )
        sql = sql_of(filters)
        assert "EXISTS" in sql
        assert "financials" in sql
        assert "payment_scheme IN" in sql
        assert "installment_years >=" in sql

    def test_platform_filter_uses_listing_exists(self):
        sql = sql_of(PropertySearchFilters(platform=["nawy"]))
        assert "EXISTS" in sql
        assert "scraped_listings.platform IN" in sql

    def test_location_ids_in_list(self):
        sql = sql_of(PropertySearchFilters(location_ids=[1, 2, 3]))
        assert "properties.location_id IN" in sql

    def test_cities_match_normalized_or_display(self):
        sql = sql_of(PropertySearchFilters(cities=["new_cairo"]))
        assert "name_normalized" in sql
        assert "lower(locations.city)" in sql

    def test_developer_prefix_is_escaped(self):
        sql = sql_of(PropertySearchFilters(developer_prefix="Palm%Hills_"))
        assert "ILIKE" in sql
        assert "ESCAPE" in sql

    def test_no_predicates_without_filters(self):
        where = build_where(PropertySearchFilters(include_inactive=True))
        assert where == []  # an unfiltered search is a plain table scan


class TestOrder:
    @pytest.mark.parametrize(
        ("sort", "expected"),
        [
            (SortField.PRICE_ASC, "price_egp ASC"),
            (SortField.PRICE_DESC, "price_egp DESC"),
            (SortField.SIZE_ASC, "size_m2 ASC"),
            (SortField.NEWEST, "created_at DESC"),
            (SortField.DELIVERY_DESC, "delivery_year DESC"),
        ],
    )
    def test_order_expressions(self, sort: SortField, expected: str):
        filters = PropertySearchFilters(sort=sort)
        sql = compile_statement(
            build_property_select(filters),
        )
        assert expected in sql

    def test_relevance_uses_ts_rank(self):
        filters = PropertySearchFilters(q="شقة", sort=SortField.RELEVANCE)
        sql = compile_statement(build_property_select(filters))
        assert "ts_rank" in sql

    def test_distance_uses_st_distance(self):
        filters = PropertySearchFilters(
            lat=30.05, lng=31.47, sort=SortField.DISTANCE
        )
        sql = compile_statement(build_property_select(filters))
        assert "ST_Distance" in sql

    def test_price_per_m2_uses_nullif(self):
        filters = PropertySearchFilters(sort=SortField.PRICE_PER_M2_ASC)
        sql = compile_statement(build_property_select(filters))
        assert "nullif" in sql

    def test_nulls_sort_last(self):
        sql = sql_of(PropertySearchFilters(sort=SortField.PRICE_ASC))
        assert "NULLS LAST" in sql


class TestSelectShapes:
    def test_list_select_has_location_and_listing_count(self):
        sql = sql_of(PropertySearchFilters())
        assert "locations.governorate" in sql
        assert "count(scraped_listings.id)" in sql
        assert "LIMIT" in sql and "OFFSET" in sql

    def test_map_select_is_light(self):
        sql = sql_of(PropertySearchFilters(), builder=build_map_select)
        for heavy in (
            "description_normalized", "features", "embedding", "tsv",
            "image_urls", "floor_plan_urls",
        ):
            assert heavy not in sql, f"map select must not carry {heavy}"
        assert "ST_AsBinary(properties.geom)" in sql

    def test_count_select_is_bare(self):
        sql = sql_of(PropertySearchFilters(), builder=build_count_select)
        assert sql.startswith("SELECT count(properties.id)")
        assert "LIMIT" not in sql

    def test_price_stats_has_percentiles(self):
        sql = sql_of(PropertySearchFilters(), builder=build_price_stats_select)
        assert "percentile_cont" in sql

    def test_pagination_applied(self):
        sql = sql_of(PropertySearchFilters(limit=7, offset=21))
        assert "LIMIT" in sql and "OFFSET" in sql


class TestFacets:
    def test_all_facet_keys_present(self):
        facets = build_facets_select(PropertySearchFilters())
        assert set(facets) == {
            "property_type", "bedrooms", "bathrooms", "price_band",
            "delivery_year", "finishing", "completion_status", "compound",
            "governorate", "city",
        }

    def test_facets_compile(self):
        filters = PropertySearchFilters(
            property_type=["apartment"], price_min=1_000_000, cities=["new_cairo"]
        )
        for name, stmt in build_facets_select(filters).items():
            compile_statement(stmt)

    def test_facet_excludes_own_filter(self):
        """The disjunctive property: filtering to apartments must not
        constrain the property_type facet's own counts."""
        filters = PropertySearchFilters(property_type=["apartment"])
        type_facet = build_facets_select(filters)["property_type"]
        sql = compile_statement(type_facet)
        assert "property_type IN" not in sql

    def test_facet_keeps_other_filters(self):
        filters = PropertySearchFilters(
            property_type=["apartment"], price_min=1_000_000
        )
        type_facet = build_facets_select(filters)["property_type"]
        sql = compile_statement(type_facet)
        assert "price_egp >=" in sql  # the other filter survives

    def test_price_band_uses_case(self):
        filters = PropertySearchFilters()
        sql = compile_statement(build_facets_select(filters)["price_band"])
        assert "CASE" in sql
        # one arm per band (each rendered twice: statement + inline params)
        assert sql.count("WHEN (") >= len(PRICE_BANDS)
        assert "price_egp >=" in sql
        assert "GROUP BY" in sql

    def test_compound_facet_joins_locations(self):
        filters = PropertySearchFilters()
        sql = compile_statement(build_facets_select(filters)["compound"])
        assert "JOIN locations" in sql or "JOIN properties" in sql


class TestDeveloperPrefix:
    def test_prefix_escaped(self):
        sql = compile_statement(build_developer_prefix_query("Pal_m%"))
        assert "ILIKE" in sql
        assert "ESCAPE" in sql

    def test_counts_and_groups(self):
        sql = compile_statement(build_developer_prefix_query("Palm"))
        assert "GROUP BY" in sql
        assert "count(properties.id)" in sql


class TestSqlInjectionSafety:
    def test_text_never_reaches_like(self):
        sql = sql_of(PropertySearchFilters(q="%'; DROP TABLE properties; --"))
        assert "DROP TABLE" not in sql
        assert "tsv @@" in sql  # bound as a parameter through plainto_tsquery

    def test_prefix_wildcards_neutralized(self):
        sql = sql_of(PropertySearchFilters(developer_prefix="%;--"))
        # The raw % is escaped (\\%) before ILIKE — no arbitrary pattern.
        assert "\\%" in sql or "ESCAPE" in sql
