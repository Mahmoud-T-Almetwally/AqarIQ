"""Unit tests for the agent-side filter parsing & correction layer
(filters.py) — the guard every model-authored ``filters`` object
passes through before it may touch the query layer."""

from __future__ import annotations

import pytest

from src.agent.state import Criteria
from src.agent.tools.filters import parse_filters


class TestAliases:
    def test_canonical_keys_pass_through(self):
        result = parse_filters(
            {"price_min": 1_000_000, "price_max": 5_000_000,
             "property_type": ["apartment"]}
        )
        assert result.ok
        assert result.filters.price_min == 1_000_000
        assert result.filters.price_max == 5_000_000
        assert result.filters.property_type == ["apartment"]

    def test_budget_aliases_map_to_price_bounds(self):
        result = parse_filters(
            {"budget_min": "2M", "budget_max": "6.5M"}
        )
        assert result.ok
        assert result.filters.price_min == 2_000_000
        assert result.filters.price_max == 6_500_000

    def test_type_alias_and_plural(self):
        result = parse_filters({"type": ["apartments", "villas"]})
        assert result.ok
        assert result.filters.property_type == ["apartment", "villa"]

    def test_beds_alias(self):
        result = parse_filters({"beds": 3})
        assert result.ok
        assert result.filters.bedrooms_max == 3

    def test_location_words_route_cities_correctly(self):
        # M7's rule for model-authored filters: a city word lands in
        # cities, a compound word in compounds.
        result = parse_filters(
            {"location": ["New Cairo", "Palm Hills"]}
        )
        assert result.ok
        assert result.filters.cities == ["New Cairo"]
        assert result.filters.compounds == ["Palm Hills"]

    def test_arabic_location_routes_by_known_city(self):
        result = parse_filters({"location": ["المعادي"]})
        assert result.ok
        assert result.filters.cities == ["المعادي"]

    def test_year_aliases(self):
        result = parse_filters({"delivery": 2027})
        assert result.ok
        assert result.filters.delivery_year_max == 2027

    def test_finishing_and_payment_vocab(self):
        result = parse_filters(
            {"finish": ["finished"], "payment": ["installments"]}
        )
        assert result.ok
        assert result.filters.finishing == ["finished"]
        assert result.filters.payment_scheme == ["installments"]


class TestValueCoercion:
    def test_money_strings(self):
        for raw, expected in (
            ("5M", 5_000_000),
            ("5m", 5_000_000),
            ("5 million", 5_000_000),
            ("٥ مليون", 5_000_000),
            ("5,000,000", 5_000_000),
            ("700k", 700_000),
            (5_000_000, 5_000_000),
            ("12.5M", 12_500_000),
        ):
            result = parse_filters({"budget": raw})
            assert result.ok, f"budget={raw!r}: {result.errors}"
            assert result.filters.price_max == expected, raw
            if isinstance(raw, str):
                # the coercion is on the record
                assert any(
                    "EGP" in c for c in result.corrections
                ), raw

    def test_uncoercible_money_is_an_error(self):
        result = parse_filters({"budget": "banana"})
        assert not result.ok
        assert any("EGP amount" in e for e in result.errors)
        assert result.filters is not None  # still a valid (base) filter set
        assert result.filters.price_max is None

    def test_arabic_digits_in_numbers(self):
        result = parse_filters({"bedrooms": "٣"})
        assert result.ok
        assert result.filters.bedrooms_max == 3

    def test_bool_coercion_for_resale(self):
        assert parse_filters({"resale": "true"}).filters.resale is True
        assert parse_filters({"resale": "primary"}).filters.resale is False
        result = parse_filters({"resale": "maybe"})
        assert not result.ok  # unguessable → retry-worthy error

    def test_unknown_vocab_values_dropped_with_note(self):
        result = parse_filters({"type": ["apartment", "spaceship"]})
        assert result.ok
        assert result.filters.property_type == ["apartment"]
        assert any("spaceship" in c for c in result.corrections)

    def test_all_vocab_unknown_is_an_error(self):
        result = parse_filters({"type": ["spaceship", "yurt"]})
        assert not result.ok

    def test_comma_separated_string_list(self):
        result = parse_filters({"type": "apartment, villa"})
        assert result.ok
        assert result.filters.property_type == ["apartment", "villa"]


class TestRangeRepair:
    def test_inverted_price_range_is_swapped(self):
        result = parse_filters(
            {"price_min": 5_000_000, "price_max": 2_000_000}
        )
        assert result.ok
        assert result.filters.price_min == 2_000_000
        assert result.filters.price_max == 5_000_000
        assert any("swapped" in c for c in result.corrections)

    def test_inverted_delivery_year_swapped(self):
        result = parse_filters(
            {"year_min": 2030, "year_max": 2026}
        )
        assert result.ok
        assert result.filters.delivery_year_min == 2026
        assert result.filters.delivery_year_max == 2030


class TestUnknownKeys:
    def test_unknown_keys_dropped_not_fatal(self):
        result = parse_filters(
            {"budget": "5M", "colour": "blue", "vibes": "immaculate"}
        )
        assert result.ok
        assert result.dropped_keys == ["colour", "vibes"]
        assert result.filters.price_max == 5_000_000

    def test_non_object_filters_is_an_error(self):
        result = parse_filters("under 5M")
        assert not result.ok
        assert any("JSON object" in e for e in result.errors)


class TestContractValidation:
    def test_constraint_violation_drops_the_field(self):
        # A negative price violates the contract; the field drops (a
        # narrower filter set is a safe fallback), not the call.
        result = parse_filters({"budget": -5_000_000, "beds": 3})
        assert result.filters.price_max is None
        assert result.filters.bedrooms_max == 3

    def test_out_of_range_year_dropped(self):
        result = parse_filters({"year": 3024})
        assert result.ok is False or result.filters.delivery_year_max is None

    def test_validated_through_the_read_api_contract(self):
        result = parse_filters(
            {"budget": "10M", "type": ["apartment"], "city": ["New Cairo"],
             "beds": 2, "resale": False}
        )
        assert result.ok
        filters = result.filters
        assert filters.price_max == 10_000_000
        assert filters.property_type == ["apartment"]
        assert filters.cities == ["New Cairo"]
        assert filters.bedrooms_max == 2
        assert filters.resale is False


class TestSessionBase:
    def test_call_inherits_unmentioned_session_slots(self):
        criteria = Criteria(
            budget_max_egp=7_000_000, property_types=["villa"],
            compounds=["Palm Hills"],
        )
        result = parse_filters({"beds": 3}, base=criteria)
        assert result.ok
        assert result.filters.price_max == 7_000_000
        assert result.filters.property_type == ["villa"]
        assert result.filters.compounds == ["Palm Hills"]
        assert result.filters.bedrooms_max == 3

    def test_call_overrides_the_session_slot(self):
        criteria = Criteria(budget_max_egp=7_000_000)
        result = parse_filters({"budget": "3M"}, base=criteria)
        assert result.ok
        assert result.filters.price_max == 3_000_000

    def test_base_mapping_accepted(self):
        result = parse_filters(
            {"beds": 3}, base={"budget_max_egp": 5_000_000}
        )
        assert result.ok
        assert result.filters.price_max == 5_000_000

    def test_empty_call_returns_the_session_filters(self):
        criteria = Criteria(property_types=["chalet"])
        result = parse_filters({}, base=criteria)
        assert result.ok
        assert result.filters.property_type == ["chalet"]


@pytest.mark.parametrize(
    "raw",
    [
        {"budget": "5M"},
        {"type": "apartments"},
        {"location": ["New Cairo"]},
        {"price_min": 1_000_000, "price_max": 4_000_000},
        {"beds": 3, "baths": 2},
        {"year": 2027, "finish": "finished"},
        {"resale": True, "payment": "cash"},
        {"size": 200},
    ],
)
def test_common_model_phrasings_all_parse_ok(raw):
    result = parse_filters(raw)
    assert result.ok, result.errors
    assert result.filters is not None
