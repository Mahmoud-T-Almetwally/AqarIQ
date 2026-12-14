"""Agent-side filter parsing & correction (the tool-call guard layer).

Chart, report and survey tool calls carry a ``filters`` object — the
*same* filter vocabulary the browsing/market-stats surfaces accept
(the ``PropertySearchFilters`` contract). The model proposes; this
module disposes: a raw, model-authored filter dict is never trusted
verbatim. Instead it goes through one pipeline that every tool shares:

1. **Alias resolution** — the model's phrasing (``budget``,
   ``max_price``, ``type``, ``beds``, ``location`` …) maps onto the
   canonical contract fields (``price_max``, ``property_type``,
   ``bedrooms_min`` …).
2. **Value coercion** — money arrives as ``"5M"`` / ``"٥ مليون"`` /
   ``"5,000,000"`` and becomes an EGP integer; Arabic-Indic digits,
   word numerals, thousands separators and sloppy booleans are
   normalized; vocabulary values (types, finishing, payment schemes)
   are singularized and matched against the canonical sets.
3. **Range repair** — inverted ranges (``min > max``) are swapped,
   not rejected; the note rides along as a correction.
4. **Contract validation** — the payload is validated through
   :class:`~src.db.search.PropertySearchFilters` itself, so the agent
   can never express a filter the read API could not.

The result is one of three outcomes, exactly the two the tool-call
spec asks for plus the quiet middle:

* **valid + corrections** — best-effort fixes were applied (the
  corrections list says what changed; the call proceeds);
* **errors** — problems a fix could not guess (the values are
  nonsense). The caller feeds these back to the model for a retry
  (the error-feedback loop), and only after the retry budget is spent
  does the best-effort floor apply;
* unknown keys are *dropped with a note*, never fatal — a hallucinated
  key must not sink an otherwise good call.

The session's accumulated :class:`~src.agent.state.Criteria` ride
along as the ``base``: a call that omits a slot inherits the slot the
user already stated in conversation, so "ارسم جراف للأسعار" after a
budget discussion stays inside the budget.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any
from collections.abc import Mapping

from pydantic import ValidationError

from src.agent.state import Criteria
from src.db.search import (
    FINISHINGS,
    PAYMENT_SCHEMES,
    PROPERTY_TYPES,
    PropertySearchFilters,
)

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

# The filterable columns exposed to the model (chart/report/survey calls).
# Keyed by alias → canonical contract field; the canonical names are
# their own aliases so a correct call passes through untouched.
_KEY_ALIASES: dict[str, str] = {
    # money
    "price_min": "price_min",
    "min_price": "price_min",
    "price_from": "price_min",
    "from_price": "price_min",
    "minimum_price": "price_min",
    "budget_min": "price_min",
    "budget_min_egp": "price_min",
    "price_max": "price_max",
    "max_price": "price_max",
    "price_to": "price_max",
    "to_price": "price_max",
    "maximum_price": "price_max",
    "budget_max": "price_max",
    "budget_max_egp": "price_max",
    "budget": "price_max",
    # identity facets
    "property_type": "property_type",
    "property_types": "property_type",
    "type": "property_type",
    "types": "property_type",
    "unit_type": "property_type",
    "kind": "property_type",
    "bedrooms_min": "bedrooms_min",
    "min_bedrooms": "bedrooms_min",
    "min_beds": "bedrooms_min",
    "beds_min": "bedrooms_min",
    "bedrooms_max": "bedrooms_max",
    "max_bedrooms": "bedrooms_max",
    "max_beds": "bedrooms_max",
    "beds_max": "bedrooms_max",
    "bedrooms": "bedrooms_max",
    "beds": "bedrooms_max",
    "bathrooms_min": "bathrooms_min",
    "min_bathrooms": "bathrooms_min",
    "min_baths": "bathrooms_min",
    "bathrooms_max": "bathrooms_max",
    "max_bathrooms": "bathrooms_max",
    "max_baths": "bathrooms_max",
    "bathrooms": "bathrooms_max",
    "baths": "bathrooms_max",
    "size_min_m2": "size_min_m2",
    "min_size_m2": "size_min_m2",
    "min_size": "size_min_m2",
    "size_min": "size_min_m2",
    "area_min": "size_min_m2",
    "size_max_m2": "size_max_m2",
    "max_size_m2": "size_max_m2",
    "max_size": "size_max_m2",
    "size_max": "size_max_m2",
    "area_max": "size_max_m2",
    "size": "size_max_m2",
    "area": "size_max_m2",
    "sqm": "size_max_m2",
    # state
    "finishing": "finishing",
    "finish": "finishing",
    "finishing_level": "finishing",
    "delivery_year_min": "delivery_year_min",
    "min_delivery_year": "delivery_year_min",
    "year_min": "delivery_year_min",
    "delivery_year_max": "delivery_year_max",
    "max_delivery_year": "delivery_year_max",
    "year_max": "delivery_year_max",
    "delivery_year": "delivery_year_max",
    "year": "delivery_year_max",
    "delivery": "delivery_year_max",
    "resale": "resale",
    "is_resale": "resale",
    "secondary": "resale",
    "payment_scheme": "payment_scheme",
    "payment": "payment_scheme",
    "payment_type": "payment_scheme",
    "down_payment_max": "down_payment_max",
    "down_payment_max_egp": "down_payment_max",
    "max_down_payment": "down_payment_max",
    "down_payment": "down_payment_max",
    "downpayment": "down_payment_max",
    # locations
    "compounds": "compounds",
    "compound": "compounds",
    "compound_name": "compounds",
    "cities": "cities",
    "city": "cities",
    "city_name": "cities",
    "governorates": "governorates",
    "governorate": "governorates",
    "location": "location_words",
    "locations": "location_words",
    "area_name": "location_words",
    "place": "location_words",
    "amenities": "amenities",
    "features": "amenities",
    "amenity": "amenities",
}

# Range pairs repaired (swapped) rather than rejected.
_RANGE_PAIRS: tuple[tuple[str, str], ...] = (
    ("price_min", "price_max"),
    ("bedrooms_min", "bedrooms_max"),
    ("bathrooms_min", "bathrooms_max"),
    ("size_min_m2", "size_max_m2"),
    ("delivery_year_min", "delivery_year_max"),
    ("down_payment_min", "down_payment_max"),
)

# Fields whose values come from a closed vocabulary, with the set.
_VOCAB_FIELDS: dict[str, frozenset[str]] = {
    "property_type": PROPERTY_TYPES,
    "finishing": FINISHINGS,
    "payment_scheme": PAYMENT_SCHEMES,
}

# Well-known city names (display forms): a raw ``location`` value that
# names a city must land in ``cities`` — the compounds slot can only
# ever match compound rows (M7's rule, applied to model-authored
# filters the same way the heuristic applies it to user words).
_KNOWN_CITY_WORDS: frozenset[str] = frozenset(
    {
        "New Cairo", "القاهرة الجديدة", "Sheikh Zayed", "الشيخ زايد",
        "North Coast", "الساحل الشمالي", "El Gouna", "الجونة",
        "Mostakbal City", "المستقبل", "6th October", "السادس من أكتوبر",
        "أكتوبر", "October City", "Maadi", "المعادي", "Heliopolis",
        "مصر الجديدة", "Cairo", "القاهرة", "Giza", "الجيزة",
        "Alexandria", "الإسكندرية", "الاسكندرية", "Ain Sokhna", "العين السخنة",
    }
)

_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

# Word numerals the money coercion understands (Arabic + English).
_MILLION_WORDS = ("million", "مليون", "مليونين", "ملايين", "m")
_THOUSAND_WORDS = ("thousand", "ألف", "الف", "k", "آلاف")


@dataclass
class FilterParseResult:
    """The outcome of parsing one model-authored filter object.

    ``filters`` is ``None`` only when the raw object was unusable at
    all (not a mapping); a dict with garbage inside still yields a
    valid (possibly narrower) filter set plus the errors that
    describe what was dropped.
    """

    filters: PropertySearchFilters | None
    corrections: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    dropped_keys: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


# ---------------------------------------------------------------------------
# Value coercion (each returns None when the value is unfixable garbage)
# ---------------------------------------------------------------------------


def _coerce_money(value: Any) -> int | None:
    """EGP amounts: ``5000000``, ``"5M"``, ``"٥ مليون"``, ``"5,000,000"``."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    if not isinstance(value, str):
        return None
    text = value.translate(_ARABIC_DIGITS).strip().lower()
    text = text.replace("٫", ".").replace(",", "").replace("،", "").strip()
    match = re.match(r"^(\d+(?:\.\d+)?)\s*(.*)$", text)
    if not match:
        return None
    try:
        amount = float(match.group(1))
    except ValueError:
        return None
    unit = match.group(2).strip()
    if unit in _MILLION_WORDS:
        amount *= 1_000_000
    elif unit in _THOUSAND_WORDS:
        amount *= 1_000
    elif unit and not re.match(r"^(egp|جنيه|جنيهات)?$", unit):
        # An unexpected trailing word ("5 bananas") is not money.
        return None
    return int(round(amount))


def _coerce_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if not isinstance(value, str):
        return None
    text = value.translate(_ARABIC_DIGITS).strip()
    try:
        return int(float(text.replace(",", "")))
    except ValueError:
        return None


def _coerce_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value) if value in (0, 1) else None
    if not isinstance(value, str):
        return None
    text = value.translate(_ARABIC_DIGITS).strip().lower()
    if text in ("true", "yes", "1", "resale", "secondary", "ريسيل", "سوق ثانوي"):
        return True
    if text in ("false", "no", "0", "primary", "new", "جديد", "من المالك"):
        return False
    return None


def _normalize_vocab_token(token: str) -> str:
    """One vocabulary value: lowercase, singular, spacing-normalized."""
    cleaned = token.translate(_ARABIC_DIGITS).strip().lower().replace("-", "_")
    cleaned = re.sub(r"\s+", "_", cleaned)
    if len(cleaned) > 3 and cleaned.endswith("s") and not cleaned.endswith("ss"):
        singular = cleaned[:-1]
        if singular in PROPERTY_TYPES or singular in FINISHINGS:
            return singular
    return cleaned


def _coerce_vocab_list(value: Any, vocab: frozenset[str]) -> tuple[list[str], list[str]]:
    """Values → (valid canonical values, dropped values). A bare string is
    one value; a model that answers ``"apartment, villa"`` still works."""
    if isinstance(value, str):
        raw_items = [part.strip() for part in value.split(",")]
    elif isinstance(value, (list, tuple)):
        raw_items = list(value)
    else:
        return [], []
    valid: list[str] = []
    dropped: list[str] = []
    for item in raw_items:
        if not isinstance(item, str):
            dropped.append(repr(item))
            continue
        token = _normalize_vocab_token(item)
        if token in vocab:
            if token not in valid:
                valid.append(token)
        else:
            dropped.append(item)
    return valid, dropped


def _coerce_str_list(value: Any) -> list[str] | None:
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        return None
    cleaned = [str(v).strip() for v in items if isinstance(v, (str, int)) and str(v).strip()]
    return cleaned or None


def _split_location_words(values: list[str]) -> tuple[list[str], list[str]]:
    """Raw location words → (compounds, cities) by the known-city rule."""
    compounds: list[str] = []
    cities: list[str] = []
    for value in values:
        if value in _KNOWN_CITY_WORDS:
            if value not in cities:
                cities.append(value)
        elif value not in compounds:
            compounds.append(value)
    return compounds, cities


# ---------------------------------------------------------------------------
# The parser
# ---------------------------------------------------------------------------


def parse_filters(
    raw: Any,
    *,
    base: Criteria | Mapping[str, Any] | None = None,
) -> FilterParseResult:
    """Validate + correct one model-authored ``filters`` object.

    ``base`` is the session criteria (or a criteria-shaped mapping)
    whose slots are inherited wherever the call is silent — the call
    *narrows* the conversation, it never silently widens it.
    """
    corrections: list[str] = []
    errors: list[str] = []
    dropped: list[str] = []

    payload: dict[str, Any] = _base_payload(base)

    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        return FilterParseResult(
            filters=_validate_payload(payload),
            corrections=corrections,
            errors=["filters must be a JSON object, got "
                    f"{type(raw).__name__}"],
        )

    for key, value in raw.items():
        canonical = _KEY_ALIASES.get(str(key).strip().lower())
        if canonical is None:
            dropped.append(str(key))
            continue
        _apply(payload, canonical, value, corrections, errors, dropped, str(key))

    _repair_ranges(payload, corrections)

    filters = _validate_payload(payload, corrections, errors)
    return FilterParseResult(
        filters=filters,
        corrections=corrections,
        errors=errors,
        dropped_keys=dropped,
    )


def _base_payload(base: Criteria | Mapping[str, Any] | None) -> dict[str, Any]:
    """Session criteria → canonical filter payload (minus execution knobs)."""
    if base is None:
        return {}
    from src.agent.tools.db_search import build_filters

    if isinstance(base, Criteria):
        base = base.model_dump()
    if not isinstance(base, Mapping) or not base:
        return {}
    projected = build_filters(dict(base)).model_dump(
        mode="json", exclude_defaults=True
    )
    for knob in ("limit", "offset", "sort", "q", "include_inactive"):
        projected.pop(knob, None)
    return projected


def _apply(
    payload: dict[str, Any],
    canonical: str,
    value: Any,
    corrections: list[str],
    errors: list[str],
    dropped: list[str],
    raw_key: str,
) -> None:
    """Fold one raw (key, value) into the payload, coerced & corrected."""

    def _note(message: str) -> None:
        corrections.append(f"filters.{raw_key}: {message}")

    def _error(message: str) -> None:
        errors.append(f"filters.{raw_key}: {message}")

    if value is None:
        payload.pop(canonical, None)
        _note("cleared (explicit null)")
        return

    if canonical == "location_words":
        words = _coerce_str_list(value)
        if not words:
            _error("expected location name(s), got an unusable value")
            return
        compounds, cities = _split_location_words(words)
        for slot, values in (("compounds", compounds), ("cities", cities)):
            merged = list(payload.get(slot) or [])
            for item in values:
                if item not in merged:
                    merged.append(item)
            if merged:
                payload[slot] = merged
        _note(f"location names routed ({len(compounds)} compound(s), "
              f"{len(cities)} cit(y/ies))")
        return

    if canonical in _VOCAB_FIELDS:
        vocab = _VOCAB_FIELDS[canonical]
        valid, invalid = _coerce_vocab_list(value, vocab)
        if invalid and not valid:
            _error(
                f"no valid {canonical} value(s); allowed: {sorted(vocab)[:8]}…"
            )
            return
        if invalid:
            _note(f"dropped unknown value(s) {invalid}")
        if valid:
            payload[canonical] = sorted(set(valid))
        return

    if canonical == "resale":
        boolean = _coerce_bool(value)
        if boolean is None:
            _error("expected true/false (resale vs primary)")
            return
        payload["resale"] = boolean
        return

    if canonical in ("price_min", "price_max", "down_payment_max"):
        money = _coerce_money(value)
        if money is None:
            _error("expected an EGP amount (e.g. 5000000, \"5M\")")
            return
        payload[canonical] = money
        if isinstance(value, str):
            _note(f"parsed {value!r} as {money:,} EGP")
        return

    if canonical == "amenities":
        amenities = _coerce_str_list(value)
        if not amenities:
            _error("expected amenity key(s)")
            return
        payload["amenities"] = amenities[:10]
        return

    if canonical in ("compounds", "cities", "governorates"):
        names = _coerce_str_list(value)
        if not names:
            _error("expected location name(s)")
            return
        payload[canonical] = names[:10]
        return

    # numeric range fields
    number = _coerce_int(value)
    if number is None:
        _error("expected an integer")
        return
    payload[canonical] = number


def _repair_ranges(payload: dict[str, Any], corrections: list[str]) -> None:
    """Swap inverted ranges (min > max) — the model mixed up the bounds,
    which is a guessable mistake, not a nonsense value."""
    for min_field, max_field in _RANGE_PAIRS:
        low = payload.get(min_field)
        high = payload.get(max_field)
        if (
            low is not None and high is not None
            and low > high
        ):
            payload[min_field], payload[max_field] = high, low
            corrections.append(
                f"filters: swapped inverted range {min_field}/{max_field}"
            )


def _validate_payload(
    payload: dict[str, Any],
    corrections: list[str] | None = None,
    errors: list[str] | None = None,
) -> PropertySearchFilters | None:
    """Payload → contract. Constraint violations (a negative price, a
    delivery year of 3024) drop the offending field instead of failing
    the call — a narrower filter set is always a safe fallback, and the
    drop is reported as a retry-worthy error so the repair loop can
    still ask the model for the value it *meant*."""
    try:
        return PropertySearchFilters.model_validate(payload)
    except ValidationError as error:
        bad_fields = {
            str(item["loc"][0])
            for item in error.errors()
            if item.get("loc")
        }
    for name in sorted(bad_fields):
        payload.pop(name, None)
        if errors is not None:
            errors.append(f"filters.{name}: value rejected by the contract")
    try:
        return PropertySearchFilters.model_validate(payload)
    except ValidationError:
        # Still invalid after dropping: keep only what validated.
        if corrections is not None:
            corrections.append(
                "filters: contract rejected parts of the payload; kept "
                "the valid fields only"
            )
        try:
            return PropertySearchFilters.model_validate(
                {k: v for k, v in payload.items() if k not in bad_fields}
            )
        except ValidationError:
            return None


__all__ = [
    "FilterParseResult",
    "parse_filters",
]
