"""Jev — Layer-1 intent routing over the SR decision system (§4).

Rewritten for the System One protocol: the intent layer is no longer a
chat prompt that *hopes* for JSON — it is **one decision call** on the
vLLM-SR model answering five typed questions about a compact state
(:func:`src.agent.prompts.build_intent_questions`):

* the intent *choice* (the canonical vocabulary, every option scored),
* a *noul* for missing search criteria (→ the survey path),
* a *noul* for suspected prompt injection,
* a three-level *score* for ambiguity (→ 0.0 / 0.5 / 1.0),
* a *choice* of chart type (used by the chart tool's config).

Criteria slot extraction — a *generative* job the decision model does
not do — is assigned to the ``utility_json`` chain (the small Groq
models' task, per the task-assignment layer): one structured call for
search-ish intents, merged over the free regex floor. The regex floor
runs regardless, so a model that misses "٥ مليون" while the regex sees
it never loses the user's budget.

Degradation is unchanged in spirit: when *no* decision model is
configured (local dev, tests, an outage mid-turn) or the call fails,
a deterministic rule-based router answers — keyword intent + regex
slots — so one bad SR minute never blocks the chat entrance. Both
paths return the same :class:`IntentResult`; callers never learn which
one answered.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.agent.llm.pool import LLMPool
from src.agent.prompts import (
    CHART_TYPES,
    INTENTS,
    build_criteria_messages,
    build_intent_questions,
    build_intent_state,
)
from src.agent.state import Criteria
from src.core.exceptions import LLMError
from src.core.logging import get_logger

logger = get_logger(__name__)

# Confidence the rule-based router reports for its matches: honest —
# lower than a typical model answer, high enough to act on.
_HEURISTIC_CONFIDENCE = 0.7

# Search intents that justify one utility-model slot-extraction call.
_SLOT_EXTRACTION_INTENTS = frozenset({"property_search", "semantic_search"})

_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

# intent keyword table (regex → intent), most specific first.
_KEYWORD_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"تقرير|report|تحليل شامل|دراسة", re.I), "generate_report"),
    (re.compile(r"جراف|شارت|منحنى|chart|graph|plot|رسم", re.I), "generate_chart"),
    (re.compile(r"متوسط|أسعار|اسعار|سعر المتر|price.?per|trend|ترند|مقارنة", re.I),
     "market_stats"),
    (re.compile(r"هادي|هادئ|للعرايس|للعروسين|quiet|cozy|view|إطلالة|اطلالة", re.I),
     "semantic_search"),
    (re.compile(
        r"شقة|شقق|فيلا|فلل|تاون|دوبلكس|استوديو|شاليه|بنتهاوس|روف|توين|كابين|"
        r"apartment|villa|townhouse|duplex|studio|chalet|penthouse|roof|"
        r"unit|listing|وحدة|وحدات|عرض|عروض|متاح|بحث|دور على|عايز|ابحث",
        re.I,
    ), "property_search"),
)

_PROPERTY_TYPE_WORDS: dict[str, str] = {
    "شقة": "apartment", "شقق": "apartment", "apartment": "apartment",
    "فيلا": "villa", "فلل": "villa", "villa": "villa",
    "تاون": "townhouse", "تاون هاوس": "townhouse", "townhouse": "townhouse",
    "دوبلكس": "duplex", "duplex": "duplex",
    "استوديو": "studio", "studio": "studio",
    "شاليه": "chalet", "chalet": "chalet",
    "بنتهاوس": "penthouse", "penthouse": "penthouse",
    "روف": "roof", "roof": "roof",
    "توين": "twin_house", "twin هاوس": "twin_house", "twin_house": "twin_house",
    "كابين": "cabin", "cabin": "cabin",
}

_BUDGET_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(مليون|مليونين|ملايين|million|m|k|الف|ألف)",
    re.I,
)
_BEDROOMS_RE = re.compile(r"(\d{1,2})\s*(غرف|غرفة|نوم|bedroom|bed|room)", re.I)
_BATHROOMS_RE = re.compile(
    r"(\d{1,2})\s*(حمام|حمامات|bathroom|bath)", re.I
)
_SIZE_RE = re.compile(
    r"(\d{2,4}(?:[.,]\d+)?)\s*(متر|م²|م2|sqm|m2|meter|square)", re.I
)
_DELIVERY_YEAR_RE = re.compile(
    r"(?:تسليم|استلام|delivery|handover|ready)\D{0,12}(20\d{2})", re.I
)
_DOWN_PAYMENT_RE = re.compile(
    r"(?:مقدم|المقدم|down\s*payment)\s*(?:دفعة|من|of|:)?\s*"
    r"(\d+(?:[.,]\d+)?)\s*(مليون|مليونين|ملايين|million|m|k|الف|ألف)?",
    re.I,
)
# Finishing words → canonical vocabulary (db/search.FINISHINGS).
_FINISHING_WORDS: tuple[tuple[str, str], ...] = (
    ("super lux", "finished"),
    ("سوبر لوكس", "finished"),
    ("fully finished", "finished"),
    ("تشطيب كامل", "finished"),
    ("تشطيب", "semi_finished"),
    ("semi finished", "semi_finished"),
    ("نص تشطيب", "semi_finished"),
    ("core and shell", "core_and_shell"),
    ("على المحارة", "core_and_shell"),
    ("core_and_shell", "core_and_shell"),
    ("finished_ultra", "finished_ultra"),
    ("الترا", "finished_ultra"),
    ("مفروش", "finished_furnished"),
    ("furnished", "finished_furnished"),
    ("white box", "white_box"),
    ("flexi", "flexi"),
)

# Well-known Egyptian areas (normalized display names — db_search maps
# them onto the locations vocabulary the same way the API does). The
# compound/city split matters: a word that names a *city* must not be
# sent through the compounds slot (M7) — compound rows match by
# compound key, so a city word there can only match compound rows and
# an Arabic city word (المعادي) silently produced unfiltered searches.
_AREA_WORDS: tuple[tuple[str, str], ...] = (
    # (surface form, slot) — slot is "compounds" or "cities".
    ("New Cairo", "cities"), ("القاهرة الجديدة", "cities"),
    ("Sheikh Zayed", "cities"), ("الشيخ زايد", "cities"),
    ("North Coast", "cities"), ("الساحل الشمالي", "cities"),
    ("El Gouna", "cities"), ("الجونة", "cities"),
    ("Madinty", "compounds"), ("مدينتي", "compounds"),
    ("Mostakbal City", "cities"), ("المستقبل", "cities"),
    ("6th October", "cities"), ("السادس من أكتوبر", "cities"),
    ("أكتوبر", "cities"), ("October City", "cities"),
    ("Zahraa El Maadi", "compounds"), ("زهرة المعادي", "compounds"),
    ("Maadi", "cities"), ("المعادي", "cities"),
    ("Heliopolis", "cities"), ("مصر الجديدة", "cities"),
    ("Katameya", "compounds"), ("القطامية", "compounds"),
    ("Palm Hills", "compounds"), ("بالم هيلز", "compounds"),
    ("Mountain View", "compounds"), ("ماونتن فيو", "compounds"),
)


@dataclass
class IntentResult:
    """Jev's answer — the routing decision plus the extracted slots."""

    intent: str = "chitchat"
    criteria_updates: dict[str, Any] = field(default_factory=dict)
    missing_criteria: bool = False
    ambiguity: float = 0.0
    injection_suspected: bool = False
    source: str = "decision"  # "decision" | "heuristic"
    # The decision model's chart-type pick (validated against the chart
    # tool's registry); the chart tool receives it as its config seed.
    chart_type: str | None = None

    def is_valid(self) -> bool:
        return self.intent in INTENTS


def _normalize_arabic_digits(text: str) -> str:
    return text.translate(_ARABIC_DIGITS)


def extract_criteria_heuristic(message: str) -> dict[str, Any]:
    """Regex slot extraction (the fallback path and a sanity floor for
    the model path — slots the model missed but the regexes see are
    cheap to trust)."""
    text = _normalize_arabic_digits(message)
    updates: dict[str, Any] = {}

    for word, canonical in _PROPERTY_TYPE_WORDS.items():
        if word in text or word.lower() in text.lower():
            updates.setdefault("property_types", [])
            if canonical not in updates["property_types"]:
                updates["property_types"].append(canonical)
            break  # one type word is signal enough; avoid villa+apartment soup

    for match in _BUDGET_RE.finditer(text):
        value = float(match.group(1).replace(",", "."))
        unit = match.group(2).lower()
        if unit in ("مليون", "مليونين", "ملايين", "million", "m"):
            value *= 1_000_000
        elif unit in ("k", "الف", "ألف"):
            value *= 1_000
        amount = int(value)
        # Ceiling words first (Arabic "أقل من"/"بحد أقصى" and English
        # "under/less than"): the floor pattern below also ends in
        # "من" (from), which the trailing "من" of "أقل من" (less than)
        # would otherwise match — negation must win.
        prefix = text[max(0, match.start() - 12) : match.start()]
        if re.search(
            r"أقل|اكبر بس|بحد أقص|لا تزيد|لا تزيدى|تحت|اقل من|under|"
            r"less|maximum|max|up to|حتى",
            prefix,
            re.I,
        ):
            updates["budget_max_egp"] = amount
        elif re.search(r"من\s*$|أكثر|اكثر|فوق|above|from|over|more", prefix):
            updates["budget_min_egp"] = amount
        else:
            # A bare number with "ميزانية/بودج" → max; otherwise max too
            # (users state ceilings far more often than floors).
            updates["budget_max_egp"] = amount

    bed = _BEDROOMS_RE.search(text)
    if bed:
        rooms = int(bed.group(1))
        updates["bedrooms_min"] = rooms
        updates["bedrooms_max"] = rooms

    bath = _BATHROOMS_RE.search(text)
    if bath:
        baths = int(bath.group(1))
        updates["bathrooms_min"] = baths
        updates["bathrooms_max"] = baths

    size = _SIZE_RE.search(text)
    if size:
        sqm = int(float(size.group(1).replace(",", ".")))
        updates["size_min_m2"] = max(0, sqm - 10)  # a little tolerance
        updates["size_max_m2"] = sqm + 10

    year = _DELIVERY_YEAR_RE.search(text)
    if year and 2020 <= int(year.group(1)) <= 2100:
        updates["delivery_year_min"] = int(year.group(1))
        updates["delivery_year_max"] = int(year.group(1))

    for word, canonical in _FINISHING_WORDS:
        if word in text or word.lower() in text.lower():
            updates.setdefault("finishing", [])
            if canonical not in updates["finishing"]:
                updates["finishing"].append(canonical)
            break  # one finishing word is signal enough

    # Area words route to their own slot (city words through cities —
    # M7: the compounds slot can only match compound rows).
    for word, slot in _AREA_WORDS:
        if word in text or word in message:
            updates.setdefault(slot, [])
            if word not in updates[slot]:
                updates[slot].append(word)

    down = _DOWN_PAYMENT_RE.search(text)
    if down:
        value = float(down.group(1).replace(",", "."))
        unit = (down.group(2) or "").lower()
        if unit in ("مليون", "مليونين", "ملايين", "million", "m"):
            value *= 1_000_000
        elif unit in ("k", "الف", "ألف"):
            value *= 1_000
        updates["down_payment_max_egp"] = int(value)

    if re.search(r"ريسيل|resale|باقي فوق|سوق ثانوي", message, re.I):
        updates["resale"] = True
    elif re.search(r"primar|جديد من المالك|من المالك", message, re.I):
        updates["resale"] = False

    if re.search(r"تقسيط|installment|قسط", message, re.I):
        updates["payment_scheme"] = ["installments"]
    elif re.search(r"كاش|cash", message, re.I):
        updates["payment_scheme"] = ["cash"]

    return updates


def classify_heuristic(message: str, criteria: Criteria) -> IntentResult:
    """The rule-based router: keyword intent + regex slots."""
    for pattern, intent in _KEYWORD_PATTERNS:
        if pattern.search(message):
            updates = extract_criteria_heuristic(message)
            return IntentResult(
                intent=intent,
                criteria_updates=updates,
                missing_criteria=(
                    intent == "property_search"
                    and not criteria.is_minimally_searchable()
                    and not any(
                        updates.get(k)
                        for k in ("budget_max_egp", "budget_min_egp",
                                  "compounds", "cities", "governorates",
                                  "property_types")
                    )
                ),
                ambiguity=0.3,
                source="heuristic",
            )
    return IntentResult(intent="chitchat", source="heuristic")


def _sanitize_model_criteria(raw: Any) -> dict[str, Any]:
    """Keep only sane, known slot keys/values from the model's answer.

    The model proposes; this module disposes (§5's guardrail posture):
    types are intersected with the canonical vocabulary, budgets clamped
    to positive integers, and unknown keys dropped.
    """
    from src.db.search import FINISHINGS, PROPERTY_TYPES

    if not isinstance(raw, dict):
        return {}
    clean: dict[str, Any] = {}
    for key in (
        "budget_min_egp", "budget_max_egp", "bedrooms_min", "bedrooms_max",
        "bathrooms_min", "bathrooms_max", "size_min_m2", "size_max_m2",
        "delivery_year_min", "delivery_year_max", "down_payment_max_egp",
        "property_types", "compounds", "cities", "governorates", "resale",
        "payment_scheme", "finishing",
    ):
        value = raw.get(key)
        if value is None:
            continue
        if key in (
            "budget_min_egp", "budget_max_egp", "bedrooms_min",
            "bedrooms_max", "bathrooms_min", "bathrooms_max",
            "size_min_m2", "size_max_m2", "down_payment_max_egp",
        ):
            try:
                number = int(value)
            except (TypeError, ValueError):
                continue
            if number >= 0:
                clean[key] = number
        elif key in ("delivery_year_min", "delivery_year_max"):
            # Aligned with the filter contract (search.py: 1990-2100) and
            # the heuristic path (N10): an out-of-range model year is
            # dropped, not clamped — a hallucinated 3024 must not become
            # a silent delivery_year_max=3024 query that always matches.
            try:
                year = int(value)
            except (TypeError, ValueError):
                continue
            if 1990 <= year <= 2100:
                clean[key] = year
        elif key in ("property_types", "compounds", "cities", "governorates",
                     "payment_scheme", "finishing"):
            allowed = (
                PROPERTY_TYPES if key == "property_types"
                else (
                    ("cash", "installments", "cash_or_installments")
                    if key == "payment_scheme"
                    else FINISHINGS
                )
                if key in ("property_types", "payment_scheme", "finishing")
                else None  # location words: any non-empty string is valid
            )
            items = value if isinstance(value, list) else [value]
            values = [
                v for v in items
                if isinstance(v, str) and v.strip()
                and (allowed is None or v in allowed)
            ]
            if values:
                # Lists stay lists — a bare string answer ("compounds":
                # "North Investors") must not land in a list[str] slot as
                # a str (the serializer warning + the later iter-by-
                # character filter that matched nothing).
                clean[key] = values[:5]
        elif key == "resale":
            if isinstance(value, bool):
                clean[key] = value
        elif isinstance(value, list) and value:
            clean[key] = [v for v in value if isinstance(v, str)][:5]
        elif isinstance(value, str) and value.strip():
            clean[key] = value.strip()
    return clean


def _merge_criteria(
    heuristic: dict[str, Any], model: dict[str, Any]
) -> dict[str, Any]:
    """Union with the model winning scalars: slots are cheap to verify,
    and a model that misses "٥ مليون" while the regex sees it should not
    lose the user's budget (the old Jev merge semantics)."""
    merged = dict(heuristic)
    for key, value in model.items():
        if key in ("property_types", "compounds", "cities",
                   "governorates", "payment_scheme", "finishing"):
            existing = merged.get(key) or []
            merged[key] = list(dict.fromkeys(list(existing) + list(value)))
        else:
            merged[key] = value
    return merged


class IntentRouter:
    """Jev: decision-model routing with the heuristic floor."""

    def __init__(self, pool: LLMPool | None) -> None:
        self._pool = pool

    async def classify(
        self,
        message: str,
        criteria: Criteria,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
        pending_survey: bool = False,
        image_attachments: int = 0,
    ) -> IntentResult:
        """Classify one message. Never raises for model trouble — the
        heuristic router answers instead (logged), so one bad decision
        minute never breaks the chat entrance.

        ``image_attachments`` counts the message's attached image files:
        a photo makes the turn a visual query, and the router *forces*
        semantic_search (the only tool that embeds the image) — the
        decision model is told about the images, but the routing does
        not depend on it choosing correctly (the observed bug: a
        photo-plus-"find me this" turn routed to keyword search and the
        RAG path never ran).
        """
        if image_attachments > 0:
            result = await self._classify_image_turn(
                message, criteria, image_attachments,
                session_id=session_id, user_id=user_id,
            )
            if result is not None:
                return result
        if self._pool is None:
            return classify_heuristic(message, criteria)

        try:
            response = await self._pool.decide(
                build_intent_state(
                    message,
                    str(criteria.model_dump(exclude_defaults=True)),
                    pending_survey=pending_survey,
                    image_attachments=image_attachments,
                ),
                build_intent_questions(),
                task="intent_routing",
                session_id=session_id,
                user_id=user_id,
            )
        except LLMError as error:
            logger.warning(
                "jev.decision_fallback_heuristic",
                error_code=error.code,
                message=str(error)[:200],
            )
            return classify_heuristic(message, criteria)

        return await self._from_decision(
            response, message, criteria
        )

    async def _classify_image_turn(
        self,
        message: str,
        criteria: Criteria,
        image_count: int,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
    ) -> IntentResult | None:
        """The forced routing for a photo turn — semantic search.

        The decision model still sees the state (its missing-criteria /
        ambiguity answers ride along), but a photo can only be served by
        the semantic tool: the override wins regardless of the model's
        choice, and ``missing_criteria`` is forced off (the image *is*
        the query — a survey in front of it would strand the photo).
        Returns ``None`` when the decision call itself fails, so the
        ordinary fallback path takes over.
        """
        slots = extract_criteria_heuristic(message)
        updates: dict[str, Any] = dict(slots)
        if self._pool is not None:
            try:
                response = await self._pool.decide(
                    build_intent_state(
                        message,
                        str(criteria.model_dump(exclude_defaults=True)),
                        image_attachments=image_count,
                    ),
                    build_intent_questions(),
                    task="intent_routing",
                    session_id=session_id,
                    user_id=user_id,
                )
                intent = response.choice_of("intent")
                # The model's criteria extraction still runs on the
                # words around the photo (budget/area mentions matter).
                if intent in _SLOT_EXTRACTION_INTENTS:
                    model_updates = await self._model_criteria(
                        message, criteria
                    )
                    updates = _merge_criteria(slots, model_updates)
            except LLMError as error:
                logger.warning(
                    "jev.image_turn_decision_unavailable",
                    error_code=error.code,
                )
                return None
        # missing_criteria stays off on a photo turn: the image IS the
        # query — a survey in front of it would strand the photo (the
        # words around the photo, if any, are bonuses the semantic tool
        # folds into the same embedding call).
        return IntentResult(
            intent="semantic_search",
            criteria_updates=updates,
            missing_criteria=False,
            source="decision" if self._pool is not None else "heuristic",
        )

    # ------------------------------------------------------------------
    # Decision mapping
    # ------------------------------------------------------------------

    async def _from_decision(
        self,
        response: Any,
        message: str,
        criteria: Criteria,
    ) -> IntentResult:
        """DecisionResponse → IntentResult, with the criteria floor.

        An invalid or missing intent choice is a routing failure — the
        heuristic answers instead (the safe default costs nothing, a
        misroute burns tool and synthesis budget).
        """
        intent = response.choice_of("intent")
        if intent not in INTENTS:
            logger.warning("jev.decision_invalid_intent", intent=intent)
            return classify_heuristic(message, criteria)

        # Criteria: regex floor always; the utility chain's structured
        # extraction for search-ish intents (one call on otherwise-idle
        # small-model budgets).
        heuristic_updates = extract_criteria_heuristic(message)
        model_updates: dict[str, Any] = {}
        if intent in _SLOT_EXTRACTION_INTENTS:
            model_updates = await self._model_criteria(message, criteria)
        merged = _merge_criteria(heuristic_updates, model_updates)

        chart_type = response.choice_of("chart_type")
        if chart_type not in CHART_TYPES:
            chart_type = None

        return IntentResult(
            intent=intent,
            criteria_updates=merged,
            missing_criteria=response.yes_probability("missing_criteria") >= 0.5,
            ambiguity=min(1.0, max(0.0, response.expected_score("ambiguity"))),
            injection_suspected=(
                response.yes_probability("injection_suspected") >= 0.5
            ),
            source="decision",
            chart_type=chart_type,
        )

    async def _model_criteria(
        self, message: str, criteria: Criteria
    ) -> dict[str, Any]:
        """One ``utility_json`` slot-extraction call (tolerant: any
        failure simply returns {} — the regex floor already ran)."""
        if self._pool is None:
            return {}
        try:
            response = await self._pool.chat(
                build_criteria_messages(
                    message, str(criteria.model_dump(exclude_defaults=True))
                ),
                task="utility_json",
                temperature=0.0,
                response_json=True,
                max_tokens=400,
            )
            data = response.json()
        except LLMError as error:
            logger.warning(
                "jev.utility_extraction_unavailable", error_code=error.code
            )
            return {}
        except Exception:  # noqa: BLE001 - malformed JSON → floor only
            logger.warning("jev.utility_extraction_bad_json")
            return {}
        return _sanitize_model_criteria(data)


__all__ = [
    "IntentResult",
    "IntentRouter",
    "classify_heuristic",
    "extract_criteria_heuristic",
]
