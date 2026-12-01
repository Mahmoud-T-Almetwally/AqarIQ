"""Jev — Layer-1 intent classification and criteria extraction (§4).

One request answers five questions at once (the d3 decision-model
shape): the intent choice, the extracted criteria, a missing-criteria
flag, an ambiguity score and an injection suspicion. The call runs
through the pool's ``intent_routing`` chain (the SR router model,
Agent-LLM.md §4); when *no* LLM is configured (local dev, tests, an
outage mid-turn) a deterministic rule-based router takes over — the
agent degrades to keyword intent + regex criteria extraction rather
than refusing to answer, the same graceful-degradation posture the
rest of the platform applies to Neon and Upstash.

Both paths return the same :class:`IntentResult`; callers never learn
which one answered. The rule-based path is deliberately conservative:
it recognizes unambiguous keywords (Arabic and English) and leaves
everything else to ``chitchat``, which is the safe default — a
misrouted greeting costs nothing, a misrouted search burns LLM budget.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.agent.llm.pool import LLMPool
from src.agent.prompts import INTENTS, build_intent_messages
from src.agent.state import Criteria
from src.core.exceptions import LLMError
from src.core.logging import get_logger

logger = get_logger(__name__)

# Confidence the rule-based router reports for its matches: honest —
# lower than a typical model answer, high enough to act on.
_HEURISTIC_CONFIDENCE = 0.7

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
    r"(\d+(?:[.,]\d+)?)\s*(مليون|مليونين|ملايين|million|m|k|الف|ألف)"
)
_BEDROOMS_RE = re.compile(r"(\d)\s*(غرف|غرفة|نوم|bedroom|bed|room)", re.I)
# Well-known Egyptian areas (normalized display names — db_search maps
# them onto the locations vocabulary the same way the API does).
_AREA_WORDS: tuple[str, ...] = (
    "New Cairo", "القاهرة الجديدة", "Sheikh Zayed", "الشيخ زايد",
    "North Coast", "الساحل الشمالي", "El Gouna", "الجونة",
    "Madinti", "مدينتي", "Mostakbal City", "المستقبل",
    "6th October", "السادس من أكتوبر", "أكتوبر", "October City",
    "Zahraa El Maadi", "زهرة المعادي", "Maadi", "المعادي",
    "Heliopolis", "مصر الجديدة", "Katameya", "القطامية",
    "Palm Hills", "بالم هيلز", "Mountain View", "ماونتن فيو",
)


@dataclass
class IntentResult:
    """Jev's answer — the routing decision plus the extracted slots."""

    intent: str = "chitchat"
    criteria_updates: dict[str, Any] = field(default_factory=dict)
    missing_criteria: bool = False
    ambiguity: float = 0.0
    injection_suspected: bool = False
    source: str = "model"  # "model" | "heuristic"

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
        unit = match.group(2)
        if unit in ("مليون", "مليونين", "ملايين", "million", "m"):
            value *= 1_000_000
        elif unit in ("k", "الف", "ألف"):
            value *= 1_000
        amount = int(value)
        # "حتى/أقل من/بحد أقصى X مليون" → max; "من/أكثر من" → min;
        # a bare number with "ميزانية/بودج" → max; otherwise max too
        # (users state ceilings far more often than floors).
        prefix = text[max(0, match.start() - 12) : match.start()]
        if re.search(r"من\s*$|أكثر|فوق|above|from|over", prefix):
            updates["budget_min_egp"] = amount
        else:
            updates["budget_max_egp"] = amount

    bed = _BEDROOMS_RE.search(text)
    if bed:
        rooms = int(bed.group(1))
        updates["bedrooms_min"] = rooms
        updates["bedrooms_max"] = rooms

    areas = [a for a in _AREA_WORDS if a in text or a in message]
    if areas:
        updates["compounds"] = areas  # db_search resolves display names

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
    from src.db.search import PROPERTY_TYPES

    if not isinstance(raw, dict):
        return {}
    clean: dict[str, Any] = {}
    for key in (
        "budget_min_egp", "budget_max_egp", "bedrooms_min", "bedrooms_max",
        "property_types", "compounds", "cities", "governorates", "resale",
        "payment_scheme",
    ):
        value = raw.get(key)
        if value is None:
            continue
        if key in ("budget_min_egp", "budget_max_egp", "bedrooms_min",
                   "bedrooms_max"):
            try:
                number = int(value)
            except (TypeError, ValueError):
                continue
            if number >= 0:
                clean[key] = number
        elif key == "property_types":
            types = [
                t for t in (value if isinstance(value, list) else [value])
                if isinstance(t, str) and t in PROPERTY_TYPES
            ]
            if types:
                clean[key] = types
        elif key == "payment_scheme":
            schemes = [
                s for s in (value if isinstance(value, list) else [value])
                if isinstance(s, str)
                and s in ("cash", "installments", "cash_or_installments")
            ]
            if schemes:
                clean[key] = schemes
        elif key == "resale":
            if isinstance(value, bool):
                clean[key] = value
        elif isinstance(value, list) and value:
            clean[key] = [v for v in value if isinstance(v, str)][:5]
        elif isinstance(value, str) and value.strip():
            clean[key] = value.strip()
    return clean


class IntentRouter:
    """Jev: pool-backed classification with the heuristic floor."""

    def __init__(self, pool: LLMPool | None) -> None:
        self._pool = pool

    async def classify(
        self,
        message: str,
        criteria: Criteria,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
    ) -> IntentResult:
        """Classify one message. Never raises for model trouble — the
        heuristic router answers instead (logged), so one bad LLM minute
        never breaks the chat entrance."""
        if self._pool is None:
            return classify_heuristic(message, criteria)

        try:
            response = await self._pool.chat(
                build_intent_messages(
                    message, str(criteria.model_dump(exclude_defaults=True))
                ),
                task="intent_routing",
                session_id=session_id,
                user_id=user_id,
                temperature=0.0,
                response_json=True,
                max_tokens=400,
            )
        except LLMError as error:
            logger.warning(
                "jev.model_fallback_heuristic",
                error_code=error.code,
                message=str(error)[:200],
            )
            return classify_heuristic(message, criteria)

        try:
            data = response.json()
        except Exception:  # noqa: BLE001 - malformed → heuristic floor
            logger.warning("jev.bad_json_fallback_heuristic")
            return classify_heuristic(message, criteria)
        return self._from_model(data, message, criteria, model=response.model)

    def _from_model(
        self,
        data: Any,
        message: str,
        criteria: Criteria,
        *,
        model: str | None,
    ) -> IntentResult:
        if not isinstance(data, dict):
            return classify_heuristic(message, criteria)
        intent = data.get("intent")
        if intent not in INTENTS:
            return classify_heuristic(message, criteria)

        model_criteria = _sanitize_model_criteria(data.get("criteria"))
        # Union with the regex floor: slots are cheap to verify, and a
        # model that misses "٥ مليون" while the regex sees it should not
        # lose the user's budget.
        merged = extract_criteria_heuristic(message)
        for key, value in model_criteria.items():
            if key in ("property_types", "compounds", "cities",
                       "governorates", "payment_scheme"):
                existing = merged.get(key) or []
                merged[key] = list(dict.fromkeys(existing + value))
            else:
                merged[key] = value

        ambiguity_raw = data.get("ambiguity")
        try:
            ambiguity = max(0.0, min(1.0, float(ambiguity_raw or 0.0)))
        except (TypeError, ValueError):
            ambiguity = 0.0

        return IntentResult(
            intent=intent,
            criteria_updates=merged,
            missing_criteria=bool(data.get("missing_criteria")),
            ambiguity=ambiguity,
            injection_suspected=bool(data.get("injection_suspected")),
            source="model",
        )


__all__ = [
    "IntentResult",
    "IntentRouter",
    "classify_heuristic",
    "extract_criteria_heuristic",
]
