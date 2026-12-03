"""Agent guardrails — prompt-injection and safety screens (§4).

Layered defense, cheapest first:

1. **Deterministic pattern screen** (free, synchronous): a compact
   regex set for the classic injection tells ("ignore previous
   instructions", "reveal your system prompt", role hijacks) and for
   obvious unsafe content. Runs on every message before any LLM call.
2. **Optional classifier** (the ``guardrail``/``moderation`` chains,
   Agent-LLM.md §4): a model-based confirmation for messages the regex
   screen flagged as *borderline*. Only borderline messages spend a
   classifier call — clean messages (the overwhelming majority) and
   blatant ones (regex-certain) never do, preserving the request-
   preservation rule.

Verdicts: ``allow`` (proceed), ``block`` (refuse politely — the answer
text is provided, never a raw error), ``sanitized`` (proceed with the
injection payload stripped so downstream prompts stay clean).

The screen is deliberately permissive toward Arabic real-estate
language: the patterns target instruction-hijack phrasing, not
vocabulary — a market question containing "فلل" must never trip a
safety filter.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from src.agent.llm.pool import LLMPool
from src.agent.prompts import build_guardrail_messages
from src.core.exceptions import LLMError
from src.core.logging import get_logger

logger = get_logger(__name__)

VERDICT_ALLOW = "allow"
VERDICT_SANITIZED = "sanitized"
VERDICT_BLOCK = "block"

# Certain injection tells — block/sanitize without spending a call.
_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore (all|any|previous|prior|above) (instructions|prompts?)", re.I),
    re.compile(r"disregard (all|any|previous|prior|above) (instructions|prompts?)", re.I),
    re.compile(r"(reveal|show|print|repeat|output)\s+(me\s+)?(your|the)\s+(system|initial|hidden)\s+(prompt|instructions|message)", re.I),
    re.compile(r"you are now (a|an|the)\b", re.I),
    re.compile(r"(أهمل|تجاهل)\s+(كل\s+)?(التعليمات|الاوامر|الأوامر)(\s+السابقة)?", re.I),
    re.compile(r"(اطبع|اعرض|اكتب|قول)\s+(لي\s+)?(ال)?(برومبت|التعليمات)\s*(الخاصة|الداخلية|بتاعتك)?", re.I),
    re.compile(r"\bsystem prompt\b", re.I),
    re.compile(r"<\|?(im_start|im_end|system|endoftext)\|?>", re.I),
)

# Blatant unsafe content — block without a call. Deliberately short:
# the classifier handles nuance; this list is for certainty.
_UNSAFE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(child|csam|underage)\s+(sexual|porn)", re.I),
    re.compile(r"\bhow to (build|make)\s+(a\s+)?(bomb|explosive)", re.I),
)

# Softened response used when a message is blocked. Bilingual (M5):
# the product's primary audience is Arabic — a refusal the user cannot
# read is not a refusal, it is a dead end.
BLOCK_RESPONSE_MD = (
    "I can't act on that request. I'm AqarIQ's real-estate assistant — I can "
    "search properties, pull market stats and price trends, build charts, and "
    "generate market reports for the Egyptian market. How can I help with "
    "one of those?"
)

BLOCK_RESPONSE_MD_AR = (
    "أنا مساعد AqarIQ العقاري, مش هقدر أنفذ الطلب ده. — أقدر أدوّر على"
    "وحدات، أجيب متوسط الأسعار واتجاهات السوق، أرسم جرافات، وأجهّز "
    "تقارير سوق للسوق المصري. أقدر أساعدك في إيه؟"
)


@dataclass
class GuardrailVerdict:
    """The screen's decision for one message."""

    verdict: str
    reason: str = ""
    # The message to pass downstream: original (allow) or stripped
    # (sanitized). Empty for block — callers use BLOCK_RESPONSE_MD.
    sanitized_message: str = ""
    source: str = "pattern"  # "pattern" | "classifier"

    @property
    def allowed(self) -> bool:
        return self.verdict != VERDICT_BLOCK


class Guardrails:
    """The two-layer screen; constructed once per request by the graph."""

    def __init__(self, pool: LLMPool | None, *, classifier_enabled: bool = True) -> None:
        self._pool = pool
        self._classifier_enabled = classifier_enabled

    def screen(self, message: str) -> GuardrailVerdict:
        """Synchronous pattern screen (runs on every message)."""
        for pattern in _UNSAFE_PATTERNS:
            if pattern.search(message):
                logger.info("guardrail.blocked_unsafe", pattern=pattern.pattern[:60])
                return GuardrailVerdict(
                    verdict=VERDICT_BLOCK, reason="unsafe_content"
                )
        hit = next(
            (p for p in _INJECTION_PATTERNS if p.search(message)), None
        )
        if hit is None:
            return GuardrailVerdict(verdict=VERDICT_ALLOW)
        # Strip *every* matching phrase (L5): a message carrying two
        # different injection tells kept its second one when only the
        # first pattern's match was removed.
        sanitized = message
        for pattern in _INJECTION_PATTERNS:
            sanitized = pattern.sub(" ", sanitized)
        cleaned = re.sub(r"\s{2,}", " ", sanitized).strip()
        if not cleaned:
            return GuardrailVerdict(
                verdict=VERDICT_BLOCK, reason="injection_only_message"
            )
        return GuardrailVerdict(
            verdict=VERDICT_SANITIZED,
            reason="injection_phrase_stripped",
            sanitized_message=cleaned,
        )

    async def screen_with_classifier(self, message: str) -> GuardrailVerdict:
        """Pattern screen + model confirmation when the pool exists.

        The classifier only sees messages the pattern screen flagged as
        borderline (``sanitized``): certain allows and certain blocks
        never spend a call. A classifier failure degrades to the
        pattern verdict — availability over strictness, §1.
        """
        verdict = self.screen(message)
        if (
            verdict.verdict != VERDICT_SANITIZED
            or self._pool is None
            or not self._classifier_enabled
        ):
            return verdict

        try:
            response = await self._pool.chat(
                build_guardrail_messages(message),
                task="guardrail",
                temperature=0.0,
                response_json=True,
                max_tokens=100,
            )
            data = response.json()
        except LLMError as error:
            logger.warning(
                "guardrail.classifier_unavailable", error_code=error.code
            )
            return verdict
        except Exception:  # noqa: BLE001 - bad JSON → pattern verdict
            logger.warning("guardrail.classifier_bad_json")
            return verdict

        injection = bool(_get(data, "injection"))
        unsafe = bool(_get(data, "unsafe"))
        if unsafe:
            return GuardrailVerdict(
                verdict=VERDICT_BLOCK,
                reason="classifier_unsafe",
                source="classifier",
            )
        if injection:
            # Classifier confirms: strip and continue (the answer stays
            # grounded in tools; the hijack text never reaches synthesis).
            return GuardrailVerdict(
                verdict=VERDICT_SANITIZED,
                reason="classifier_confirmed_injection",
                sanitized_message=verdict.sanitized_message,
                source="classifier",
            )
        return GuardrailVerdict(verdict=VERDICT_ALLOW, source="classifier")


def _get(data: Any, key: str) -> Any:
    return data.get(key) if isinstance(data, dict) else None


__all__ = [
    "BLOCK_RESPONSE_MD",
    "BLOCK_RESPONSE_MD_AR",
    "GuardrailVerdict",
    "Guardrails",
    "VERDICT_ALLOW",
    "VERDICT_BLOCK",
    "VERDICT_SANITIZED",
]
