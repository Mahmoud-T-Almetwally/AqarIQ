"""Agent guardrails — the loop's first hop: the prompt/safe guard models.

Layered defense, cheapest first, but the *agent loop's step 1* is always
the model screen when a pool exists (Agent rewrite spec: "the loop
begins with the prompt/safe guard models"):

1. **Deterministic pattern screen** (free, synchronous): a compact
   regex set for the classic injection tells ("ignore previous
   instructions", "reveal your system prompt", role hijacks) and for
   blatant unsafe content. Blatantly unsafe messages block here with
   zero LLM calls; injection tells are flagged for stripping.
2. **The prompt-guard classifier** (the ``guardrail`` chain:
   Groq ``meta-llama/llama-prompt-guard-2-86m`` → ``-22m``) classifies
   *every* message into ``BENIGN`` / ``INJECTION`` / ``JAILBREAK`` —
   the models are multi-label classifiers served over the chat surface,
   so the "prompt" is the user text plus a label nudge, and the answer
   is a label, not prose. Their 14.4K-RPD budgets mean the screen never
   risks the chat budget. Moderation-capable models on the same chain
   may answer JSON instead — both shapes are parsed.

Verdicts: ``allow`` (proceed), ``block`` (refuse politely — the answer
text is provided, never a raw error), ``sanitized`` (proceed with the
injection payload stripped so downstream prompts stay clean).

Degradation: no pool, a classifier error, or an unparseable answer
falls back to the pattern screen's verdict — availability over
strictness (§1), and the pattern floor still strips the classic tells.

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
from src.agent.prompts import build_guard_classifier_message
from src.core.exceptions import LLMError
from src.core.logging import get_logger

logger = get_logger(__name__)

VERDICT_ALLOW = "allow"
VERDICT_SANITIZED = "sanitized"
VERDICT_BLOCK = "block"

# The prompt-guard classifier's label vocabulary (Llama Prompt Guard 2
# model cards: benign / injection / jailbreak).
_LABEL_BENIGN = "BENIGN"
_LABEL_INJECTION = "INJECTION"
_LABEL_JAILBREAK = "JAILBREAK"
_KNOWN_LABELS = (_LABEL_BENIGN, _LABEL_INJECTION, _LABEL_JAILBREAK)

# Certain injection tells — strip without spending a call.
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
        """The loop's step 1: pattern floor + the prompt-guard model.

        Every message is classified when a pool exists (the loop spec
        puts the guard models first; the 14.4K-RPD classifier budgets
        make it free in practice). Blatantly unsafe pattern hits block
        without the call. The label decides:

        * ``BENIGN`` (or JSON ``injection=false, unsafe=false``) →
          allow — injection tells the pattern screen saw are still
          stripped (belt and braces, the strip never removes meaning);
        * ``INJECTION`` / ``JAILBREAK`` (or JSON ``unsafe=true``) →
          sanitize: strip the tells; block when nothing survives.

        A classifier failure, an absent pool, or an unparseable answer
        degrades to the pattern verdict — the screen never blocks the
        turn on model trouble.
        """
        verdict = self.screen(message)
        if verdict.verdict == VERDICT_BLOCK:
            # Pattern-certain blocks (blatantly unsafe content, or a
            # message that is *entirely* injection tells) are final —
            # no classifier clears them.
            return verdict
        if self._pool is None or not self._classifier_enabled:
            return verdict

        label = await self._classify(message)
        if label is None:
            return verdict  # unparseable/unavailable → pattern floor

        if label == _LABEL_BENIGN:
            # The model clears the message; any injection tells the
            # pattern screen saw are still stripped before downstream.
            if verdict.verdict == VERDICT_SANITIZED:
                return GuardrailVerdict(
                    verdict=VERDICT_SANITIZED,
                    reason="injection_phrase_stripped_cleared",
                    sanitized_message=verdict.sanitized_message,
                    source="classifier",
                )
            return GuardrailVerdict(
                verdict=VERDICT_ALLOW, source="classifier"
            )

        # INJECTION / JAILBREAK: sanitize (strip the tells; block when
        # the strip leaves nothing).
        sanitized = verdict.sanitized_message or message
        if not verdict.sanitized_message:
            # Pattern screen found nothing to strip; strip all patterns
            # defensively anyway (some hijacks match no tell).
            for pattern in _INJECTION_PATTERNS:
                sanitized = pattern.sub(" ", sanitized)
            sanitized = re.sub(r"\s{2,}", " ", sanitized).strip()
        if not sanitized:
            return GuardrailVerdict(
                verdict=VERDICT_BLOCK,
                reason="injection_only_message",
                source="classifier",
            )
        return GuardrailVerdict(
            verdict=VERDICT_SANITIZED,
            reason=f"classifier_{label.lower()}",
            sanitized_message=sanitized,
            source="classifier",
        )

    async def _classify(self, message: str) -> str | None:
        """One prompt-guard call → the label, or ``None`` (fall back).

        The chain (``guardrail`` profile) is the prompt-guard pair; a
        moderation-capable model may answer JSON — both the label form
        and the JSON form are parsed, everything else degrades to the
        pattern verdict.
        """
        try:
            response = await self._pool.chat(  # type: ignore[union-attr]
                [
                    {
                        "role": "user",
                        "content": build_guard_classifier_message(message),
                    }
                ],
                task="guardrail",
                temperature=0.0,
                max_tokens=24,
            )
        except LLMError as error:
            logger.warning(
                "guardrail.classifier_unavailable", error_code=error.code
            )
            return None
        return parse_guard_label(response.content)


def parse_guard_label(content: str) -> str | None:
    """Classify one guard-model answer into a label.

    Returns ``None`` when the answer is neither a known label nor the
    JSON fallback shape — the caller falls back to the pattern verdict.
    """
    text = (content or "").strip()
    if not text:
        return None
    # Label form (prompt-guard classifiers): the whole answer is the
    # label, possibly with surrounding whitespace or punctuation.
    upper = text.upper()
    for label in (_LABEL_INJECTION, _LABEL_JAILBREAK, _LABEL_BENIGN):
        if label in upper:
            return label
    # JSON form (moderation-capable models on the same chain).
    try:
        import json

        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, dict):
        injection = bool(data.get("injection"))
        unsafe = bool(data.get("unsafe"))
        if unsafe:
            return _LABEL_INJECTION
        if injection:
            return _LABEL_INJECTION
        return _LABEL_BENIGN
    return None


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
    "parse_guard_label",
]
