"""stats_search — the precomputed market-stats tool (§4 Layer 2).

Stats-first is the whole point of ``market_stats`` (§2 Tier 3): the LLM
never runs ad-hoc ``GROUP BY`` against a cold, 0.1-CPU database. This
tool reads the precomputed, Redis-warmed table through the existing
:class:`~src.db.repositories.market_stats.MarketStatsRepository` and
hands the chart tool and report tool a compact, synthesis-ready slice.

Location resolution: criteria arrive as user words ("New Cairo",
"القاهرة الجديدة"); the locations repository's autocomplete (pg_trgm,
typo-tolerant) resolves them to location ids. A word that resolves to
nothing is skipped, not fatal — "متوسط أسعار المتر في العاصمة
الإدارية" with no stats rows simply answers from what exists.
"""

from __future__ import annotations

from typing import Any
from collections.abc import Mapping

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.agent.state import AgentState
from src.agent.tools.base import ToolContext, register_tool
from src.core.exceptions import DatabaseError
from src.core.logging import get_logger
from src.db.repositories.locations import LocationsRepository
from src.db.repositories.market_stats import MarketStatsRepository

logger = get_logger(__name__)

TOOL_NAME = "stats_search"

# Months per series (the repository caps at 24; six quarters is the
# conversational window the chart actually renders).
DEFAULT_MONTHS = 12


async def resolve_location_ids(
    context: ToolContext, words: list[str]
) -> tuple[list[int], list[dict[str, Any]]]:
    """Resolve user location words to location ids via autocomplete.

    Returns ``(ids, matched)`` where ``matched`` carries the display
    names for the answer text ("in New Cairo and Palm Hills").

    Ranking (L14): among the candidates, similarity decides before
    supply count — ``limit=1`` took the autocomplete's top-by-count
    match, so an ambiguous word ("Zayed" → Sheikh Zayed vs. a small
    compound named …Zayed) resolved to whichever has more listings,
    not to what the user meant. Now the top candidate wins only when
    its similarity score is clearly dominant (≥ 0.15 ahead of the
    runner-up); otherwise the word is genuinely ambiguous and is
    skipped — answering from the wrong location is worse than
    answering from one fewer location.
    """
    if not words or context.session_factory is None:
        return [], []
    async with context.session_factory() as session:
        repo = LocationsRepository(session)
        ids: list[int] = []
        matched: list[dict[str, Any]] = []
        for word in words:
            suggestions = await repo.autocomplete(word, limit=3)
            if not suggestions:
                continue
            best, runner_up = suggestions[0], (
                suggestions[1] if len(suggestions) > 1 else None
            )
            if runner_up is not None and (
                best["score"] - runner_up["score"] < 0.15
            ):
                logger.info(
                    "stats.location_word_ambiguous",
                    word=word,
                    best=best["name_normalized"],
                    best_score=best["score"],
                    runner_up=runner_up["name_normalized"],
                    runner_up_score=runner_up["score"],
                )
                continue
            ids.append(int(best["id"]))
            matched.append(best)
        return ids, matched


def _session_or_raise(context: ToolContext) -> async_sessionmaker[AsyncSession]:
    if context.session_factory is None:
        raise DatabaseError(
            "Market stats are unavailable (database not configured).",
            details={"tool": TOOL_NAME},
        )
    return context.session_factory


@register_tool(TOOL_NAME)
async def stats_search(
    context: ToolContext, state: AgentState, arguments: Mapping[str, Any]
) -> dict[str, Any]:
    """Read the precomputed stats slice for the session's criteria.

    ``arguments`` may carry ``months`` (how many months per series) and
    ``location_words`` (explicit override of the criteria's locations).
    """
    factory = _session_or_raise(context)
    criteria = state.criteria

    words: list[str] = list(arguments.get("location_words") or [])
    for slot in ("compounds", "cities", "governorates"):
        words.extend(w for w in (getattr(criteria, slot, None) or []) if w)
    # De-duplicate, keep order (first mention = primary location).
    words = list(dict.fromkeys(words))

    location_ids, matched = await resolve_location_ids(context, words)
    months = max(3, min(int(arguments.get("months", DEFAULT_MONTHS)), 24))

    async with factory() as session:
        repo = MarketStatsRepository(
            session,
            redis=context.redis,
            cache_version=context.cache_version,
        )
        types = [t for t in (criteria.property_types or [])][:3] or None
        series = await repo.series(
            location_ids=location_ids or None,
            property_types=types,
            limit=months,
        )
        summary_rows = await repo.summary(
            location_ids=location_ids or None,
            property_types=types,
            limit=10,
        )

    # Compact the series for synthesis: months + avg values only.
    compact_series = [
        {
            "location": (
                s.get("location") or {}
            ).get("compound")
            or (s.get("location") or {}).get("city")
            or (s.get("location") or {}).get("governorate"),
            "property_type": s.get("property_type"),
            "points": [
                {
                    "month": p.get("stat_month"),
                    "avg_price_per_m2": p.get("avg_price_per_m2"),
                    "listing_count": p.get("listing_count"),
                }
                for p in (s.get("points") or [])
            ],
        }
        for s in series
    ]

    result: dict[str, Any] = {
        "tool": TOOL_NAME,
        "title": _title_for(matched, types),
        "series": series,
        "summary": compact_series,
        "summary_rows": [
            {
                "location": (
                    (r.get("location") or {}).get("compound")
                    or (r.get("location") or {}).get("city")
                    or (r.get("location") or {}).get("governorate")
                ),
                "property_type": r.get("property_type"),
                "stat_month": r.get("stat_month"),
                "avg_price_per_m2": r.get("avg_price_per_m2"),
                "listing_count": r.get("listing_count"),
            }
            for r in summary_rows
        ],
        "months": months,
        "locations_matched": [
            {
                "id": m.get("id"),
                "compound": m.get("compound"),
                "city": m.get("city"),
                "governorate": m.get("governorate"),
            }
            for m in matched
        ],
    }
    context.shared["last_stats"] = result
    return result


def _title_for(
    matched: list[dict[str, Any]], types: list[str] | None
) -> str:
    if matched:
        names = [
            m.get("compound") or m.get("city") or m.get("governorate")
            for m in matched
        ]
        where = " & ".join(n for n in names if n)
    else:
        where = "Egypt"
    kind = "/".join(types) if types else "all types"
    return f"Avg EGP/m² — {where} ({kind})"


__all__ = ["TOOL_NAME", "resolve_location_ids", "stats_search"]
