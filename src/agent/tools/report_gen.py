"""report_gen — the multi-turn market report tool (§4 Layer 2, deep synthesis).

The report is a **conversation**, not a one-shot call (the agent-loop
spec): the first turn of the tool is always a *questionnaire*, and the
data queries + chart generation happen intrinsically within the tool —
there is no separate data-query tool to chain.

Turn structure (the state machine the graph drives):

1. **Questionnaire turn** — the model chooses *which* filter columns to
   ask about (from the valid, filterable column list), but the **values
   are produced programmatically** from the database (facet counts,
   the locations tree) or the canonical vocabularies — never by the
   LLM. The user picks values; the answers fold into the session
   criteria and the graph resumes.
2. **Generate turn** — the tool performs its own market-stats search
   (the snapshot leaderboard: avg EGP/m² per compound), computes the
   price distribution (price_band × count) and price statistics over
   the filter set, builds the Chart.js configs for the file, then one
   ``deep_synthesis`` call writes the Markdown narrative around
   ``{{chart:areas}}`` / ``{{chart:bands}}`` / ``{{table:*}}`` markers
   the assembler replaces with the real artifacts. There is no trend
   chart: the database holds a single stats snapshot — a one-point
   time series is not a chart.
3. **Edit turns** — a later report request with a report already in
   the session regenerates directly (criteria updates from the
   conversation narrow it), skipping the questionnaire: the multi-turn
   tool's refinement path.

The expensive part (deep synthesis) carries the tightest per-user
daily cap (``rate_limit_reports_per_day``); the graph's quota gate is
consulted only on *generate* turns — the questionnaire turn costs no
report budget.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any
from collections.abc import Mapping

from src.agent.blocks import SurveyBlock, SurveyQuestion
from src.agent.prompts import (
    build_report_messages,
    build_report_questionnaire_messages,
)
from src.agent.state import AgentState
from src.agent.tools.base import ToolContext, register_tool
from src.core.exceptions import LLMError
from src.core.logging import get_logger

logger = get_logger(__name__)

TOOL_NAME = "report_gen"

# Report markdown bounds (chat_reports.content is Text; these keep one
# report inside the deep-synthesis output cap and the envelope bound).
MAX_REPORT_CHARS = 60_000
MIN_REPORT_CHARS = 200

# The marker vocabulary the writer may place (at most once each); the
# assembler replaces them with real artifacts. No "trend" marker: the
# database holds a single stats snapshot, so there is no time axis to
# chart — the per-area leaderboard ("areas") is the market picture.
CHART_MARKERS = ("areas", "bands")
TABLE_MARKERS = ("price_stats", "summary")
_ALL_MARKERS = tuple(
    f"{{{{{kind}}}}}" for kind in (*CHART_MARKERS, *TABLE_MARKERS)
)
_MARKER_RE = re.compile(r"\{\{\s*(chart|table):(\w+)\s*\}\}")

PHASE_QUESTIONNAIRE = "questionnaire"
PHASE_GENERATE = "generate"


# ---------------------------------------------------------------------------
# The questionnaire: the model picks columns, the values are programmatic
# ---------------------------------------------------------------------------

#: The filterable columns the questionnaire may ask about. Keys are the
#: question ids; each maps to a programmatic question builder below.
QUESTIONNAIRE_COLUMNS: tuple[str, ...] = (
    "location", "property_type", "price_range", "bedrooms", "size",
    "finishing", "delivery_year", "resale", "payment_scheme",
)

#: Which criteria slot(s) each questionnaire column answers — the
#: skip-if-known rule and the answer mapping both use it.
_COLUMN_SLOTS: dict[str, tuple[str, ...]] = {
    "location": ("compounds", "cities", "governorates"),
    "property_type": ("property_types",),
    "price_range": ("budget_min_egp", "budget_max_egp"),
    "bedrooms": ("bedrooms_min", "bedrooms_max"),
    "size": ("size_min_m2", "size_max_m2"),
    "finishing": ("finishing",),
    "delivery_year": ("delivery_year_min", "delivery_year_max"),
    "resale": ("resale",),
    "payment_scheme": ("payment_scheme",),
}

#: The price-range options (labels are UI copy; the bounds are the
#: programmatic answer mapping — the LLM never invents values).
_PRICE_RANGE_OPTIONS: tuple[tuple[str, int, int | None], ...] = (
    ("Under 1M EGP", 0, 1_000_000),
    ("1M – 2.5M EGP", 1_000_000, 2_500_000),
    ("2.5M – 5M EGP", 2_500_000, 5_000_000),
    ("5M – 10M EGP", 5_000_000, 10_000_000),
    ("10M – 20M EGP", 10_000_000, 20_000_000),
    ("20M – 50M EGP", 20_000_000, 50_000_000),
    ("50M+ EGP", 50_000_000, None),
)

# Static option floors (used when no database is configured).
_TYPE_FLOOR = (
    "apartment", "villa", "townhouse", "twin_house", "duplex",
    "penthouse", "studio", "chalet",
)
_FINISHING_FLOOR = (
    "finished", "semi_finished", "core_and_shell", "finished_furnished",
    "finished_ultra",
)
_LOCATION_FLOOR = (
    "New Cairo", "Sheikh Zayed", "North Coast", "6th October", "Maadi",
    "Mostakbal City", "Palm Hills", "Madinty",
)

# Slider bounds for numeric questions (the widget parameters).
_BEDROOMS_SLIDER: dict[str, Any] = {"min_value": 1, "max_value": 10, "step": 1, "unit": "rooms"}
_SIZE_SLIDER: dict[str, Any] = {"min_value": 50, "max_value": 600, "step": 10, "unit": "m²"}
_DELIVERY_SLIDER: dict[str, Any] = {"min_value": 2024, "max_value": 2032, "step": 1, "unit": "year"}

_questionnaire_seq = 0


def _questionnaire_id() -> str:
    global _questionnaire_seq
    _questionnaire_seq += 1
    return f"rq_{_questionnaire_seq}"


async def _facet_options(
    context: ToolContext, facet: str, *, limit: int = 8
) -> list[str]:
    """Live option values from the database (facet counts), one bounded
    read — the questionnaire's values are programmatic by construction."""
    if context.session_factory is None:
        return []
    try:
        from src.db.repositories.properties import PropertiesRepository
        from src.db.search import PropertySearchFilters

        async with context.session_factory() as session:
            repo = PropertiesRepository(
                session, redis=context.redis,
                cache_version=context.cache_version,
            )
            facets = await repo.facets(PropertySearchFilters())
    except Exception as error:  # noqa: BLE001 - options degrade to floors
        logger.warning("report.questionnaire_facets_failed", error=str(error))
        return []
    return [
        str(value)
        for value, _count in (facets.get(facet) or [])[:limit]
        if value
    ]


async def _question_for(
    context: ToolContext, column: str, language: str
) -> SurveyQuestion | None:
    """One questionnaire column → its question, values programmatic."""
    label = _QUESTION_LABELS.get(column)
    if label is None:
        return None
    if language == "ar":
        label = _ARABIC_LABELS.get(column, label)

    if column == "location":
        # Multi-select (Addition 1): narrowing the report to areas X, Y
        # and Z in one pick, not three rounds.
        options = await _facet_options(context, "city")
        compounds = await _facet_options(context, "compound", limit=6)
        options = options + [c for c in compounds if c not in options]
        return SurveyQuestion(
            key="location",
            kind="multi",
            label=label,
            options=(options or list(_LOCATION_FLOOR))[:12],
        )
    if column == "property_type":
        options = await _facet_options(context, "property_type")
        return SurveyQuestion(
            key="property_type",
            kind="multi",
            label=label,
            options=options or list(_TYPE_FLOOR),
        )
    if column == "price_range":
        return SurveyQuestion(
            key="price_range",
            kind="select",
            label=label,
            options=[label_ for label_, _, _ in _PRICE_RANGE_OPTIONS],
        )
    if column == "bedrooms":
        return SurveyQuestion(
            key="bedrooms_min", kind="slider", label=label, **_BEDROOMS_SLIDER
        )
    if column == "size":
        return SurveyQuestion(
            key="size_max_m2", kind="slider", label=label, **_SIZE_SLIDER
        )
    if column == "delivery_year":
        return SurveyQuestion(
            key="delivery_year_min",
            kind="slider",
            label=label,
            **_DELIVERY_SLIDER,
        )
    if column == "finishing":
        options = await _facet_options(context, "finishing")
        return SurveyQuestion(
            key="finishing",
            kind="select",
            label=label,
            options=options or list(_FINISHING_FLOOR),
        )
    if column == "resale":
        return SurveyQuestion(
            key="resale",
            kind="select",
            label=label,
            options=["primary", "resale"],
        )
    if column == "payment_scheme":
        return SurveyQuestion(
            key="payment_scheme",
            kind="select",
            label=label,
            options=["cash", "installments", "cash_or_installments"],
        )
    return None


_QUESTION_LABELS = {
    "location": "Which areas should the report cover?",
    "property_type": "Which property type(s)?",
    "price_range": "What price range?",
    "bedrooms": "How many bedrooms?",
    "size": "Maximum size?",
    "finishing": "Finishing level?",
    "delivery_year": "Delivery year?",
    "resale": "Primary market or resale?",
    "payment_scheme": "Payment scheme?",
}

_ARABIC_LABELS = {
    "location": "المناطق اللي يغطيها التقرير؟",
    "property_type": "نوع العقار؟",
    "price_range": "نطاق السعر؟",
    "bedrooms": "عدد غرف النوم؟",
    "size": "أقصي مساحة؟",
    "finishing": "مستوى التشطيب؟",
    "delivery_year": "سنة التسليم؟",
    "resale": "سوق أول ولا ريسيل؟",
    "payment_scheme": "طريقة السداد؟",
}

_ARABIC_PROMPT = (
    "عشان أجهّز تقرير سوق مظبوط على احتياجك، اختار من دول الأول:"
)
_ENGLISH_PROMPT = "To tailor the report, pick a few filters first:"


async def build_report_questionnaire(
    context: ToolContext,
    state: AgentState,
    message: str,
    *,
    max_questions: int,
) -> SurveyBlock:
    """Design the report questionnaire.

    The *columns* are the model's choice (one ``utility_json`` call:
    which filters matter for this request, skipping known criteria);
    every option *value* is produced programmatically — DB facets,
    vocabularies or fixed bounds. A failed/absent model call falls to
    the deterministic floor (location, type, price range).
    """
    from src.agent.tools.survey_gen import detect_language

    language = detect_language(message)
    known = state.criteria.coverage_fields()
    chosen: list[str] = []

    if context.pool is not None:
        try:
            response = await context.pool.chat(
                build_report_questionnaire_messages(
                    message,
                    known_criteria=known,
                    columns=list(QUESTIONNAIRE_COLUMNS),
                    max_questions=max_questions,
                ),
                task="utility_json",
                temperature=0.0,
                response_json=True,
                max_tokens=300,
                session_id=context.session_id,
                user_id=context.user_id,
            )
            data = response.json()
            if isinstance(data, dict):
                chosen = [
                    str(c) for c in (data.get("columns") or [])
                    if isinstance(c, str) and c in QUESTIONNAIRE_COLUMNS
                ]
        except LLMError as error:
            logger.warning(
                "report.questionnaire_llm_floor", error_code=error.code
            )
        except Exception:  # noqa: BLE001 - bad JSON → floor
            logger.warning("report.questionnaire_bad_json")

    # Skip columns the criteria already answer; the floor questions fill
    # any remaining budget. One slot of the questions budget is held
    # back for the always-occurring notes question (Addition 2).
    chosen = [
        c for c in chosen
        if not any(state.criteria.model_dump().get(s) for s in _COLUMN_SLOTS[c])
    ]
    filter_budget = max(1, max_questions - 1)
    for fallback in ("location", "property_type", "price_range"):
        if len(chosen) >= filter_budget:
            break
        if fallback not in chosen and not any(
            state.criteria.model_dump().get(s) for s in _COLUMN_SLOTS[fallback]
        ):
            chosen.append(fallback)

    questions: list[SurveyQuestion] = []
    for column in chosen[:filter_budget]:
        question = await _question_for(context, column, language)
        if question is not None:
            questions.append(question)
    if not questions:
        # Absolute floor: the price range is always askable.
        question = await _question_for(context, "price_range", language)
        assert question is not None
        questions.append(question)

    # The notes question always closes the questionnaire (Addition 2):
    # the course-correction channel for when the model's picks miss the
    # mark — a free-text field the report prompt reads as guidance.
    questions.append(_notes_question(language, notes=state.notes))

    prompt = _ARABIC_PROMPT if language == "ar" else _ENGLISH_PROMPT
    return SurveyBlock(
        id=_questionnaire_id(),
        prompt=prompt,
        questions=questions,
    )


def _notes_question(language: str, notes: str | None) -> SurveyQuestion:
    """The always-occurring notes question (Addition 2) — a free-text
    field pre-filled with the session's standing notes, so the user can
    correct or steer the model's questionnaire picks."""
    if language == "ar":
        return SurveyQuestion(
            key="notes",
            kind="text",
            label="أي ملاحظات إضافية أو تعديلات؟ (اختياري)",
            optional=True,
            placeholder=(notes or None) and notes[:120] or None,
        )
    return SurveyQuestion(
        key="notes",
        kind="text",
        label="Any extra notes or corrections? (optional)",
        optional=True,
        placeholder=(notes or None) and notes[:120] or None,
    )


def apply_report_answers(
    state: AgentState, answers: Mapping[str, Any]
) -> dict[str, Any]:
    """Fold questionnaire answers into the criteria — programmatically.

    Questionnaire keys map to criteria slots here (``location`` splits
    into cities/compounds by the known-city rule, ``property_type`` →
    ``property_types``, ``price_range`` labels map to their budget
    bounds — the mapping table is code, not model output). Returns the
    sanitized updates (for the caller's history/telemetry)."""
    from src.agent.intent import _sanitize_model_criteria
    from src.agent.tools.filters import _KNOWN_CITY_WORDS

    mapped: dict[str, Any] = {}
    notes: str | None = None
    for key, value in dict(answers).items():
        if key == "price_range" and isinstance(value, str):
            for label, low, high in _PRICE_RANGE_OPTIONS:
                if value.strip().lower() == label.lower():
                    mapped["budget_min_egp"] = low
                    if high is not None:
                        mapped["budget_max_egp"] = high
                    break
            else:
                logger.warning(
                    "report.questionnaire_bad_price_range", value=value
                )
        elif key == "location":
            # Multi-select answers arrive as a list (Addition 1); a bare
            # string (the single-select shape) still maps to one slot.
            words = (
                [w for w in value if isinstance(w, str)]
                if isinstance(value, list)
                else [str(value)]
            )
            for word in words:
                slot = "cities" if word in _KNOWN_CITY_WORDS else "compounds"
                merged = list(mapped.get(slot) or [])
                if word not in merged:
                    merged.append(word)
                mapped[slot] = merged
        elif key == "property_type":
            types = value if isinstance(value, list) else [value]
            mapped["property_types"] = types
        elif key == "notes":
            # The always-occurring notes answer (Addition 2): standing
            # course-correction guidance, not a filter slot — it rides
            # the state and the report prompt, never the criteria.
            if isinstance(value, str) and value.strip():
                notes = value.strip()[:2000]
        else:
            mapped[key] = value
    updates = _sanitize_model_criteria(mapped)
    state.criteria.merge(updates)
    if notes is not None:
        state.notes = notes
    return updates


def has_report_artifact(state: AgentState) -> bool:
    """Whether this session already generated a report (the edit path)."""
    return any(
        isinstance(block, dict) and block.get("type") == "report"
        for block in state.artifacts
    )


# ---------------------------------------------------------------------------
# Data gathering (intrinsic queries) & the file pipeline
# ---------------------------------------------------------------------------


async def gather_report_data(
    context: ToolContext, state: AgentState
) -> dict[str, Any]:
    """Stats-first data gathering for the report — the tool performs
    its own queries through the shared engine (no data-query tool).

    ``areas`` is the snapshot leaderboard (avg EGP/m² per compound —
    no time axis exists while the database holds a single stats
    snapshot; ``trend`` stays reserved for a future multi-snapshot
    database).
    """
    from src.agent.tools.filters import parse_filters
    from src.agent.tools.queries import run_query

    filters = parse_filters({}, base=state.criteria).filters

    areas = await run_query(
        context, state, {"x": "compound", "y": "avg_price_per_m2", "filters": filters}
    )
    bands = await run_query(
        context, state, {"x": "price_band", "y": "count", "filters": filters}
    )

    price_stats: dict[str, Any] | None = None
    total: int | None = None
    if context.session_factory is not None and filters is not None:
        from src.db.repositories.properties import PropertiesRepository

        async with context.session_factory() as session:
            repo = PropertiesRepository(
                session,
                redis=context.redis,
                cache_version=context.cache_version,
            )
            price_stats = await repo.price_stats(filters)
            total = await repo.count(filters)

    return {
        "areas": None if areas.get("empty") else areas,
        "bands": None if bands.get("empty") else bands,
        "price_stats": price_stats,
        "total": total,
        "filters": (
            filters.model_dump(mode="json", exclude_defaults=True)
            if filters is not None
            else {}
        ),
    }


def build_data_context(data: Mapping[str, Any]) -> str:
    """Compact JSON data context for the report prompt (bounded)."""
    context: dict[str, Any] = {}
    areas = data.get("areas")
    if isinstance(areas, Mapping):
        context["market_stats"] = {
            "title": areas.get("title"),
            "by_compound": (areas.get("summary") or {}).get("by_compound"),
        }
    bands = data.get("bands")
    if isinstance(bands, Mapping):
        context["price_distribution"] = (
            bands.get("summary", {}).get("by_price_band") or {}
        )
    price_stats = data.get("price_stats")
    if isinstance(price_stats, Mapping):
        context["price_statistics"] = {
            k: v for k, v in price_stats.items() if v is not None
        }
    if data.get("total") is not None:
        context["matching_properties"] = data.get("total")
    if data.get("filters"):
        context["filters"] = data.get("filters")
    return json.dumps(context, ensure_ascii=False, default=str)[:8000]


async def generate_report_markdown(
    context: ToolContext, user_message: str, data_context: str
) -> tuple[str, str | None, str | None]:
    """One deep_synthesis call → (Markdown, model, provider) — the rare
    flagship spend; the model/provider ride along for usage attribution."""
    pool = context.pool
    if pool is None:
        raise LLMError(
            "Report generation requires an LLM (none configured).",
            details={"tool": TOOL_NAME},
        )
    response = await pool.chat(
        build_report_messages(user_message, data_context),
        task="deep_synthesis",
        temperature=0.3,
        max_tokens=3000,
        session_id=context.session_id,
        user_id=context.user_id,
        device_id=context.device_id,
    )
    markdown = (response.content or "").strip()
    if len(markdown) < MIN_REPORT_CHARS:
        raise _report_too_short_error(markdown)
    return markdown[:MAX_REPORT_CHARS], response.model, response.provider


def _report_too_short_error(markdown: str) -> Exception:
    """Build the too-short-report error (named for what it is)."""
    from src.core.exceptions import LLMResponseFormatError

    return LLMResponseFormatError(
        "Report generation returned suspiciously little content",
        details={"length": len(markdown)},
    )


def _report_title(markdown: str, fallback: str) -> str:
    """First H1, else the fallback."""
    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()[:120]
    return fallback


# ---------------------------------------------------------------------------
# Marker assembly: charts & tables within the .md file
# ---------------------------------------------------------------------------


def build_report_charts(
    data: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """The report's chart configs, keyed by marker name.

    Built from the tool's own query datasets: ``areas`` (the avg
    EGP/m² per-compound leaderboard — the snapshot's market picture)
    and ``bands`` (the price distribution bar). A dataset that came
    back empty is simply absent — the writer's marker then lands in
    the appendix only if the artifact exists.
    """
    from src.agent.tools.chart_gen import bar_chart_config

    charts: dict[str, dict[str, Any]] = {}
    areas = data.get("areas")
    if isinstance(areas, Mapping) and areas.get("series"):
        labels = [str(label) for label in areas.get("labels") or []]
        values = [
            float(v)
            for v in ((areas.get("series") or [{}])[0].get("data") or [])
            if v is not None
        ]
        title = str(areas.get("title") or "Avg EGP/m² by compound")
        config = bar_chart_config(
            title, labels, values, horizontal=True,
            axis_label="EGP/m² (thousands)",
        )
        charts["areas"] = {"title": title, "config": config}

    bands = data.get("bands")
    if isinstance(bands, Mapping) and bands.get("series"):
        labels = [str(label) for label in bands.get("labels") or []]
        values = [
            float(v)
            for v in ((bands.get("series") or [{}])[0].get("data") or [])
            if v is not None
        ]
        total = data.get("total")
        title = (
            f"Price distribution — {total} matching properties"
            if total is not None
            else "Price distribution"
        )
        config = bar_chart_config(title, labels, values)
        charts["bands"] = {"title": title, "config": config}
    return charts


def _md_table(rows: list[list[Any]], headers: list[str]) -> str:
    """A markdown table from rows (``|``-delimited, header + rule)."""
    def cell(value: Any) -> str:
        return str(value if value is not None else "—")

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(cell(v) for v in row) + " |")
    return "\n".join(lines)


def build_report_tables(
    data: Mapping[str, Any]
) -> dict[str, str]:
    """The report's data tables, keyed by marker name."""
    tables: dict[str, str] = {}
    price_stats = data.get("price_stats")
    if isinstance(price_stats, Mapping) and price_stats:
        rows = [
            [key, value]
            for key, value in price_stats.items()
            if value is not None
        ]
        if rows:
            tables["price_stats"] = _md_table(rows, ["Metric", "Value"])

    bands = data.get("bands")
    if isinstance(bands, Mapping):
        by_band = (bands.get("summary") or {}).get("by_price_band") or {}
        if isinstance(by_band, Mapping) and by_band:
            rows = [[band, count] for band, count in by_band.items()]
            tables["summary"] = _md_table(
                rows, ["Price band", "Properties"]
            )
    return tables


def chart_fence(title: str, config: Mapping[str, Any]) -> str:
    """The self-contained chart artifact inside the .md file.

    A fenced ```` ```chart ```` block carrying the Chart.js config as
    JSON: the file renders its charts wherever markdown + the chart
    JSON are understood, and the download serves it verbatim.
    """
    payload = json.dumps(
        {"title": title, "config": config},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return f"```chart\n{payload}\n```"


def assemble_report_markdown(
    markdown: str,
    charts: Mapping[str, Mapping[str, Any]],
    tables: Mapping[str, str],
) -> str:
    """Replace the writer's markers with real artifacts; append the
    unused ones as a data appendix.

    The model proposes placement; the tool disposes — every number and
    chart in the final file comes from the data queries, never from the
    writer's imagination (§5's posture, made mechanical).
    """

    def _replace(match: re.Match[str]) -> str:
        kind, name = match.group(1), match.group(2)
        if kind == "chart" and name in charts:
            chart = charts[name]
            return chart_fence(
                str(chart.get("title") or name), chart.get("config") or {}
            )
        if kind == "table" and name in tables:
            return tables[name]
        return match.group(0)  # unknown marker: left verbatim, stripped below

    assembled = _MARKER_RE.sub(_replace, markdown)
    # Which artifacts the writer actually placed (checked against the
    # *original* markdown — the markers are gone from the assembled
    # text). Whitespace-tolerant: ``{{ chart:trend }}`` counts.
    placed = set(_MARKER_RE.findall(markdown))
    used_charts = {
        name for kind, name in placed if kind == "chart" and name in charts
    }
    used_tables = {
        name for kind, name in placed if kind == "table" and name in tables
    }
    # Markers still present but unknown (writer hallucinated a name)
    # are removed so no raw {{...}} ships in the file.
    assembled = _MARKER_RE.sub("", assembled)

    unused_charts = [
        (name, charts[name]) for name in charts if name not in used_charts
    ]
    unused_tables = [
        (name, tables[name]) for name in tables if name not in used_tables
    ]
    if unused_charts or unused_tables:
        appendix: list[str] = ["", "## Data appendix", ""]
        for name, chart in unused_charts:
            appendix.append(chart_fence(
                str(chart.get("title") or name), chart.get("config") or {}
            ))
        for _name, table in unused_tables:
            appendix.extend(["", table])
        assembled = assembled.rstrip() + "\n" + "\n".join(appendix)
    return assembled[:MAX_REPORT_CHARS]


# A ```chart fence: the whole fenced block (info string through closing
# fence), so the display form can replace it with a clean reference.
_CHART_FENCE_RE = re.compile(r"```chart\n.*?\n```", re.DOTALL)


def display_markdown(assembled: str, charts: Mapping[str, Any]) -> str:
    """The chat block's display markdown — chart fences replaced by a
    plain one-line reference, so the report block never re-renders the
    charts the same turn already streams as live chart blocks (the
    double-render bug: the chart rendered outside the report, then a
    second time inside its markdown).

    The ``md`` file keeps its fenced copies (the download serves them
    verbatim); only the *inline chat display* de-fences. A chart the
    writer placed under a heading becomes a small italic line naming
    the chart, keeping the section structure readable.
    """
    def _reference(match: re.Match[str]) -> str:
        try:
            payload = json.loads(
                match.group(0)[len("```chart\n") : -len("\n```")]
            )
        except ValueError:
            return match.group(0)
        title = str(payload.get("title") or "chart")
        return f"*[{title} — rendered as the chart above]*"

    return _CHART_FENCE_RE.sub(_reference, assembled)


async def persist_report(
    context: ToolContext,
    *,
    session_id: str,
    user_key: str,
    title: str,
    markdown: str,
) -> int | None:
    """Insert into chat_reports; returns the report id (or None when
    the DB is unconfigured — the block still renders inline)."""
    from src.db.repositories.chat import ChatRepository

    if context.session_factory is None:
        return None
    async with context.session_factory() as session:
        repo = ChatRepository(session)
        return await repo.create_report(
            session_id=session_id,
            user_key=user_key,
            title=title,
            markdown=markdown,
        )


# ---------------------------------------------------------------------------
# The tool
# ---------------------------------------------------------------------------


@register_tool(TOOL_NAME)
async def report_gen(
    context: ToolContext, state: AgentState, arguments: Mapping[str, Any]
) -> dict[str, Any]:
    """One leg of the multi-turn report flow.

    ``arguments``: ``message`` (the user's request), ``phase``
    (``"questionnaire"`` — the default — or ``"generate"``). The
    questionnaire turn returns the survey block the graph parks in
    the state; the generate turn returns the ``.md`` file's markdown
    with charts/tables embedded, the chart configs (streamed as live
    chart blocks), and the persisted report id.
    """
    user_message = str(arguments.get("message", ""))
    phase = str(arguments.get("phase") or PHASE_QUESTIONNAIRE)

    if phase != PHASE_GENERATE:
        survey = await build_report_questionnaire(
            context,
            state,
            user_message,
            max_questions=int(
                getattr(
                    context.settings, "agent_survey_max_questions", 4
                )
            ),
        )
        return {
            "tool": TOOL_NAME,
            "phase": PHASE_QUESTIONNAIRE,
            "survey": survey.model_dump(),
        }

    data = await gather_report_data(context, state)
    data_context = build_data_context(data)
    # The standing notes (Addition 2) ride the request as user guidance —
    # the course-correction channel the questionnaire's notes question
    # collected ("skip off-plan", "focus on resale villas" …).
    message_with_notes = user_message
    if state.notes:
        message_with_notes = (
            f"{user_message}\n\n[User notes — honor them]\n{state.notes}"
        )
    markdown, model, provider = await generate_report_markdown(
        context, message_with_notes, data_context
    )
    charts = build_report_charts(data)
    tables = build_report_tables(data)
    assembled = assemble_report_markdown(markdown, charts, tables)

    title = _report_title(
        assembled, f"Market report — {datetime.now(timezone.utc):%b %Y}"
    )

    user_key = context.user_id or "anonymous"
    report_id = await persist_report(
        context,
        session_id=state.session_id,
        user_key=user_key,
        title=title,
        markdown=assembled,
    )
    result = {
        "tool": TOOL_NAME,
        "phase": PHASE_GENERATE,
        "report_id": report_id,
        "title": title,
        "md": assembled,
        # The chat block's display markdown: chart fences de-fenced so
        # the block never re-renders the charts streaming as live chart
        # blocks beside it (the download serves the fenced md verbatim).
        "display_md": display_markdown(assembled, charts),
        # Chart configs for the live block stream (the .md carries its
        # own embedded copies in ```chart fences).
        "charts": [
            {"title": str(chart.get("title")), "config": chart.get("config")}
            for chart in charts.values()
        ],
        "filters": data.get("filters"),
        "model": model,
        "provider": provider,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    context.shared["last_report"] = result
    context.shared["last_dataset_title"] = title
    return result


__all__ = [
    "PHASE_GENERATE",
    "PHASE_QUESTIONNAIRE",
    "QUESTIONNAIRE_COLUMNS",
    "TOOL_NAME",
    "apply_report_answers",
    "assemble_report_markdown",
    "build_data_context",
    "build_report_charts",
    "build_report_questionnaire",
    "build_report_tables",
    "chart_fence",
    "display_markdown",
    "generate_report_markdown",
    "has_report_artifact",
    "persist_report",
    "report_gen",
]
