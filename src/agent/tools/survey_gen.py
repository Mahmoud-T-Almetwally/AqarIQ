"""survey_gen — the missing-criteria survey tool (§4 Layer 2).

When Jev flags missing criteria, this tool emits a strict JSON survey
block (sliders/dropdowns); the frontend renders it, the answers POST
back, and the graph resumes from the ``awaiting_criteria`` state — "a
clean state machine with one extra round-trip".

Two generation paths, exactly like the intent layer:

* **LLM-designed** (``utility_json`` chain — otherwise-idle budgets,
  Agent-LLM.md §4): the survey prompt designs questions in the user's
  language, skipping known criteria.
* **Deterministic template** (no pool / LLM trouble): a fixed
  budget → type → bedrooms sequence — covers every canonical slot with
  the same widget parameters the LLM path would choose.

Both paths produce :class:`~src.agent.blocks.SurveyBlock`-shaped data
with at most ``agent_survey_max_questions`` questions, and both skip
slots the criteria already carry (never re-ask what is known).
"""

from __future__ import annotations

from typing import Any
from collections.abc import Mapping

from src.agent.blocks import SurveyBlock
from src.agent.llm.pool import LLMPool
from src.agent.prompts import build_survey_messages
from src.agent.state import AgentState
from src.agent.tools.base import ToolContext, register_tool
from src.core.exceptions import LLMError
from src.core.logging import get_logger

logger = get_logger(__name__)

TOOL_NAME = "survey_gen"

# Widget parameters shared by both paths (the survey prompt encodes the
# same numbers — keep them in sync).
BUDGET_SLIDER = {
    "min_value": 500_000,
    "max_value": 100_000_000,
    "step": 500_000,
    "unit": "EGP",
}
TYPE_OPTIONS = [
    "apartment", "villa", "townhouse", "twin_house", "duplex",
    "penthouse", "studio", "chalet", "roof", "cabin",
]

# Default template question order: highest-value slots first.
_TEMPLATE_QUESTIONS: tuple[dict[str, Any], ...] = (
    {
        "key": "budget_max_egp",
        "kind": "slider",
        "label": "What's your maximum budget?",
        **BUDGET_SLIDER,
    },
    {
        "key": "property_types",
        "kind": "select",
        "label": "What type of property?",
        "options": TYPE_OPTIONS,
    },
    {
        "key": "compounds",
        "kind": "select",
        "label": "Which area or compound?",
        # Free-entry "combobox": the frontend renders the canonical
        # hotspots and accepts typed input (locations autocomplete on
        # the frontend has its own typeahead endpoint).
        "options": [
            "New Cairo", "Sheikh Zayed", "North Coast", "Madinti",
            "Mostakbal City", "Maadi", "Heliopolis", "6th October",
        ],
    },
    {
        "key": "bedrooms_min",
        "kind": "slider",
        "label": "Minimum bedrooms?",
        "min_value": 1,
        "max_value": 10,
        "step": 1,
    },
)

# Which slots each question satisfies (for skipping known ones).
_QUESTION_SLOT = {
    "budget_max_egp": ("budget_max_egp", "budget_min_egp"),
    "property_types": ("property_types",),
    "compounds": ("compounds", "cities", "governorates"),
    "bedrooms_min": ("bedrooms_min", "bedrooms_max"),
}


def _template_survey(
    criteria: Mapping[str, Any],
    *,
    max_questions: int,
    language: str,
    location_options: list[str] | None = None,
) -> SurveyBlock:
    """The deterministic fallback: known-slot-skipping template.

    ``location_options`` are the *programmatic* values (live facet
    counts when a database is configured) — the survey tool performs
    its own query for the values it offers; the static list is only the
    no-database floor.
    """
    questions = []
    for template in _TEMPLATE_QUESTIONS:
        slots = _QUESTION_SLOT.get(template["key"], (template["key"],))
        if any(criteria.get(slot) for slot in slots):
            continue
        question = dict(template)
        if template["key"] == "compounds":
            options = location_options or [
                "New Cairo", "Sheikh Zayed", "North Coast", "Madinty",
                "Mostakbal City", "Maadi", "Heliopolis", "6th October",
            ]
            question["options"] = options[:12]
        if language == "ar":
            question["label"] = _ARABIC_LABELS[template["key"]]
            if question.get("options") and template["key"] == "property_types":
                question["options"] = list(TYPE_OPTIONS)  # keys stay canonical
        questions.append(question)
        if len(questions) >= max_questions:
            break

    prompt = (
        "لأجهّز لك أفضل النتائج، محتاج أعرف شوية تفاصيل بسيطة:"
        if language == "ar"
        else "To find you the best matches, I need a few quick details:"
    )
    return SurveyBlock(
        id=f"sq_{_survey_counter()}",
        prompt=prompt,
        questions=questions,  # type: ignore[arg-type]  # coerced by pydantic
    )


async def location_options(context: ToolContext) -> list[str]:
    """Live location values for the survey's options — the tool's own
    bounded query (facet counts), with the static floor when no
    database is configured. The LLM never authors option values."""
    if context.session_factory is None:
        return []
    try:
        from src.db.repositories.properties import PropertiesRepository
        from src.db.search import PropertySearchFilters

        async with context.session_factory() as session:
            repo = PropertiesRepository(
                session,
                redis=context.redis,
                cache_version=context.cache_version,
            )
            facets = await repo.facets(PropertySearchFilters())
    except Exception as error:  # noqa: BLE001 - options degrade to the floor
        logger.warning("survey.facets_failed", error=str(error))
        return []
    options: list[str] = []
    for facet in ("city", "compound"):
        for value, _count in facets.get(facet) or []:
            if value and str(value) not in options:
                options.append(str(value))
    return options[:12]


_ARABIC_LABELS = {
    "budget_max_egp": "ميزانيتك القصوى؟",
    "property_types": "نوع العقار؟",
    "compounds": "المنطقة أو الكومباوند؟",
    "bedrooms_min": "أقل عدد غرف نوم؟",
}

_survey_seq = 0


def _survey_counter() -> int:
    global _survey_seq
    _survey_seq += 1
    return _survey_seq


def _sanitize_llm_survey(
    data: Mapping[str, Any],
    criteria: Mapping[str, Any],
    *,
    max_questions: int,
    location_options: list[str] | None = None,
) -> SurveyBlock | None:
    """Validate the LLM's survey design against the block contract.

    Unknown kinds, missing labels, already-known slots and overlong
    lists are dropped; a survey with zero valid questions returns
    ``None`` (caller falls back to the template). Location options are
    *replaced* with the programmatic values — the model designs the
    question, the system supplies the answers' vocabulary.
    """
    questions: list[dict[str, Any]] = []
    for raw in data.get("questions") or []:
        if not isinstance(raw, dict):
            continue
        key = raw.get("key")
        kind = raw.get("kind")
        label = raw.get("label")
        if not key or kind not in ("slider", "select", "boolean") or not label:
            continue
        slots = _QUESTION_SLOT.get(key, (key,))
        if any(criteria.get(slot) for slot in slots):
            continue
        question: dict[str, Any] = {
            "key": str(key)[:40],
            "kind": kind,
            "label": str(label)[:120],
            "optional": bool(raw.get("optional")),
        }
        if kind == "slider":
            try:
                question["min_value"] = int(raw.get("min_value", 0))
                question["max_value"] = int(raw.get("max_value", 0))
                question["step"] = max(1, int(raw.get("step", 1)))
                question["unit"] = raw.get("unit")
            except (TypeError, ValueError):
                continue
            if question["min_value"] >= question["max_value"]:
                continue
        elif kind == "select":
            options = [
                str(o)[:60] for o in (raw.get("options") or []) if o
            ]
            if not options:
                continue
            if key == "compounds" and location_options:
                options = location_options[:12]  # programmatic values
            question["options"] = options[:12]
        questions.append(question)
        if len(questions) >= max_questions:
            break
    if not questions:
        return None
    return SurveyBlock(
        id=f"sq_{_survey_counter()}",
        prompt=str(data.get("prompt") or "A few quick questions:")[:300],
        questions=questions,  # type: ignore[arg-type]  # coerced by pydantic
    )


def detect_language(message: str) -> str:
    """Cheap language probe: Arabic-script share of the message."""
    if not message:
        return "en"
    arabic = sum(1 for ch in message if "\u0600" <= ch <= "\u06ff")
    return "ar" if arabic > len(message) * 0.25 else "en"


async def generate_survey(
    context: ToolContext,
    message: str,
    criteria: Mapping[str, Any],
    *,
    max_questions: int,
) -> SurveyBlock:
    """Design the missing-criteria survey (LLM path, template floor)."""
    language = detect_language(message)
    pool: LLMPool | None = context.pool
    options = await location_options(context)
    if pool is not None:
        try:
            response = await pool.chat(
                build_survey_messages(message, sorted(criteria.keys())),
                task="utility_json",
                temperature=0.2,
                response_json=True,
                max_tokens=700,
                session_id=context.session_id,
                user_id=context.user_id,
            )
            data = response.json()
            if isinstance(data, dict):
                survey = _sanitize_llm_survey(
                    data, criteria, max_questions=max_questions,
                    location_options=options,
                )
                if survey is not None:
                    return survey
        except LLMError as error:
            logger.warning(
                "survey.llm_fallback_template", error_code=error.code
            )
        except Exception:  # noqa: BLE001 - bad JSON → template
            logger.warning("survey.bad_json_fallback_template")
    return _template_survey(
        criteria,
        max_questions=max_questions,
        language=language,
        location_options=options,
    )


def apply_survey_answers(
    state: AgentState, answers: Mapping[str, Any]
) -> dict[str, Any]:
    """Fold survey answers into the criteria (the resume half of the
    state machine) — values validated by the same sanitizer the intent
    layer uses, so a tampered slider value cannot smuggle nonsense in."""
    from src.agent.intent import _sanitize_model_criteria

    updates = _sanitize_model_criteria(dict(answers))
    # Survey budget answers are ceilings by construction.
    state.criteria.merge(updates)
    return updates


@register_tool(TOOL_NAME)
async def survey_gen(
    context: ToolContext, state: AgentState, arguments: Mapping[str, Any]
) -> dict[str, Any]:
    """Emit the survey block for the current criteria gaps."""
    criteria = state.criteria.model_dump()
    survey = await generate_survey(
        context,
        arguments.get("message", ""),
        criteria,
        max_questions=int(
            context.settings.agent_survey_max_questions
        ),
    )
    return {
        "tool": TOOL_NAME,
        "survey": survey.model_dump(),
    }


__all__ = [
    "TOOL_NAME",
    "apply_survey_answers",
    "detect_language",
    "generate_survey",
    "location_options",
    "survey_gen",
]
