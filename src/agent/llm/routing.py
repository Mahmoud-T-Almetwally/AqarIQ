"""Task assignment — which models serve which job, in what failover order.

The rewrite makes two things explicit that the old table only implied:

* **Model groups.** Every model in the catalog is grouped by the job it
  is assigned to (the agent-loop spec: "group and assign each model a
  specific task"). The groups are the *roster*; task profiles below
  compose them into chains.

  * ``decision`` — the vLLM-SR d3 decision model: intent routing, the
    first LLM hop of every turn (System One protocol, one call).
  * ``guard`` — Groq's ``llama-prompt-guard-2`` classifiers: the
    safety screen every message passes *before* the decision model,
    with huge daily budgets (14.4K RPD) so guarding never risks the
    chat budget.
  * ``chat`` — the Gemini Flash-Lite pair: the only *conversational-
    scale* Gemini budgets (15 RPM / 500 RPD per key).
  * ``deep`` — the Gemini flagship tier (20 RPD per key each): report
    generation and long-form analysis, the rare-but-valuable jobs.
  * ``etl`` / ``utility`` — Groq generative models with separate
    1K-RPD buckets: nightly extraction and small structured side-tasks.

* **The descent rule.** When a model's quota is out, the pool first
  rotates *keys for the same model* (each key/account carries its own
  per-model quota — see :mod:`src.agent.llm.keys`). Only when every
  key's quota for that model is spent does it descend: a smaller
  Gemini model next, and Groq's keys after the Gemini tier is gone —
  Groq rotating its own keys by the same logic. The chains below bake
  that order in: Gemini primary → Gemini fallbacks (flagship →
  mid-tier → lite) → Groq models.

===================================  ==========================================
Task profile                          Default chain (first → last)
===================================  ==========================================
``chat_synthesis``                    gemini-3.5-flash-lite →
                                      gemini-3.1-flash-lite →
                                      groq gpt-oss-120b →
                                      groq qwen3.8-27b
``deep_synthesis``                    gemini-4-hydrogen →
                                      gemini-3.8-flash → gemini-3.6-flash →
                                      gemini-3-flash → gemini-2.5-flash →
                                      gemini-2.5-flash-lite → …chat chain
``etl_extraction``                    groq gpt-oss-120b →
                                      groq gpt-oss-20b →
                                      groq qwen3.8-27b
``guardrail``                         groq llama-prompt-guard-2-86m →
                                      groq llama-prompt-guard-2-22m
``moderation``                        groq gpt-oss-safeguard-20b →
                                      guardrail chain
``utility_json``                      groq gpt-oss-20b →
                                      groq qwen3.8-27b →
                                      groq gpt-oss-120b
``intent_routing``                    the configured SR decision model
===================================  ==========================================

Every chain stays env-overridable (``LLM_CHAIN_CHAT_SYNTHESIS`` …,
comma-separated) — swapping a model is a deploy-time change, matching
the project's configuration philosophy. Chain entries must resolve to
a known provider (validated at startup); unknown ids fail fast.
"""

from __future__ import annotations

from typing import Any

from src.agent.llm.quotas import resolve_provider

# ---------------------------------------------------------------------------
# Model groups (the roster each task draws from)
# ---------------------------------------------------------------------------

# The SR decision model (vLLM Semantic Router, System One protocol).
SR_DECISION_MODEL = "vllm-sr/d3-ultra"

GEMINI_LITE_PRIMARY = "gemini-3.5-flash-lite"
GEMINI_LITE_FALLBACK = "gemini-3.1-flash-lite"
GROQ_WORKHORSE = "openai/gpt-oss-120b"
GROQ_UTILITY_SMALL = "openai/gpt-oss-20b"
GROQ_UTILITY_ALT = "qwen/qwen3.8-27b"
GROQ_GUARD_LARGE = "meta-llama/llama-prompt-guard-2-86m"
GROQ_GUARD_SMALL = "meta-llama/llama-prompt-guard-2-22m"
GROQ_SAFEGUARD = "openai/gpt-oss-safeguard-20b"

# The Gemini flagship tier: 20 RPD per key each — deep synthesis spends
# them in *quality* order (newest flagship first), then descends to the
# conversational-scale lite pair, then Groq.
GEMINI_FLAGSHIPS: tuple[str, ...] = (
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3-flash",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
)

MODEL_GROUPS: dict[str, tuple[str, ...]] = {
    "decision": (SR_DECISION_MODEL,),
    "guard": (GROQ_GUARD_LARGE, GROQ_GUARD_SMALL),
    "chat": (GEMINI_LITE_PRIMARY, GEMINI_LITE_FALLBACK),
    "deep": GEMINI_FLAGSHIPS,
    "etl": (GROQ_WORKHORSE, GROQ_UTILITY_SMALL, GROQ_UTILITY_ALT),
    "utility": (GROQ_UTILITY_SMALL, GROQ_UTILITY_ALT, GROQ_WORKHORSE),
}


class TaskProfile:
    """One named job the LLM layer serves, with its default chain."""

    def __init__(self, name: str, description: str, chain: tuple[str, ...]) -> None:
        self.name = name
        self.description = description
        self.default_chain = chain

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "default_chain": list(self.default_chain),
        }


def _chain(*groups: tuple[str, ...]) -> tuple[str, ...]:
    """Compose groups into a chain (de-duplicated, order preserved)."""
    merged: list[str] = []
    for group in groups:
        for model in group:
            if model not in merged:
                merged.append(model)
    return tuple(merged)


TASK_PROFILES: dict[str, TaskProfile] = {
    p.name: p
    for p in (
        TaskProfile(
            "chat_synthesis",
            "Conversational answer synthesis (agent Layer 4): the "
            "conversational-scale lite pair, then Groq's separate "
            "1K-RPD buckets.",
            _chain(MODEL_GROUPS["chat"], MODEL_GROUPS["etl"][:1], (GROQ_UTILITY_ALT,)),
        ),
        TaskProfile(
            "deep_synthesis",
            "Rare, high-value long-form output (market reports, deep "
            "analysis): the 20-RPD flagship tier descends into the chat "
            "chain when spent — the descent rule made explicit.",
            _chain(
                MODEL_GROUPS["deep"],
                MODEL_GROUPS["chat"],
                (GROQ_WORKHORSE, GROQ_UTILITY_ALT),
            ),
        ),
        TaskProfile(
            "etl_extraction",
            "Batched structured extraction over broker descriptions "
            "(ETL Stage 4 / extractor) — Groq-first, never competes "
            "with chat budgets.",
            _chain(MODEL_GROUPS["etl"]),
        ),
        TaskProfile(
            "guardrail",
            "Prompt-injection / safety screen (agent loop step 1): the "
            "prompt-guard classifiers with 14.4K RPD budgets.",
            _chain(MODEL_GROUPS["guard"]),
        ),
        TaskProfile(
            "moderation",
            "Content moderation / safety classification: the dedicated "
            "safeguard model, then the guard chain.",
            _chain((GROQ_SAFEGUARD,), MODEL_GROUPS["guard"]),
        ),
        TaskProfile(
            "utility_json",
            "Small structured side-tasks (criteria slot extraction, "
            "titles, JSON repair, labels) — spends otherwise-idle "
            "budgets first, the workhorse 120b last.",
            _chain(MODEL_GROUPS["utility"]),
        ),
        TaskProfile(
            "intent_routing",
            "Intent + routing decisions (agent loop step 2): the SR "
            "decision model over the System One protocol, single-key "
            "by design (§4 Layer 1: keys from one IP share budgets).",
            (SR_DECISION_MODEL,),
        ),
    )
}

# settings field that overrides each profile's chain (env-deployable).
_SETTING_BY_TASK = {
    "chat_synthesis": "llm_chain_chat_synthesis",
    "deep_synthesis": "llm_chain_deep_synthesis",
    "etl_extraction": "llm_chain_etl_extraction",
    "guardrail": "llm_chain_guardrail",
    "moderation": "llm_chain_moderation",
    "utility_json": "llm_chain_utility_json",
    "intent_routing": None,  # sr_router_model owns this chain
}


def resolve_chain(task: str, settings: Any) -> list[str]:
    """The failover chain for ``task``: env override or profile default.

    ``intent_routing`` resolves to the configured SR decision model. An
    unknown task name is a programming error and raises ``ValueError``
    immediately (callers pass literals; there is no user input here).
    """
    profile = TASK_PROFILES.get(task)
    if profile is None:
        valid = ", ".join(sorted(TASK_PROFILES))
        raise ValueError(f"Unknown task profile {task!r}; valid: {valid}")

    if task == "intent_routing":
        chain = [str(getattr(settings, "sr_router_model") or SR_DECISION_MODEL)]
    else:
        setting_name = _SETTING_BY_TASK[task]
        assert setting_name is not None  # only intent_routing maps to None
        override = list(getattr(settings, setting_name) or [])
        chain = override or list(profile.default_chain)

    unresolvable = [model for model in chain if resolve_provider(model) is None]
    if unresolvable:
        raise ValueError(
            f"Task {task!r} chain contains unresolvable models: "
            f"{', '.join(unresolvable)}"
        )
    # de-duplicated while preserving failover order
    return list(dict.fromkeys(chain))


def groups_snapshot() -> dict[str, list[str]]:
    """The model groups (dashboard roster view)."""
    return {name: list(models) for name, models in MODEL_GROUPS.items()}


def profiles_snapshot(settings: Any) -> list[dict[str, Any]]:
    """Task profiles with their *effective* chains, for the dashboard."""
    return [
        {
            **profile.as_dict(),
            "chain": resolve_chain(profile.name, settings),
        }
        for profile in TASK_PROFILES.values()
    ]


__all__ = [
    "MODEL_GROUPS",
    "SR_DECISION_MODEL",
    "TASK_PROFILES",
    "TaskProfile",
    "groups_snapshot",
    "profiles_snapshot",
    "resolve_chain",
]
