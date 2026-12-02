"""Task tiering — which models serve which job, in what failover order.

The provider lineups are a *portfolio*: fast small models with generous
daily budgets, big models with tiny ones (20 requests per key per day),
and specialist classifiers. Spending the right budget on the right task
is what "preserve requests while giving a better experience" means
concretely:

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
``intent_routing``                    the configured SR router model
===================================  ==========================================

Why these orders:

* **Chat synthesis** stays on the Flash-Lite pair (15 RPM / 500 RPD per
  key — the only *conversational-scale* Gemini budgets) and falls back
  to Groq's separate 1K-RPD buckets rather than burning Gemini's tiny
  20-RPD flagship budgets.
* **Deep synthesis** (market reports, long analysis the report tool
  emits) is exactly the rare-but-valuable job the 20-RPD flagship
  models exist for; when those are spent it degrades gracefully into
  the chat chain instead of failing.
* **ETL extraction** keeps its Groq-first posture (separate TPM/TPD
  buckets per model, so the nightly batch never competes with chat)
  and the two same-quota siblings as fallbacks.
* **Guardrail / moderation** are cheap classifiers with huge daily
  budgets (14.4K RPD) — running them never risks the chat budget.
  gpt-oss-safeguard-20b leads moderation (the actual moderation model)
  and falls back to the prompt-guard pair.
* **Utility JSON** (title generation, JSON repair, tiny structured
  side-tasks) deliberately spends the *otherwise-idle* gpt-oss-20b /
  qwen buckets first, touching the chat/ETL workhorse (120b) only as a
  last resort — the request-preservation rule made explicit.
* **Intent routing** stays on the Jev/SR decision model (vLLM-SR); it
  is not part of the Gemini/Groq rotation, but it lives here so the
  pool owns the whole task surface uniformly.

Every chain is env-overridable (``LLM_CHAIN_CHAT_SYNTHESIS`` …, comma
separated) — swapping a model stays a deploy-time change, matching the
project's configuration philosophy. Chain entries must resolve to a
known provider (validated at startup); unknown ids fail fast.
"""

from __future__ import annotations

from typing import Any

from src.agent.llm.quotas import resolve_provider

GEMINI_LITE_PRIMARY = "gemini-3.5-flash-lite"
GEMINI_LITE_FALLBACK = "gemini-3.1-flash-lite"
GROQ_WORKHORSE = "openai/gpt-oss-120b"
GROQ_UTILITY_SMALL = "openai/gpt-oss-20b"
GROQ_UTILITY_ALT = "qwen/qwen3.8-27b"
GROQ_GUARD_LARGE = "meta-llama/llama-prompt-guard-2-86m"
GROQ_GUARD_SMALL = "meta-llama/llama-prompt-guard-2-22m"
GROQ_SAFEGUARD = "openai/gpt-oss-safeguard-20b"
GEMINI_FLAGSHIPS = (
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3-flash",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
)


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


TASK_PROFILES: dict[str, TaskProfile] = {
    p.name: p
    for p in (
        TaskProfile(
            "chat_synthesis",
            "Conversational answer synthesis (agent Layer 4).",
            (
                GEMINI_LITE_PRIMARY,
                GEMINI_LITE_FALLBACK,
                GROQ_WORKHORSE,
                GROQ_UTILITY_ALT,
            ),
        ),
        TaskProfile(
            "deep_synthesis",
            "Rare, high-value long-form output (market reports, deep "
            "analysis): flagship models first, chat chain as the floor.",
            GEMINI_FLAGSHIPS
            + (
                GEMINI_LITE_PRIMARY,
                GEMINI_LITE_FALLBACK,
                GROQ_WORKHORSE,
                GROQ_UTILITY_ALT,
            ),
        ),
        TaskProfile(
            "etl_extraction",
            "Batched structured extraction over broker descriptions "
            "(ETL Stage 4 / extractor).",
            (GROQ_WORKHORSE, GROQ_UTILITY_SMALL, GROQ_UTILITY_ALT),
        ),
        TaskProfile(
            "guardrail",
            "Prompt-injection classification (agent guardrails).",
            (GROQ_GUARD_LARGE, GROQ_GUARD_SMALL),
        ),
        TaskProfile(
            "moderation",
            "Content moderation / safety classification.",
            (GROQ_SAFEGUARD, GROQ_GUARD_LARGE, GROQ_GUARD_SMALL),
        ),
        TaskProfile(
            "utility_json",
            "Small structured side-tasks (titles, JSON repair, labels) — "
            "spends otherwise-idle budgets first.",
            (GROQ_UTILITY_SMALL, GROQ_UTILITY_ALT, GROQ_WORKHORSE),
        ),
        TaskProfile(
            "intent_routing",
            "Jev intent classification (single SR decision model).",
            ("vllm-sr/d3-ultra",),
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

    ``intent_routing`` resolves to the configured SR router model. An
    unknown task name is a programming error and raises ``ValueError``
    immediately (callers pass literals; there is no user input here).
    """
    profile = TASK_PROFILES.get(task)
    if profile is None:
        valid = ", ".join(sorted(TASK_PROFILES))
        raise ValueError(f"Unknown task profile {task!r}; valid: {valid}")

    if task == "intent_routing":
        chain = [str(getattr(settings, "sr_router_model") or "vllm-sr/d3-ultra")]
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
    # de-duplicate while preserving failover order
    return list(dict.fromkeys(chain))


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
    "TASK_PROFILES",
    "TaskProfile",
    "profiles_snapshot",
    "resolve_chain",
]
