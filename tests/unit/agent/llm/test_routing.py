"""Tests for task tiering (src/agent/llm/routing.py)."""

from __future__ import annotations

import pytest

from src.agent.llm.routing import TASK_PROFILES, profiles_snapshot, resolve_chain

CHAT_DEFAULT = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
]
FLAGSHIP_CHAIN = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3-flash",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]


class TestDefaultChains:
    def test_chat_synthesis_default(self, make_settings):
        assert resolve_chain("chat_synthesis", make_settings()) == CHAT_DEFAULT

    def test_deep_synthesis_is_flagships_then_chat_floor(self, make_settings):
        chain = resolve_chain("deep_synthesis", make_settings())
        assert chain == FLAGSHIP_CHAIN + CHAT_DEFAULT

    def test_etl_extraction_is_groq_only(self, make_settings):
        assert resolve_chain("etl_extraction", make_settings()) == [
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "qwen/qwen3.8-27b",
        ]

    def test_guardrail_uses_prompt_guard_pair(self, make_settings):
        assert resolve_chain("guardrail", make_settings()) == [
            "meta-llama/llama-prompt-guard-2-86m",
            "meta-llama/llama-prompt-guard-2-22m",
        ]

    def test_moderation_safeguard_first(self, make_settings):
        chain = resolve_chain("moderation", make_settings())
        assert chain[0] == "openai/gpt-oss-safeguard-20b"
        assert chain[1:] == resolve_chain("guardrail", make_settings())

    def test_utility_json_spends_idle_budgets_first(self, make_settings):
        assert resolve_chain("utility_json", make_settings()) == [
            "openai/gpt-oss-20b",
            "qwen/qwen3.8-27b",
            "openai/gpt-oss-120b",
        ]

    def test_intent_routing_uses_configured_sr_model(self, make_settings):
        assert resolve_chain("intent_routing", make_settings()) == [
            "vllm-sr/d3-turbo"
        ]
        custom = make_settings(sr_router_model="vllm-sr/d3-ultra")
        assert resolve_chain("intent_routing", custom) == ["vllm-sr/d3-ultra"]

    def test_every_default_model_resolves_to_a_provider(self, make_settings):
        for profile in TASK_PROFILES.values():
            chain = resolve_chain(profile.name, make_settings())
            assert chain, profile.name


class TestOverrides:
    def test_env_chain_overrides_default(self, make_settings):
        settings = make_settings(
            llm_chain_chat_synthesis=["gemini-2.5-flash", "openai/gpt-oss-20b"]
        )
        assert resolve_chain("chat_synthesis", settings) == [
            "gemini-2.5-flash",
            "openai/gpt-oss-20b",
        ]

    def test_env_chain_is_comma_split_and_stripped(self):
        from src.core.config import Settings

        settings = Settings(
            _env_file=None,
            llm_chain_guardrail=" meta-llama/llama-prompt-guard-2-22m ,,  ",
        )
        assert resolve_chain("guardrail", settings) == [
            "meta-llama/llama-prompt-guard-2-22m"
        ]

    def test_unresolvable_model_rejected(self, make_settings):
        settings = make_settings(llm_chain_chat_synthesis=["mystery-model"])
        with pytest.raises(ValueError, match="unresolvable"):
            resolve_chain("chat_synthesis", settings)

    def test_duplicates_removed_preserving_order(self, make_settings):
        settings = make_settings(
            llm_chain_etl_extraction=[
                "openai/gpt-oss-120b",
                "openai/gpt-oss-20b",
                "openai/gpt-oss-120b",
            ]
        )
        assert resolve_chain("etl_extraction", settings) == [
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
        ]


class TestProfiles:
    def test_unknown_task_raises_with_valid_names(self, make_settings):
        with pytest.raises(ValueError, match="chat_synthesis"):
            resolve_chain("no_such_task", make_settings())

    def test_snapshot_includes_effective_chains(self, make_settings):
        settings = make_settings(
            llm_chain_chat_synthesis=["gemini-2.5-flash"]
        )
        snapshot = profiles_snapshot(settings)
        by_name = {profile["name"]: profile for profile in snapshot}
        assert set(by_name) == set(TASK_PROFILES)
        assert by_name["chat_synthesis"]["chain"] == ["gemini-2.5-flash"]
        assert by_name["utility_json"]["chain"] == resolve_chain(
            "utility_json", settings
        )
        assert "description" in by_name["guardrail"]
