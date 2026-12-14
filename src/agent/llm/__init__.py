"""LLM plumbing for the agent layer: quotas, keys, telemetry, routing, pool.

Modules
-------
* :mod:`quotas`    — the static free-tier quota catalog (per model, per key)
* :mod:`keys`      — multi-account key rings with quota-aware rotation
* :mod:`telemetry` — per-model / per-user / per-device / per-tool usage
  tracking, exposed to the dashboard API
* :mod:`routing`   — task assignment: model groups + failover chains
  (which models serve which task, in what order)
* :mod:`sr`        — the vLLM-SR decision client (System One protocol:
  typed choice / noul / score questions)
* :mod:`pool`      — the failover pool: generative chat calls and
  decision calls, with cross-model failover
"""

from src.agent.llm.keys import APIKey, KeyLease, KeyRing, KeyRingSet
from src.agent.llm.pool import LLMPool, LLMStack, make_llm_stack
from src.agent.llm.quotas import ModelQuota, quota_for, resolve_provider
from src.agent.llm.routing import TASK_PROFILES, TaskProfile, resolve_chain
from src.agent.llm.sr import (
    DecisionAnswer,
    DecisionResponse,
    SystemOneClient,
)
from src.agent.llm.telemetry import (
    CallContext,
    RedisUsageStore,
    UsageEvent,
    UsageTracker,
)

__all__ = [
    # keys / rotation
    "APIKey",
    "KeyLease",
    "KeyRing",
    "KeyRingSet",
    # quotas
    "ModelQuota",
    "quota_for",
    "resolve_provider",
    # routing / tiering
    "TASK_PROFILES",
    "TaskProfile",
    "resolve_chain",
    # SR decision system (System One)
    "DecisionAnswer",
    "DecisionResponse",
    "SystemOneClient",
    # telemetry
    "CallContext",
    "RedisUsageStore",
    "UsageEvent",
    "UsageTracker",
    # pool
    "LLMPool",
    "LLMStack",
    "make_llm_stack",
]
