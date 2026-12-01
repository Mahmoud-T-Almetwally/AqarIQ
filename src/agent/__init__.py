"""Agent package — the LLM orchestration layer (Project-Description §4).

This package owns everything *above* the thin provider clients in
``src/services/``: model tiering (which model serves which task), key
rotation across free-tier accounts, usage telemetry, and the failover
pool. It is the groundwork for the LangGraph agent that arrives with
Phase 3 of the roadmap.
"""
