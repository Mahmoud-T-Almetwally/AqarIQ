"""Tool layer foundation — the context every agent tool runs with.

Tools never touch FastAPI or app.state: they receive a
:class:`ToolContext` carrying exactly what a tool call needs — a DB
session factory (tools open their own short sessions; the request's
session belongs to the request), the LLM pool, the caches, and the
telemetry labels. That keeps the tools unit-testable with fakes and
keeps the dependency direction one-way (api → graph → tools → db).

The registry pattern (:data:`TOOL_REGISTRY`) maps the intent layer's
tool names to callables; the graph looks tools up by name, never by
import — adding a tool is adding a registry row, not editing the graph.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable
from collections.abc import Mapping

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.agent.llm.pool import LLMPool
from src.agent.state import AgentState
from src.services.redis_client import RedisClient


@dataclass
class ToolContext:
    """Everything one tool execution may need.

    ``session_factory`` opens short, per-tool sessions: a tool's queries
    are independent of the enclosing request transaction, and a slow
    chart aggregation never pins the API's own session. ``settings`` is
    carried explicitly (not imported from the lru_cache) so tests can
    construct contexts with their own Settings.
    """

    session_factory: async_sessionmaker[AsyncSession] | None
    settings: Any
    pool: LLMPool | None = None
    redis: RedisClient | None = None
    cache_version: str = "v1"
    # Telemetry attribution labels (opaque, from core/security.py).
    session_id: str | None = None
    user_id: str | None = None
    device_id: str | None = None
    # Scratch the tool may pass to siblings within one turn (e.g. the
    # db_search result the chart tool aggregates over).
    shared: dict[str, Any] = field(default_factory=dict)


# Tool execution contract: (context, state, arguments) → result dict.
# The result is plain JSON data — the graph wraps it into envelope
# blocks; tools never build SSE frames.
ToolCallable = Callable[
    [ToolContext, AgentState, Mapping[str, Any]],
    Awaitable[dict[str, Any]],
]


class ToolError(Exception):
    """A tool-level failure that should fail the *message*, not the chat.

    Raised for argument problems a retry would not fix (unknown
    location, nonsense ranges). The graph catches it, emits a helpful
    text block, and keeps the session alive.
    """

    def __init__(self, message: str, *, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.details = details or {}


# The registry itself is populated by each tool module's registration.
TOOL_REGISTRY: dict[str, ToolCallable] = {}


def register_tool(name: str) -> Callable[[ToolCallable], ToolCallable]:
    """Decorator: put a tool in :data:`TOOL_REGISTRY` under ``name``."""

    def decorator(func: ToolCallable) -> ToolCallable:
        TOOL_REGISTRY[name] = func
        return func

    return decorator


async def run_tool(
    name: str,
    context: ToolContext,
    state: AgentState,
    arguments: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one registered tool with uniform error wrapping.

    Unknown tools and :class:`ToolError` raise ``ValueError`` /
    ``ToolError`` for the graph to translate into conversational blocks;
    infrastructure errors (DatabaseError, LLMError) propagate — the
    graph's error handling turns those into the SSE error event.
    """
    tool = TOOL_REGISTRY.get(name)
    if tool is None:
        raise ValueError(f"Unknown tool {name!r}")
    return await tool(context, state, arguments or {})


__all__ = [
    "ToolCallable",
    "ToolContext",
    "ToolError",
    "TOOL_REGISTRY",
    "register_tool",
    "run_tool",
]
