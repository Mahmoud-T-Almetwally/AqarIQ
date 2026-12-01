"""Usage telemetry API — the dashboard's data source (Agent-LLM.md).

Mounted under the shared-secret internal router (same auth as the
GitHub-Actions endpoints: ``Authorization: Bearer <secret>`` or
``X-Internal-Secret``), because usage data is operational, not public:
it names models, key aliases and per-user volumes. A later admin
dashboard can sit behind its own auth and consume these endpoints
server-side; the secret never reaches the browser.

All reads are served from the in-process :class:`UsageTracker` and the
key rings' snapshots — no Redis, no Neon, no provider calls — so the
dashboard can poll aggressively inside the free-tier budgets. Redis is
consulted only to report when the daily counters were last persisted
(and, on boot, to restore them — see the lifespan wiring).

Every endpoint accepts ``window`` (``minute`` | ``hour`` | ``day``,
default ``hour``). When telemetry is disabled or the stack was never
built, endpoints answer ``{"status": "disabled", ...}`` with 200 rather
than erroring: an empty dashboard is a valid state, not a failure.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query, Request

from src.agent.llm.quotas import catalog_snapshot
from src.agent.llm.routing import profiles_snapshot
from src.api.deps import InternalAuthDep
from src.core.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/usage", tags=["internal-usage"], include_in_schema=False)

WindowParam = Annotated[
    Literal["minute", "hour", "day"],
    Query(description="Fixed aggregation window (UTC)."),
]


def _tracker_of(request: Request) -> Any:
    return getattr(request.app.state, "llm_tracker", None)


def _rings_of(request: Request) -> Any:
    return getattr(request.app.state, "llm_rings", None)


@router.get("")
async def usage_summary(
    request: Request,
    _: InternalAuthDep,
    window: WindowParam = "hour",
) -> dict[str, Any]:
    """Everything the dashboard's overview pane needs, in one payload."""
    tracker = _tracker_of(request)
    if tracker is None:
        return {"status": "disabled", "reason": "llm_telemetry_not_configured"}
    rings = _rings_of(request)
    return {
        "status": "ok",
        **tracker.usage_summary(window),
        "key_rings": rings.snapshot() if rings is not None else [],
    }


@router.get("/catalog")
async def usage_catalog(_: InternalAuthDep) -> dict[str, Any]:
    """Static quota tables + effective task chains (for limits cards)."""
    # No state needed beyond settings; deliberately cheap and stable.
    return {"status": "ok", "catalog": catalog_snapshot()}


@router.get("/profiles")
async def usage_profiles(request: Request, _: InternalAuthDep) -> dict[str, Any]:
    """Task tiering: profiles and their effective (env-resolved) chains."""
    settings = request.app.state.settings
    return {"status": "ok", "profiles": profiles_snapshot(settings)}


@router.get("/keys")
async def usage_keys(request: Request, _: InternalAuthDep) -> dict[str, Any]:
    """Per-key health: cooldowns, per-model utilization vs catalog limits."""
    rings = _rings_of(request)
    if rings is None:
        return {"status": "disabled", "reason": "llm_telemetry_not_configured"}
    return {"status": "ok", "key_rings": rings.snapshot()}


@router.get("/models")
async def usage_models(
    request: Request,
    _: InternalAuthDep,
    window: WindowParam = "hour",
) -> dict[str, Any]:
    """Usage by model, joined with catalog limits where known."""
    tracker = _tracker_of(request)
    if tracker is None:
        return {"status": "disabled", "reason": "llm_telemetry_not_configured"}
    from src.agent.llm.quotas import quota_for

    models = []
    for row in tracker.dimension_summary("model", window)["rows"]:
        quota = quota_for(row["value"])
        models.append(
            {
                **row,
                "provider": quota.provider if quota else None,
                "limits": quota.limits() if quota else None,
            }
        )
    return {"status": "ok", "window": window, "models": models}


@router.get("/dimensions/{dimension}")
async def usage_dimension(
    request: Request,
    dimension: str,
    _: InternalAuthDep,
    window: WindowParam = "hour",
) -> dict[str, Any]:
    """One dimension's rollup: model, provider, key, status, task, tool,
    user, device or session."""
    tracker = _tracker_of(request)
    if tracker is None:
        return {"status": "disabled", "reason": "llm_telemetry_not_configured"}
    try:
        return {"status": "ok", **tracker.dimension_summary(dimension, window)}
    except ValueError as error:
        from fastapi import HTTPException

        raise HTTPException(status_code=404, detail=str(error)) from error


@router.get("/events")
async def usage_events(
    request: Request,
    _: InternalAuthDep,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> dict[str, Any]:
    """Recent logical-call events (newest first, bounded ring)."""
    tracker = _tracker_of(request)
    if tracker is None:
        return {"status": "disabled", "reason": "llm_telemetry_not_configured"}
    return {"status": "ok", "events": tracker.recent_events(limit)}


__all__ = ["router"]
