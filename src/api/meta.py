"""Meta router — the frontend bootstrap (one request, every dropdown).

``GET /meta`` ships the vocabularies the UI needs to render filter
controls without hardcoding them: canonical property types, finishing
levels, completion statuses, payment schemes, platforms, the amenity
key vocabulary, price bands, and platform coverage counts. The response
is fully cached (it changes only on re-seed).
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from src.api.deps import PropertiesRepoDep, SettingsDep
from src.api.schemas import MetaResponse, PlatformCount
from src.db.search import (
    COMPLETION_STATUSES,
    FINISHINGS,
    MAX_MULTI_VALUES,
    PAYMENT_SCHEMES,
    PLATFORMS,
    PRICE_BANDS,
    PROPERTY_TYPES,
    SortField,
)
from src.etl.vocab import AMENITY_MAP

router = APIRouter(prefix="/meta", tags=["meta"])

# Maximum page size the API will serve (search.limit's upper bound).
MAX_PAGE_SIZE = 100


def amenity_vocabulary() -> list[str]:
    """The canonical amenity keys (values of the ETL map, minus the
    compound-noise entries the pipeline drops)."""
    return sorted({value for value in AMENITY_MAP.values() if value is not None})


@router.get("", response_model=MetaResponse)
async def meta(
    repo: PropertiesRepoDep,
    settings: SettingsDep,
) -> MetaResponse:
    """Vocabularies, price bands, and platform coverage."""
    platforms = [
        PlatformCount.model_validate(row) for row in await repo.platform_counts()
    ]
    price_bands: list[dict[str, Any]] = []
    for low, high, label in PRICE_BANDS:
        price_bands.append(
            {
                "id": label,
                "min_egp": float(low),
                "max_egp": None if high is None else float(high),
            }
        )
    return MetaResponse(
        api_version=settings.app_version,
        vocabularies={
            "property_type": sorted(PROPERTY_TYPES),
            "finishing": sorted(FINISHINGS),
            "completion_status": sorted(COMPLETION_STATUSES),
            "payment_scheme": sorted(PAYMENT_SCHEMES),
            "platform": sorted(PLATFORMS),
            "amenities": amenity_vocabulary(),
            "sort": [field.value for field in SortField],
        },
        price_bands=price_bands,
        platforms=platforms,
        limits={
            "max_limit": MAX_PAGE_SIZE,
            "max_multi_values": MAX_MULTI_VALUES,
            "max_query_length": 300,
        },
    )


__all__ = ["router", "MAX_PAGE_SIZE", "amenity_vocabulary"]
