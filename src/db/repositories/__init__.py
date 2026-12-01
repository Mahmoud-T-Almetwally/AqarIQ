"""Repository layer — sessions, caching and error mapping (§7).

The repositories own everything the query builders deliberately don't:

* **Execution.** Builders return ``Select`` objects; repositories run
  them inside the session discipline (``db/session.py``) and map every
  driver error to the exception hierarchy (:class:`DatabaseError`) so
  the API layer never sees a raw asyncpg/SQLAlchemy exception.
* **Caching.** Read-heavy endpoints (search, facets, map, location tree)
  check Upstash first and write back on miss — with the degradation
  policy from §1: a Redis outage is a warning and a slower request,
  never a 503. Cache keys derive from the normalized filter set
  (:meth:`PropertySearchFilters.cache_key`), so two semantically equal
  requests share one entry. The TTL is short (minutes) because the
  dataset is a static snapshot — long TTLs would only matter after a
  re-seed, which busts the cache by versioning it.
* **Shaping.** Rows are shaped into the API schemas here — the routers
  stay declarative request/response glue with no ORM imports.

``PropertiesRepository`` is the workhorse; ``LocationsRepository`` and
``MarketStatsRepository`` follow the same pattern for their aggregates.
"""

from src.db.repositories.chat import ChatRepository
from src.db.repositories.locations import LocationsRepository
from src.db.repositories.market_stats import MarketStatsRepository
from src.db.repositories.properties import PropertiesRepository

__all__ = [
    "ChatRepository",
    "LocationsRepository",
    "MarketStatsRepository",
    "PropertiesRepository",
]
