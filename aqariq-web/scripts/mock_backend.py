#!/usr/bin/env python3
"""
AqarIQ — mock backend (stdlib-only).

Serves the full API surface the web frontend consumes — read endpoints,
locations, market stats, meta — plus the SSE chat protocol with a small
scripted agent, so the UI can be developed and demoed with **no database,
no LLM keys, no Redis**. Wire shapes mirror `src/api/schemas.py`,
`src/agent/blocks.py` and `aqariq-web/src/types/api.ts` verbatim:
money is an exact string, maps are GeoJSON FeatureCollections, chat
answers arrive as SSE frames ending in the authoritative `done` envelope.

Usage:
    python3 scripts/mock_backend.py            # → http://127.0.0.1:8000
    python3 scripts/mock_backend.py --port 8001
    python3 scripts/mock_backend.py --images ~/pictures
                                                # serve real photos instead
                                                # of generated SVG placeholders

The --images directory may hold .jpg/.png/.webp files; each listing picks
one deterministically. Without it, every card gets a themed SVG placeholder
served from /api/v1/mock/img/<seed>.svg — zero network dependencies either way.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

# ---------------------------------------------------------------------------
# A tiny, plausible dataset (values modelled on the Nov-2026 snapshot:
# ~12.8k listings / ~11.2k properties across New Cairo, Sheikh Zayed, …)
# ---------------------------------------------------------------------------

GOVS = ["Cairo", "Giza"]

# city, governorate, [(compound, lat, lng, has_boundary)]
AREAS: list[tuple[str, str, list[tuple[str, float, float, bool]]]] = [
    ("New Cairo", "Cairo", [
        ("Mountain View iCity", 30.0219, 31.4936, True),
        ("Palm Hills New Cairo", 30.0130, 31.4743, True),
        ("Madinaty", 30.0360, 31.5550, True),
        ("River Walk", 30.0265, 31.4822, True),
        ("Zed East", 29.9982, 31.4604, True),
        ("Taj City", 30.0065, 31.4550, True),
        ("The Estates", 30.0299, 31.5005, False),
    ]),
    ("Sheikh Zayed", "Giza", [
        ("Zed West", 30.0413, 30.9770, True),
        ("Cyan Sheikh Zayed", 30.0492, 30.9577, False),
        ("Palm Hills October", 29.9849, 30.9410, False),
    ]),
    ("6th of October", "Giza", [
        ("Mountain View October", 29.9625, 30.9092, False),
        ("Allegria", 29.9651, 30.9247, True),
    ]),
    ("Mostakbal City", "Cairo", [
        ("The Estates Mostakbal City", 30.0437, 31.6071, False),
        ("Taj Sultan", 30.0332, 31.5762, False),
    ]),
    ("North Coast", "Matrouh", [
        ("Marassi", 31.1156, 29.0806, True),
        ("Hacienda West", 31.0827, 29.0667, False),
    ]),
]

DEVELOPERS = [
    "Palm Hills Developments", "Mountain View", "Tatweer Misr",
    "ORA Developers", "Hassan Allam Properties", "Dorra Group",
    "Landscape Egypt", "Al Ahly Sabbour",
]

PROPERTY_TYPES = [
    "apartment", "villa", "townhouse", "twinhouse", "duplex", "penthouse",
    "chalet", "studio",
]

FINISHINGS = [
    "fully_finished", "semi_finished", "core_shell", "not_finished",
    "fully_finished_furnished", "flexi_finish", "white_box",
]

COMPLETION = ["ready", "under_construction", "off_plan", "handover_soon"]

AMENITIES = [
    "shared_pool", "gym", "landscape", "security", "kids_area",
    "clubhouse", "walkways", "commercial", "smart_home", "underground_parking",
]

TYPE_PRICE_BAND = {  # total EGP (lo, hi) and base EGP/m²
    "apartment": (4_500_000, 14_000_000, 52_000),
    "villa": (22_000_000, 65_000_000, 78_000),
    "townhouse": (12_000_000, 28_000_000, 65_000),
    "twinhouse": (14_000_000, 30_000_000, 63_000),
    "duplex": (9_000_000, 20_000_000, 58_000),
    "penthouse": (11_000_000, 26_000_000, 60_000),
    "chalet": (5_500_000, 16_000_000, 70_000),
    "studio": (2_600_000, 5_500_000, 48_000),
}

CITY_MULTIPLIER = {
    "New Cairo": 1.10, "Sheikh Zayed": 1.05, "6th of October": 0.92,
    "Mostakbal City": 0.95, "North Coast": 1.0,
}


@dataclass
class Listing:
    platform: str
    source_url: str
    broker_name: str
    agent_name: str | None
    listed_date: str
    title_raw: str
    price_egp: int
    down_payment_egp: int | None
    installment_years: int | None
    monthly_payment_egp: int | None
    payment_scheme: str
    payment_frequency: str | None


@dataclass
class Property:
    id: int
    property_type: str
    title: str
    size_m2: int
    plot_size_m2: int | None
    bedrooms: int | None
    bathrooms: int | None
    finishing: str | None
    furnished: bool | None
    delivery_year: int | None
    completion_status: str | None
    resale: bool | None
    developer_name: str
    price_egp: int
    location: dict
    amenities: list
    description: str
    listings: list = field(default_factory=list)


def _location_ref(loc_id: int, gov: str, city: str, compound: str) -> dict:
    return {
        "id": loc_id,
        "governorate": gov,
        "city": city,
        "compound": compound,
        "name_normalized": f"{compound} — {city}".lower().replace(" ", "-"),
    }


def build_dataset() -> list[Property]:
    """Deterministic on the fixed seed; ~1 listing per property keeps it small."""
    rng = random.Random(42)
    props: list[Property] = []
    loc_id = 1
    for city, gov, compounds in AREAS:
        for compound, lat, lng, _bd in compounds:
            loc = _location_ref(loc_id, gov, city, compound)
            loc_id += 1
            n = rng.randint(3, 6)
            for _ in range(n):
                ptype = rng.choices(
                    PROPERTY_TYPES, weights=[30, 12, 14, 10, 8, 6, 12, 8]
                )[0]
                band = {
                    "apartment": (110, 230), "villa": (280, 480),
                    "townhouse": (210, 290), "twinhouse": (240, 330),
                    "duplex": (170, 260), "penthouse": (150, 240),
                    "chalet": (90, 160), "studio": (45, 75)}[ptype]
                size = int(rng.uniform(band[0], band[1]) // 5 * 5)
                ppm = int(
                    TYPE_PRICE_BAND[ptype][2] * CITY_MULTIPLIER[city]
                    * rng.uniform(0.88, 1.18)
                )
                price = int(size * ppm / 100_000) * 100_000
                scheme = rng.choices(
                    ["cash", "installments", "cash_or_installments"],
                    weights=[35, 45, 20],
                )[0]
                dp = years = monthly = None
                if scheme != "cash":
                    dp = int(price * rng.uniform(0.05, 0.20) / 50_000) * 50_000
                    years = rng.choice([4, 6, 7, 8, 10])
                    monthly = int((price - dp) / (years * 12) / 1000) * 1000
                resale = rng.random() < 0.35
                platform = "nawy" if rng.random() < 0.4 else "property_finder"
                broker = rng.choice([
                    "Dr. Ahmed Fathy", "Re/Max Elite Cairo", "Coldwell Banker Egypt",
                    "RE/MAX New Cairo", "Eng. Mona Adel", "Aqar Brokerage",
                ])
                prop = Property(
                    id=len(props) + 1,
                    property_type=ptype,
                    title=f"{rng.choice(['Stunning', 'Prime', 'Exclusive', ' Elegant '])} "
                          f"{size}m² {ptype.replace('_', ' ').title()} in {compound}",
                    size_m2=size,
                    plot_size_m2=size + rng.randint(60, 180) if ptype in
                        ("villa", "townhouse", "twinhouse") else None,
                    bedrooms=rng.randint(1, 5) if ptype != "studio" else None,
                    bathrooms=rng.randint(1, 4),
                    finishing=rng.choice(FINISHINGS[:4]),
                    furnished=rng.choice([True, False, None]),
                    delivery_year=rng.randint(2026, 2029),
                    completion_status=rng.choice(COMPLETION),
                    resale=resale,
                    developer_name=rng.choice(DEVELOPERS),
                    price_egp=price,
                    location=loc,
                    amenities=rng.sample(AMENITIES, rng.randint(3, 7)),
                    description=(
                        f"{compound} — {rng.choice(['prime-location', 'lagoon-front', 'garden-facing'])} "
                        f"{ptype.replace('_', ' ')} finished to a high standard. Flexible "
                        f"payment plan over {years or 8} years with only "
                        f"{dp or int(price*0.1):,} EGP down payment."
                    ),
                    listings=[
                        Listing(
                            platform=platform,
                            source_url=f"https://www.{platform}.eg/listing/{uuid.UUID(int=rng.getrandbits(128)).hex[:10]}",
                            broker_name=broker,
                            agent_name=rng.choice(["Karim S.", "Nada H.", "Mostafa A.", None]),
                            listed_date=rng.choice([
                                "2026-10-04", "2026-10-19", "2026-11-02", "2026-11-15",
                            ]),
                            title_raw=f"{ptype.title()} for sale in {compound} — {size} SQM",
                            price_egp=price,
                            down_payment_egp=dp,
                            installment_years=years,
                            monthly_payment_egp=monthly,
                            payment_scheme=scheme,
                            payment_frequency="quarterly" if scheme != "cash" else None,
                        )
                    ],
                )
                # keep the search attributes the facets need
                prop.lat = lat + rng.uniform(-0.008, 0.008)   # type: ignore[attr-defined]
                prop.lng = lng + rng.uniform(-0.008, 0.008)   # type: ignore[attr-defined]
                props.append(prop)
    return props


PROPS = build_dataset()
PLAT_SPLIT = ("nawy", int(len(PROPS) * 0.37)), ("property_finder", int(len(PROPS) * 0.63))


# ---------------------------------------------------------------------------
# Chat scripting — keyword-routed turns that exercise every block type.
# ---------------------------------------------------------------------------

def _money(v: int) -> str:
    return str(v)


def _summary_block(p: Property) -> dict:
    return {
        "id": p.id, "property_type": p.property_type, "title": p.title,
        "size_m2": _money(p.size_m2), "bedrooms": p.bedrooms,
        "bathrooms": p.bathrooms, "price_egp": _money(p.price_egp),
        "price_per_m2": _money(int(p.price_egp / p.size_m2)),
        "image_urls": [f"/api/v1/mock/img/{p.id}.svg"], "amenities": p.amenities[:4],
        "compound": p.location["compound"], "city": p.location["city"],
        "governorate": p.location["governorate"], "listing_count": len(p.listings),
        "href": None,
    }


def _properties_blocks(items: list[Property], total: int, lead: str) -> list[dict]:
    return [
        {"type": "text", "md": lead},
        {
            "type": "properties", "title": f"{total} matching properties",
            "items": [_summary_block(p) for p in items], "total": total,
            "query": {"cities": ["new_cairo"], "limit": 6},
        },
    ]


def _chart(title: str, ctype: str, labels: list[str], dataset_label: str,
           data: list[int], unit: str = "EGP/m²") -> dict:
    return {
        "type": "chart", "lib": "chartjs", "title": title,
        "config": {
            "type": ctype,
            "data": {
                "labels": labels,
                "datasets": [{
                    "label": dataset_label,
                    "data": data,
                    "borderWidth": 2,
                    "tension": 0.35,
                    "fill": ctype == "line",
                    "backgroundColor":
                        "rgba(13,148,136,0.25)" if ctype == "line"
                        else "rgba(13,148,136,0.7)",
                    "borderColor": "rgb(13,148,136)" if ctype == "line" else None,
                }],
            },
            "options": {
                "responsive": True, "maintainAspectRatio": False,
                "plugins": {"legend": {"display": True}},
                "scales": {"y": {"title": {"display": True, "text": unit}}},
            },
        },
    }


MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov"]

REPORT_MD = """# New Cairo — Residential Market Report

*Snapshot: November 2026 · Source: AqarIQ cross-portal dataset*

## Executive summary

New Cairo remains Egypt's most liquid new-city market: **3,406 active listings**
across 7 tracked compounds, with apartments averaging **65,400 EGP/m²** —
up 12.4% year-on-year. Villa supply stays thin and commands **78,900 EGP/m²**
on average, led by Mountain View iCity and The Estates.

```chart
{"title":"Avg EGP/m² by compound — apartments (Nov 2026)","config":{"type":"bar","data":{"labels":["iCity","Palm Hills","River Walk","Zed East","Taj City","Madinaty"],"datasets":[{"label":"EGP/m²","data":[71500,68800,64200,63500,58900,57400],"backgroundColor":"rgba(13,148,136,0.7)"}]},"options":{"plugins":{"legend":{"display":false}}}}}
```

## What this means for buyers

- **Apartments under 8M EGP** are concentrated in Taj City and Madinaty —
  61% of matches sit in those two compounds alone.
- **Installment plans** now dominate: 68% of active listings offer 6–10-year
  plans with ≤10% down payments, up from 54% a year ago.
- **Ready-to-move** inventory is scarce (14% of listings); expect to trade
  price for delivery time in 2027.

## Risks

Resale spreads are widening: asking prices for handover-ready units run
9–18% above comparable off-plan units per m². Verify the "over price"
الباقي فوق against the developer's original price list before you commit.
"""


def script_turn(message: str) -> tuple[list[dict], list[dict]]:
    """Return (tool_events, blocks) for a user message."""
    m = message.lower()
    has_ar = re.search(r"[\u0600-\u06ff]", message)

    def want(*words: str) -> bool:
        return any(w in m for w in words)

    # --- report flow -------------------------------------------------------
    if want("report", "تقرير"):
        if has_ar:
            return ([{"tool": "report_gen", "status": "ok", "ms": 1840}], [
                {"type": "text", "md": "أكتب لك تقرير سوق — محتاج منك توضيحات سريعة"},
                {"type": "report", "report_id": "1",
                 "title": "New Cairo — Residential Market Report",
                 "md": REPORT_MD, "pdf_url": None},
            ])
        return (
            [{"tool": "report_gen", "status": "ok", "ms": 2140}],
            [
                {
                    "type": "text",
                    "md": "I can put together a full market report. "
                          "Three quick questions first:",
                },
                {
                    "type": "survey", "id": "rq_1",
                    "prompt": "Market report — scope",
                    "questions": [
                        {"key": "location", "kind": "select", "label": "Which market?",
                         "options": ["New Cairo", "Sheikh Zayed", "North Coast",
                                     "Mostakbal City"], "min_value": None,
                         "max_value": None, "step": None, "unit": None,
                         "optional": False},
                        {"key": "property_type", "kind": "select",
                         "label": "Property type",
                         "options": ["apartment", "villa", "townhouse",
                                     "chalet"], "min_value": None,
                         "max_value": None, "step": None, "unit": None,
                         "optional": True},
                        {"key": "budget", "kind": "slider",
                         "label": "Budget ceiling", "options": [],
                         "min_value": 2_000_000, "max_value": 80_000_000,
                         "step": 1_000_000, "unit": "EGP", "optional": True},
                    ],
                },
            ],
        )

    # --- semantic / vague search ------------------------------------------
    if want("quiet", "newlywed", "view", "شبه"):
        items = [p for p in PROPS if p.location["city"] == "New Cairo"
                 and p.property_type in ("apartment", "duplex")][:5]
        return (
            [{"tool": "semantic_search", "status": "ok", "ms": 920},
             {"tool": "db_search", "status": "ok", "ms": 640}],
            _properties_blocks(
                items, 18,
                "Understood — something calm and green for a young couple. "
                "Hybrid semantic + full-text search found **18 properties** "
                "matching that feel; the closest five:",
            ),
        )

    # --- comparison chart --------------------------------------------------
    if want("compare", "which compound", "leaderboard", "versus", " vs "):
        return (
            [{"tool": "chart_gen", "status": "ok", "ms": 1080},
             {"tool": "chart_gen", "status": "ok", "ms": 990, "chart": 2}],
            [
                {"type": "text", "md": "Two views of the same question — "
                 "price levels, and where the volume actually is:"},
                _chart("Avg EGP/m² by compound — apartments", "bar",
                       ["iCity", "Palm Hills", "River Walk", "Zed East",
                        "Taj City", "Madinaty"],
                       "avg EGP/m²", [71_500, 68_800, 64_200, 63_500, 58_900, 57_400]),
                _chart("Active listings by compound", "bar",
                       ["iCity", "Palm Hills", "River Walk", "Zed East",
                        "Taj City", "Madinaty"],
                       "listings", [612, 540, 498, 451, 688, 617]),
            ],
        )

    # --- trend chart -------------------------------------------------------
    if want("trend", "over time", "per m²", "per m2", "متر"):
        return (
            [{"tool": "chart_gen", "status": "ok", "ms": 1210}],
            [
                {"type": "text", "md": "Here is the New Cairo apartment "
                 "price-per-m² trend since January — a steady climb of "
                 "**12.4% year-to-date**."},
                _chart("Avg EGP/m² — New Cairo apartments (2026)", "line",
                       MONTHS, "avg EGP/m²",
                       [58_200, 59_100, 60_400, 61_100, 62_000, 62_700,
                        63_400, 64_100, 64_600, 65_100, 65_400]),
            ],
        )

    # --- property search ---------------------------------------------------
    ptypes = {"apartment": "apartment", "villa": "villa",
              "townhouse": "townhouse", "twinhouse": "twinhouse",
              "chalet": "chalet", "duplex": "duplex", "studio": "studio",
              "شقة": "apartment", "فيلا": "villa", "شاليه": "chalet",
              "دوبلكس": "duplex", "استوديو": "studio"}
    ptype = next((t for k, t in ptypes.items() if k in message.lower()),
                 "apartment")
    items = [p for p in PROPS
             if p.location["city"] == "New Cairo"
             and p.property_type == ptype][:5]
    if not items:
        items = [p for p in PROPS
                 if p.location["city"] == "New Cairo"
                 and p.property_type == "apartment"][:5]
    label = ptype + "s"
    return (
        [{"tool": "db_search", "status": "ok", "ms": 780}],
        _properties_blocks(
            items, 23,
            f"Here's the New Cairo picture: **23 {label}** match a "
            "mid-range budget. Best value per m² first:",
        ),
    )


# ---------------------------------------------------------------------------
# Filterable read API over the dataset
# ---------------------------------------------------------------------------

def _apply_filters(props: list[Property], q: dict) -> list[Property]:
    def one(k: str) -> str | None:
        v = q.get(k)
        return v[0] if v else None

    def num(k: str) -> int | None:
        v = one(k)
        return int(v) if v and v.isdigit() else None

    out = []
    for p in props:
        if (pt := q.get("property_type")) and p.property_type not in pt:
            continue
        if (c := q.get("cities")) and p.location["city"].lower().replace(" ", "_") not in [
            x.lower().replace(" ", "_") for x in c
        ]:
            continue
        if (cp := q.get("compounds")) and not any(
            x.lower() in p.location["compound"].lower() for x in cp
        ):
            continue
        if (g := q.get("governorates")) and p.location["governorate"].lower() not in [
            x.lower() for x in g
        ]:
            continue
        if (v := num("bedrooms_min")) is not None and (p.bedrooms or 0) < v:
            continue
        if (v := num("bedrooms_max")) is not None and (p.bedrooms or 99) > v:
            continue
        if (v := num("price_min")) is not None and p.price_egp < v:
            continue
        if (v := num("price_max")) is not None and p.price_egp > v:
            continue
        if (v := num("size_min_m2")) is not None and p.size_m2 < v:
            continue
        if (v := num("size_max_m2")) is not None and p.size_m2 > v:
            continue
        if (v := q.get("amenities")) and not all(a in p.amenities for a in v):
            continue
        if (v := one("resale")) and p.resale is not None and (
            (v == "true") != p.resale
        ):
            continue
        out.append(p)
    return out


def _facet(vals: list[tuple[str, int]]) -> list[dict]:
    return [{"value": v, "count": c} for v, c in vals]


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------

IMAGES_DIR: Path | None = None
IMAGE_FILES: list[Path] = []


def _svg_placeholder(seed: int, label: str) -> bytes:
    hues = [(178, "teal"), (168, "lagoon"), (200, "sky"), (152, "green"),
            (22, "sand"), (268, "dusk")]
    h, name = hues[seed % len(hues)]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="640" height="420" viewBox="0 0 640 420">
  <defs>
    <linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="hsl({h},42%,26%)"/>
      <stop offset="100%" stop-color="hsl({h},36%,14%)"/>
    </linearGradient>
  </defs>
  <rect width="640" height="420" fill="url(#g)"/>
  <circle cx="540" cy="70" r="46" fill="hsl({h},60%,70%)" opacity="0.35"/>
  <rect x="70" y="230" width="110" height="140" rx="4" fill="hsl({h},30%,78%)" opacity="0.92"/>
  <rect x="200" y="170" width="120" height="200" rx="4" fill="hsl({h},30%,72%)" opacity="0.92"/>
  <rect x="330" y="210" width="90" height="160" rx="4" fill="hsl({h},30%,80%)" opacity="0.9"/>
  <rect x="445" y="250" width="105" height="120" rx="4" fill="hsl({h},30%,68%)" opacity="0.9"/>
  <rect x="330" y="150" width="30" height="30" fill="hsl({h},60%,88%)" opacity="0.85"/>
  <rect x="380" y="150" width="30" height="30" fill="hsl({h},60%,88%)" opacity="0.7"/>
  <path d="M0 376 Q160 340 320 366 T640 358 V420 H0 Z" fill="hsl({h},45%,22%)" opacity="0.9"/>
  <text x="32" y="66" font-family="system-ui,sans-serif" font-size="26" font-weight="700" fill="#f4fbf9">{label}</text>
  <text x="32" y="98" font-family="system-ui,sans-serif" font-size="16" fill="#bfe3da">AqarIQ · demo image</text>
</svg>""".encode()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    # -- helpers ------------------------------------------------------------
    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        pass  # quiet

    def _json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers",
                         "Content-Type, X-Device-ID, Accept")
        self.send_header("Access-Control-Allow-Methods",
                         "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(body)

    def _err(self, status: int, code: str, message: str) -> None:
        self._json({"error": {"code": code, "message": message,
                              "details": None, "request_id": None}}, status)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers",
                         "Content-Type, X-Device-ID, Accept")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        q = parse_qs(url.query)
        route = url.path.rstrip("/") or "/"

        if route == "/health":
            return self._json({"status": "ok"})
        if route.startswith("/api/v1/mock/img/"):
            return self._img(route)
        if route == "/api/v1/meta":
            return self._meta()
        if route == "/api/v1/locations/tree":
            return self._tree()
        if route == "/api/v1/locations/search":
            return self._loc_search(q)
        if route == "/api/v1/stats/market":
            return self._market()
        if route == "/api/v1/stats/market/summary":
            return self._market_summary()
        if route == "/api/v1/chat/sessions":
            return self._json({"sessions": CHAT["sessions"]})
        if route == "/api/v1/chat/quota":
            return self._quota()
        m = re.fullmatch(r"/api/v1/chat/sessions/([^/]+)/messages", route)
        if m:
            return self._messages(m.group(1))
        m = re.fullmatch(r"/api/v1/chat/reports/(\d+)/download", route)
        if m:
            return self._report_dl()
        m = re.fullmatch(r"/api/v1/properties/(\d+)", route)
        if m:
            return self._detail(int(m.group(1)))
        if route == "/api/v1/properties":
            return self._search(q)
        if route == "/api/v1/properties/map":
            return self._map(q)
        if route == "/api/v1/properties/facets":
            return self._facets(q)
        if route == "/api/v1/properties/price-stats":
            return self._price_stats(q)
        if route == "/api/v1/properties/developers":
            return self._developers(q)
        m = re.fullmatch(r"/api/v1/locations/(\d+)/boundary", route)
        if m:
            return self._boundary(int(m.group(1)))
        m = re.fullmatch(r"/api/v1/locations/(\d+)", route)
        if m:
            return self._location(int(m.group(1)))
        self._err(404, "not_found", f"No such route: {route}")

    # -- static-ish ---------------------------------------------------------
    def _img(self, route: str) -> None:
        seed_m = re.fullmatch(r"/api/v1/mock/img/(\d+)(?:-w\d+)?.svg", route)
        if IMAGES_DIR and IMAGE_FILES:
            f = IMAGE_FILES[int(seed_m.group(1)) % len(IMAGE_FILES)]
            body = f.read_bytes()
            ctype = {"jpg": "image/jpeg", "png": "image/png",
                     "webp": "image/webp"}.get(f.suffix.lstrip(".").lower(),
                                               "image/jpeg")
        else:
            idx = int(seed_m.group(1))
            label = (PROPS[idx - 1].location["compound"]
                     if idx <= len(PROPS) else "AqarIQ")
            body = _svg_placeholder(idx, label)
            ctype = "image/svg+xml"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "public, max-age=86400")
        self.end_headers()
        self.wfile.write(body)

    # -- meta & locations ---------------------------------------------------
    def _meta(self) -> None:
        self._json({
            "api_version": "1.0.0-mock",
            "vocabularies": {
                "property_type": sorted({p.property_type for p in PROPS}),
                "finishing": FINISHINGS,
                "completion_status": COMPLETION,
                "payment_scheme": ["cash", "installments", "cash_or_installments"],
                "platform": ["nawy", "property_finder"],
                "amenities": AMENITIES,
                "sort": ["relevance", "price_asc", "price_desc", "size_asc",
                         "size_desc", "newest", "delivery_asc", "delivery_desc",
                         "price_per_m2_asc", "price_per_m2_desc", "distance"],
            },
            "price_bands": [
                {"id": "lt_5m", "min_egp": 0, "max_egp": 5_000_000},
                {"id": "5m_10m", "min_egp": 5_000_000, "max_egp": 10_000_000},
                {"id": "10m_20m", "min_egp": 10_000_000, "max_egp": 20_000_000},
                {"id": "20m_40m", "min_egp": 20_000_000, "max_egp": 40_000_000},
                {"id": "gt_40m", "min_egp": 40_000_000, "max_egp": None},
            ],
            "platforms": [
                {"platform": "nawy", "listing_count": PLAT_SPLIT[0][1]},
                {"platform": "property_finder", "listing_count": PLAT_SPLIT[1][1]},
            ],
            "limits": {"max_limit": 100, "max_multi_values": 25,
                       "max_query_length": 200},
        })

    def _tree(self) -> None:
        govs = []
        for gov in GOVS:
            cities = []
            for city, g, compounds in AREAS:
                if g != gov:
                    continue
                cps = []
                for compound, _, _, has_bd in compounds:
                    count = sum(
                        1 for p in PROPS if p.location["compound"] == compound
                    )
                    cps.append({
                        "id": p_id_for_compound(compound),
                        "compound": compound,
                        "property_count": count * 61,
                        "has_boundary": has_bd,
                    })
                cities.append({
                    "city": city,
                    "name_normalized": city.lower().replace(" ", "_"),
                    "location_id": None,
                    "property_count": sum(c["property_count"] for c in cps),
                    "compounds": cps,
                })
            govs.append({
                "governorate": gov,
                "property_count": sum(c["property_count"] for c in cities),
                "cities": cities,
            })
        self._json({"governorates": govs,
                    "total_properties": sum(g["property_count"] for g in govs)})

    def _loc_search(self, q: dict) -> None:
        term = (q.get("q", [""])[0] or "").lower()
        hits = []
        for city, gov, compounds in AREAS:
            for compound, _, _, _bd in compounds:
                if term in compound.lower() or term in city.lower():
                    hits.append({
                        "id": p_id_for_compound(compound),
                        "governorate": gov, "city": city, "compound": compound,
                        "name_normalized": f"{compound} — {city}".lower(),
                        "match_type": "compound" if term in compound.lower()
                                      else "city",
                        "property_count": sum(
                            1 for p in PROPS
                            if p.location["compound"] == compound) * 61,
                        "score": 1.0 - 0.01 * len(hits),
                    })
        self._json(hits[:10])

    def _location(self, loc_id: int) -> None:
        for city, gov, compounds in AREAS:
            for i, (compound, lat, lng, _bd) in enumerate(compounds):
                if p_id_for_compound(compound) == loc_id:
                    return self._json({
                        "id": loc_id, "governorate": gov, "city": city,
                        "compound": compound,
                        "name_normalized": compound.lower(),
                        "centroid": {"lat": lat, "lng": lng},
                        "has_boundary": True,
                        "property_count": sum(
                            1 for p in PROPS
                            if p.location["compound"] == compound) * 61,
                    })
        self._err(404, "not_found", "no such location")

    def _boundary(self, loc_id: int) -> None:
        for city, gov, compounds in AREAS:
            for compound, lat, lng, has_bd in compounds:
                if p_id_for_compound(compound) == loc_id and has_bd:
                    ring = [[
                        [lng - d, lat + d2] for d, d2 in
                        [(0.012, 0.008), (0.012, -0.008), (-0.012, -0.008),
                         (-0.012, 0.008), (0.012, 0.008)]
                    ]][0]
                    return self._json({
                        "type": "Feature", "id": loc_id,
                        "geometry": {"type": "Polygon",
                                     "coordinates": [ring]},
                        "properties": {"compound": compound},
                    })
        self._err(404, "not_found", "no boundary")

    # -- properties ----------------------------------------------------------
    def _filtered(self, q: dict) -> list[Property]:
        return _apply_filters(PROPS, q)

    def _search(self, q: dict) -> None:
        props = self._filtered(q)
        limit = min(int(q.get("limit", ["12"])[0]), 100)
        offset = min(int(q.get("offset", ["0"])[0]), 100_000)
        page = props[offset:offset + limit]
        items = [self._summary_json(p) for p in page]
        self._json({"items": items, "pagination": {
            "total": len(props), "limit": limit, "offset": offset}})

    @staticmethod
    def _summary_json(p: Property) -> dict:
        return {
            "id": p.id, "property_type": p.property_type, "title": p.title,
            "size_m2": _money(p.size_m2), "plot_size_m2":
                _money(p.plot_size_m2) if p.plot_size_m2 else None,
            "bedrooms": p.bedrooms, "bathrooms": p.bathrooms,
            "finishing": p.finishing, "furnished": p.furnished,
            "delivery_year": p.delivery_year,
            "completion_status": p.completion_status, "resale": p.resale,
            "developer_name": p.developer_name, "price_egp": _money(p.price_egp),
            "price_per_m2": _money(int(p.price_egp / p.size_m2)),
            "image_urls": [f"/api/v1/mock/img/{p.id}.svg"], "amenities": p.amenities,
            "markers": [], "listing_count": len(p.listings),
            "location": p.location,
        }

    def _map(self, q: dict) -> None:
        props = self._filtered(q)
        limit = min(int(q.get("limit", ["100"])[0]), 100)
        offset = min(int(q.get("offset", ["0"])[0]), 100_000)
        page = props[offset:offset + limit]
        feats = [{
            "type": "Feature", "id": p.id,
            "geometry": {"type": "Point",
                         "coordinates": [round(p.lng, 5), round(p.lat, 5)]},
            "properties": {
                "id": p.id, "property_type": p.property_type,
                "bedrooms": p.bedrooms, "bathrooms": p.bathrooms,
                "size_m2": _money(p.size_m2), "price_egp": _money(p.price_egp),
                "compound": p.location["compound"], "city": p.location["city"],
                "governorate": p.location["governorate"],
            },
        } for p in page]
        nxt = offset + limit if offset + limit < len(props) else None
        self._json({
            "type": "FeatureCollection", "features": feats,
            "total": len(props), "limit": limit, "offset": offset,
            "next_offset": nxt,
        })

    def _facets(self, q: dict) -> None:
        props = self._filtered(q)

        def counts(key_fn) -> list[tuple[str, int]]:
            agg: dict[str, int] = {}
            for p in props:
                k = key_fn(p)
                if k is not None:
                    agg[str(k)] = agg.get(str(k), 0) + 1
            return sorted(agg.items(), key=lambda kv: -kv[1])[:12]

        self._json({
            "total": len(props),
            "property_type": _facet(counts(lambda p: p.property_type)),
            "bedrooms": _facet(counts(lambda p: p.bedrooms)),
            "bathrooms": _facet(counts(lambda p: p.bathrooms)),
            "price_band": _facet(counts(
                lambda p: "5m_10m" if p.price_egp < 10_000_000
                else "10m_20m" if p.price_egp < 20_000_000 else "gt_20m")),
            "delivery_year": _facet(counts(lambda p: p.delivery_year)),
            "finishing": _facet(counts(lambda p: p.finishing)),
            "completion_status": _facet(counts(lambda p: p.completion_status)),
            "compound": _facet(counts(lambda p: p.location["compound"])),
            "governorate": _facet(counts(lambda p: p.location["governorate"])),
        })

    def _price_stats(self, q: dict) -> None:
        props = self._filtered(q)
        prices = sorted(p.price_egp for p in props)
        ppm = sorted(int(p.price_egp / p.size_m2) for p in props)
        if not prices:
            return self._json({"count": 0, "min_price": None, "max_price": None,
                                "avg_price": None, "median_price": None,
                                "p90_price": None, "min_price_per_m2": None,
                                "max_price_per_m2": None,
                                "avg_price_per_m2": None,
                                "median_price_per_m2": None,
                                "p90_price_per_m2": None})
        n = len(prices)
        self._json({
            "count": n,
            "min_price": _money(prices[0]), "max_price": _money(prices[-1]),
            "avg_price": _money(int(sum(prices) / n)),
            "median_price": _money(prices[n // 2]),
            "p90_price": _money(prices[int(n * 0.9) - 1 or 0]),
            "min_price_per_m2": _money(ppm[0]),
            "max_price_per_m2": _money(ppm[-1]),
            "avg_price_per_m2": _money(int(sum(ppm) / n)),
            "median_price_per_m2": _money(ppm[n // 2]),
            "p90_price_per_m2": _money(ppm[int(n * 0.9) - 1 or 0]),
        })

    def _developers(self, q: dict) -> None:
        prefix = (q.get("prefix", [""])[0] or "").lower()
        agg: dict[str, int] = {}
        for p in PROPS:
            if p.developer_name.lower().startswith(prefix):
                agg[p.developer_name] = agg.get(p.developer_name, 0) + 1
        self._json(sorted(
            ({"developer_name": k, "property_count": v}
             for k, v in agg.items()),
            key=lambda d: -d["property_count"])[:10])

    def _detail(self, pid: int) -> None:
        p = next((x for x in PROPS if x.id == pid), None)
        if not p:
            return self._err(404, "not_found", "no such property")
        d = self._summary_json(p)
        d.update({
            "description": p.description,
            "floor_plan_urls": [],
            "master_plan_url": None,
            "listings": [{
                "id": i, "platform": l.platform, "source_url": l.source_url,
                "listing_ref": f"MOCK-{pid}-{i}",
                "broker_name": l.broker_name, "agent_name": l.agent_name,
                "listed_date": l.listed_date,
                "title_raw": l.title_raw,
                "first_seen_at": "2026-11-02T09:00:00+00:00",
                "last_seen_at": "2026-11-15T02:00:00+00:00",
                "financials": {
                    "payment_scheme": l.payment_scheme,
                    "payment_frequency": l.payment_frequency,
                    "price_egp": _money(l.price_egp),
                    "price_per_m2": _money(int(l.price_egp / p.size_m2)),
                    "down_payment_egp": _money(l.down_payment_egp)
                        if l.down_payment_egp else None,
                    "installment_years": l.installment_years,
                    "monthly_payment_egp": _money(l.monthly_payment_egp)
                        if l.monthly_payment_egp else None,
                    "currency": "EGP",
                },
            } for i, l in enumerate(p.listings, 1)],
        })
        self._json(d)

    # -- stats ----------------------------------------------------------------
    def _market(self) -> None:
        months_limit = int(
            (parse_qs(urlparse(self.path).query).get("months_limit") or ["11"])[0]
        )
        series = []
        for city, gov, compounds in AREAS:
            if city != "New Cairo":
                continue
            for compound in [c[0] for c in compounds][:4]:
                base = 52_000 + (hash(compound) % 9000)
                points = [{
                    "stat_month": f"2026-{m:02d}",
                    "avg_price_per_m2": _money(
                        int(base * (1 + i * 0.011))),
                    "min_price_per_m2": _money(int(base * 0.82)),
                    "max_price_per_m2": _money(int(base * 1.24)),
                    "avg_size_m2": _money(140 + (i * 3 % 60)),
                    "listing_count": 90 + (i * 37 % 240),
                } for i, m in enumerate(range(1, months_limit + 1))]
                series.append({
                    "location": p_ref_for_compound(compound),
                    "property_type": "apartment",
                    "points": points,
                })
        self._json({"series": series})

    def _market_summary(self) -> None:
        rows = []
        for city, gov, compounds in AREAS:
            for compound, lat, lng, _bd in compounds:
                base = 52_000 + (hash(compound) % 22_000)
                rows.append({
                    "location": p_ref_for_compound(compound),
                    "property_type": "apartment",
                    "stat_month": "2026-11",
                    "avg_price_per_m2": _money(base),
                    "min_price_per_m2": _money(int(base * 0.8)),
                    "max_price_per_m2": _money(int(base * 1.3)),
                    "avg_size_m2": _money(150),
                    "listing_count": 200 + (hash(compound) % 500),
                })
        rows.sort(key=lambda r: -int(r["avg_price_per_m2"]))
        self._json({"stat_month": "2026-11", "rows": rows})

    # -- chat ------------------------------------------------------------------
    def _quota(self) -> None:
        self._json({
            "user_key": "mock-user",
            "remaining": {"messages": {"hour": 10, "day": 20},
                          "sessions": {"day": 5},
                          "uploads": {"day": 10},
                          "report_downloads": {"day": 10},
                          "reports": {"day": 3}},
            "limits": {
                "messages_per_hour": 10, "messages_per_day": 20,
                "sessions_per_day": 5, "uploads_per_day": 10,
                "report_downloads_per_day": 10, "reports_per_day": 3,
            },
        })

    def _messages(self, sid: str) -> None:
        msgs = [
            {"id": m["id"], "session_id": sid, "role": m["role"],
             "content": m["content"], "blocks": m["blocks"],
             "attached_files": None,
             "created_at": m["created_at"]}
            for m in CHAT["messages"] if m["session_id"] == sid
        ]
        self._json({"messages": msgs})

    def _report_dl(self) -> None:
        body = REPORT_MD.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/markdown; charset=utf-8")
        self.send_header(
            "Content-Disposition",
            'attachment; filename="aqariq-market-report.md"')
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        route = url.path.rstrip("/")
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            payload = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            payload = {}

        if route == "/api/v1/chat/sessions":
            return self._chat_turn(None, payload)
        m = re.fullmatch(r"/api/v1/chat/sessions/([^/]+)/messages", route)
        if m:
            return self._chat_turn(m.group(1), payload)
        m = re.fullmatch(r"/api/v1/chat/sessions/([^/]+)/survey", route)
        if m:
            return self._survey_turn(m.group(1), payload)
        if route == "/api/v1/chat/uploads":
            return self._json({
                "ticket": f"t_{uuid.uuid4().hex[:8]}",
                "key": "local://mock-upload", "ext": "png",
                "size_bytes": 1024, "stored_bytes": 1024,
                "max_per_message": 3, "max_per_chat": 10,
            })
        self._err(404, "not_found", f"No such route: {route}")

    # -- chat engine ------------------------------------------------------------
    def _chat_turn(self, sid: str | None, payload: dict) -> None:
        if sid is None:
            sid = uuid.uuid4().hex[:12]
            CHAT["sessions"].insert(0, {
                "id": sid,
                "created_at": _now(),
                "last_active_at": _now(),
            })
        message = payload.get("message") or ""
        now = _now()
        CHAT["messages"].append({
            "id": len(CHAT["messages"]) + 1, "session_id": sid,
            "role": "user", "content": message, "blocks": None,
            "created_at": now,
        })
        tools, blocks = script_turn(message)
        envelope = {
            "version": 1, "session_id": sid,
            "message_id": len(CHAT["messages"]) + 1,
            "blocks": blocks,
            "usage": {"model": "gemini-3.5-flash-lite", "provider": "gemini",
                      "ms": sum(t["ms"] for t in tools),
                      "blocks": len(blocks), "tool_calls": len(tools),
                      "llm_calls": len(tools) + 1},
            "created_at": now,
        }
        CHAT["messages"].append({
            "id": len(CHAT["messages"]) + 1, "session_id": sid,
            "role": "assistant", "content": next(
                (b["md"] for b in blocks if b["type"] == "text"), ""),
            "blocks": blocks, "created_at": now,
        })
        if payload.get("stream"):
            return self._sse(sid, envelope, tools)
        self._json(envelope)

    def _survey_turn(self, sid: str, payload: dict) -> None:
        answers = payload.get("answers") or {}
        tools = [{"tool": "report_gen", "status": "ok", "ms": 2260}]
        blocks = [
            {"type": "text", "md": "Here is your report — generated from the "
             "dataset, charts included. You can download it below."},
            {"type": "report", "report_id": "1",
             "title": "New Cairo — Residential Market Report",
             "md": REPORT_MD, "pdf_url": None},
        ]
        loc = answers.get("location") or "New Cairo"
        envelope = {
            "version": 1, "session_id": sid,
            "message_id": len(CHAT["messages"]) + 2,
            "blocks": blocks,
            "usage": {"model": "gemini-4-hydrogen", "provider": "gemini",
                      "ms": 3180, "blocks": 2, "tool_calls": 1, "llm_calls": 2},
            "created_at": _now(),
        }
        CHAT["messages"].append({
            "id": len(CHAT["messages"]) + 1, "session_id": sid,
            "role": "assistant", "content": blocks[0]["md"],
            "blocks": blocks, "created_at": _now(),
        })
        self._json(envelope)

    def _sse(self, sid: str, envelope: dict, tools: list[dict]) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Connection", "close")
        self.end_headers()

        def frame(event: str, data: Any) -> None:
            payload = json.dumps(data, ensure_ascii=False)
            self.wfile.write(f"event: {event}\ndata: {payload}\n\n".encode())
            self.wfile.flush()

        try:
            frame("session", {"session": {"id": sid, "created_at": _now(),
                                          "last_active_at": _now()}})
            self.wfile.write(b": heartbeat\n\n")
            self.wfile.flush()
            time.sleep(0.35)
            frame("message_start", {})
            for t in tools:
                time.sleep(0.55)
                frame("tool_start", {"tool": t["tool"],
                                     **({"chart": t["chart"]}
                                        if "chart" in t else {})})
                time.sleep(0.45)
                frame("tool_end", t)
            for b in envelope["blocks"]:
                if b["type"] == "text":
                    time.sleep(0.4)
                else:
                    time.sleep(0.25)
                frame("block", b)
            time.sleep(0.3)
            frame("done", envelope)
        except (BrokenPipeError, ConnectionResetError):
            pass


def p_id_for_compound(compound: str) -> int:
    for city, gov, compounds in AREAS:
        for i, (c, *_rest) in enumerate(compounds):
            if c == compound:
                return AREAS.index((city, gov, compounds)) * 100 + i + 1
    return 0


def p_ref_for_compound(compound: str) -> dict:
    for city, gov, compounds in AREAS:
        for c, *_rest in compounds:
            if c == compound:
                return _location_ref(p_id_for_compound(compound), gov, city, c)
    return _location_ref(0, "?", "?", compound)


CHAT: dict = {"sessions": [], "messages": []}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main() -> None:
    global IMAGES_DIR, IMAGE_FILES
    ap = argparse.ArgumentParser(description="AqarIQ mock backend")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--images", type=Path, default=None,
                    help="directory of .jpg/.png/.webp photos served as "
                         "listing images instead of generated SVGs")
    args = ap.parse_args()
    if args.images and args.images.is_dir():
        IMAGES_DIR = args.images
        IMAGE_FILES = sorted(
            f for f in IMAGES_DIR.iterdir()
            if f.suffix.lstrip(".").lower() in ("jpg", "jpeg", "png", "webp")
        )
        print(f"serving {len(IMAGE_FILES)} photos from {IMAGES_DIR}")
    n_props = len(PROPS)
    print(f"mock dataset: {n_props} properties across "
          f"{sum(len(a[2]) for a in AREAS)} compounds")
    print(f"listening on http://{args.host}:{args.port} "
          f"(frontend dev proxy target)")
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    httpd.serve_forever()


if __name__ == "__main__":
    main()
