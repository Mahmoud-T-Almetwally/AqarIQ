"""User identity for the chat API — opaque, hashed, stable per client.

Free-tier reality shapes the design: there is no auth provider, no login
flow and no user table. Abuse protection and telemetry both need a
per-user key anyway (Project-Description §5: "a Redis token bucket per
IP"; Agent-LLM §5: "user_id … a hashed IP or a client-generated device
id"). The two signals the request *does* carry combine into one label:

* the client IP, **hashed** — the raw IP is PII and never enters Redis
  keys, telemetry dimensions or logs;
* an optional ``X-Device-ID`` header the frontend generates (localStorage
  UUID) and sends — it survives IP changes (mobile networks, CGNAT) and
  lets one household's phones share a budget they experience as one
  device, which is the fairer default for a demo portfolio site.

The device id is *also* hashed: it is client-controlled free text, and an
unhashed value would let a caller put arbitrary strings into telemetry
dimension cardinality (bounded at 256 values, but garbage nonetheless).
Both hashes use the configured ``secret_key`` as an HMAC pepper so key
material — not a public constant — separates environments, and the digest
length stays fixed and tiny (16 hex chars) so keys stay short and
comparable.

Deliberate non-goals: no sessions/accounts (Vercel frontend is public and
stateless), no geo/UA fingerprinting (a fingerprint is a tracking device
we do not want), and no per-user storage beyond Redis counters.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import dataclass

from fastapi import Request
from pydantic import SecretStr

# Device ids are opaque labels; enforce shape (uuid-ish token), not meaning.
_DEVICE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

# Truncated HMAC-SHA-256: 16 hex chars = 64 bits — collision-resistant for
# millions of distinct users, short enough for tidy Redis keys.
_ID_DIGEST_CHARS = 16

# Header the frontend may send (also allowed: X-Client-Id for symmetry).
_DEVICE_ID_HEADERS = ("x-device-id", "x-client-id")


def _hmac_hex(pepper: str, value: str) -> str:
    """Short HMAC digest — keyed so environments and deploys differ."""
    digest = hmac.new(
        pepper.encode(), value.encode(), hashlib.sha256
    ).hexdigest()
    return digest[:_ID_DIGEST_CHARS]


@dataclass(frozen=True)
class ChatIdentity:
    """The per-user label pair every quota and telemetry dim keys on.

    ``user_key`` is the identity for abuse protection (rate-limit keys,
    response cache): device id when the client supplies one (stable
    across IPs), hashed IP otherwise. ``device_key``/``ip_key`` keep the
    two signals separable for telemetry without ever storing raw values.
    """

    user_key: str
    device_key: str | None
    ip_key: str | None

    def telemetry_labels(self) -> dict[str, str | None]:
        """Opaque labels for ``LLMPool.chat`` attribution (Agent-LLM §5)."""
        return {
            "user_id": self.user_key,
            "device_id": self.device_key,
        }


def _client_ip(request: Request) -> str:
    """Best-effort client IP behind Vercel's/Render's proxies.

    ``X-Forwarded-For`` is attacker-controllable when no proxy sits in
    front, but both deployed paths (Vercel → Render) *do* sit behind a
    trusted proxy that overwrites it; the first entry is the client. The
    value is hashed immediately, so even a spoofed header only shifts a
    caller onto a different (equally limited) quota bucket.
    """
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        first = forwarded.split(",")[0].strip()
        if first:
            return first
    real_ip = request.headers.get("x-real-ip")
    if real_ip:
        return real_ip.strip()
    client = request.client
    return client.host if client else "unknown"


def resolve_chat_identity(
    request: Request, *, pepper_secret: SecretStr | None
) -> ChatIdentity:
    """Build the request's stable, opaque chat identity.

    ``pepper_secret`` is ``settings.secret_key``; a missing pepper falls
    back to a constant so local/test environments (no key configured)
    still get stable ids — rate limiting must never hard-fail on config.
    """
    pepper = (
        pepper_secret.get_secret_value().strip()
        if pepper_secret is not None and pepper_secret.get_secret_value().strip()
        else "rea-chat-identity"
    )

    device_id: str | None = None
    for header in _DEVICE_ID_HEADERS:
        raw = request.headers.get(header)
        if raw and _DEVICE_ID_RE.match(raw.strip()):
            device_id = raw.strip()
            break
    device_key = _hmac_hex(pepper, f"device:{device_id}") if device_id else None

    ip = _client_ip(request)
    ip_key = _hmac_hex(pepper, f"ip:{ip}")

    return ChatIdentity(
        user_key=device_key or ip_key,
        device_key=device_key,
        ip_key=ip_key,
    )


__all__ = ["ChatIdentity", "resolve_chat_identity"]
