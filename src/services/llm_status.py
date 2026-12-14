"""Per-provider HTTP status policies for the OpenAI-compatible transports.

Every non-200 response the LLM transports see is mapped to one action by
a table in this module. The tables are transcriptions of each provider's
*documented* error reference — the whole point (Agent-LLM rewrite spec)
is that the client never guesses what a status means:

* **Gemini** — Generative Language API error tables
  (https://aistudio.google.com/docs/api-errors and the troubleshooting
  guide, which documents retry/backoff guidance for 429 / 408 / 5xx).
* **Groq** — API error codes & responses + the rate-limits page
  (https://console.groq.com/docs/errors, /docs/rate-limits: "When you
  exceed rate limits, our API returns a 429 … retry-after is only set
  if you hit the rate limit").
* **SR (vLLM Semantic Router)** is *not* here: its System One surface
  has question-level semantics (drop-question on 422, honor
  Retry-After on 429/503/529) handled in :mod:`src.agent.llm.sr`.

Actions and what each layer does with them:

======================================  =======================================
Action                                  Who handles it
======================================  =======================================
``RETRY_SAME_KEY``                      transport: backoff + re-POST on the
                                         same key (transient server errors,
                                         timeouts)
``ROTATE_KEY``                          transport (ring mode): same *model*,
                                         next *key* — a different budget, so
                                         no sleep is spent; single-key mode
                                         raises fail-fast instead
``DISABLE_KEY``                         ring: key disabled provider-wide
                                         (401/403 — a revoked or blocked
                                         credential), call rotates to a
                                         healthy key
``SWITCH_MODEL``                        pool: the *model or provider* is the
                                         problem (503 service unavailable,
                                         404 model gone, 413 too large) —
                                         re-keying cannot help, so the
                                         transport raises immediately and
                                         the pool walks its chain
``FAIL``                                terminal for this model (400 bad
                                         request, 422 validation): raise;
                                         the pool may still try a different
                                         model, but no retries and no key
                                         rotation happen here
======================================  =======================================

The distinction that motivated this module: a **429** is per-key budget
exhaustion (rotate the key; only when every key's quota for the model is
spent does the pool move to a smaller model / the other provider), while
a **503** is the *service* being unavailable — Gemini's own docs call it
``UNAVAILABLE`` — and switching keys there would yield the same result,
so the pool switches model or provider straight away.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

PROVIDER_GEMINI = "gemini"
PROVIDER_GROQ = "groq"
PROVIDER_SR = "sr"

# Action vocabulary (see module docstring for semantics).
RETRY_SAME_KEY = "retry_same_key"
ROTATE_KEY = "rotate_key"
DISABLE_KEY = "disable_key"
SWITCH_MODEL = "switch_model"
FAIL = "fail"


@dataclass(frozen=True)
class StatusDecision:
    """What one non-200 status means for one provider."""

    status: int
    action: str
    # Short reason carried into logs / error details ("rate limit",
    # "service unavailable", …) — from the provider's own docs.
    reason: str

    @property
    def switches_key(self) -> bool:
        """True when the *next* attempt should acquire a different key."""
        return self.action in (ROTATE_KEY, DISABLE_KEY)

    @property
    def switches_model(self) -> bool:
        """True when re-keying cannot help and the pool must move on."""
        return self.action in (SWITCH_MODEL, FAIL)


# ---------------------------------------------------------------------------
# Gemini — Generative Language API (OpenAI-compatible surface)
#
# Documented codes (aistudio.google.com/docs/api-errors):
#   400 invalid_request / parameter_unknown / failed_precondition
#   401 authentication            403 permission_denied
#   404 not_found / model_not_found
#   409 already_exists / aborted  429 rate_limit_exceeded / quota_exceeded
#   500 api_error                 501 unimplemented
#   503 service_unavailable       504 deadline_exceeded
# The troubleshooting guide adds: retry with exponential backoff on
# 429 / 408 / 5xx; never retry 4xx client errors (bad syntax, dead keys).
# ---------------------------------------------------------------------------

_GEMINI_POLICIES: dict[int, StatusDecision] = {
    400: StatusDecision(400, FAIL, "invalid_request"),
    401: StatusDecision(401, DISABLE_KEY, "authentication"),
    402: StatusDecision(402, FAIL, "payment_required"),
    403: StatusDecision(403, DISABLE_KEY, "permission_denied"),
    404: StatusDecision(404, SWITCH_MODEL, "model_not_found"),
    408: StatusDecision(408, RETRY_SAME_KEY, "timeout"),
    409: StatusDecision(409, RETRY_SAME_KEY, "aborted"),
    422: StatusDecision(422, FAIL, "invalid_request"),
    429: StatusDecision(429, ROTATE_KEY, "rate_limit_exceeded"),
    500: StatusDecision(500, RETRY_SAME_KEY, "api_error"),
    501: StatusDecision(501, SWITCH_MODEL, "unimplemented"),
    502: StatusDecision(502, RETRY_SAME_KEY, "bad_gateway"),
    503: StatusDecision(503, SWITCH_MODEL, "service_unavailable"),
    504: StatusDecision(504, RETRY_SAME_KEY, "deadline_exceeded"),
}

# ---------------------------------------------------------------------------
# Groq — OpenAI-compatible API
#
# Documented codes (console.groq.com/docs/errors):
#   400 invalid_request_error     401 invalid_api_key
#   403 forbidden                 404 not_found / model_not_found
#   413 request_too_large         422 invalid_request_error (validation)
#   429 rate_limit_exceeded — "retry-after is only set if you hit the
#   rate limit"; x-ratelimit-* headers report remaining requests/tokens.
#   500 internal_server_error     502 bad_gateway
#   503 service_unavailable       504 gateway timeout
# ---------------------------------------------------------------------------

_GROQ_POLICIES: dict[int, StatusDecision] = {
    400: StatusDecision(400, FAIL, "invalid_request_error"),
    401: StatusDecision(401, DISABLE_KEY, "invalid_api_key"),
    403: StatusDecision(403, DISABLE_KEY, "permission_denied"),
    404: StatusDecision(404, SWITCH_MODEL, "model_not_found"),
    413: StatusDecision(413, SWITCH_MODEL, "request_too_large"),
    422: StatusDecision(422, FAIL, "invalid_request_error"),
    428: StatusDecision(428, FAIL, "precondition_required"),
    429: StatusDecision(429, ROTATE_KEY, "rate_limit_exceeded"),
    500: StatusDecision(500, RETRY_SAME_KEY, "internal_server_error"),
    502: StatusDecision(502, RETRY_SAME_KEY, "bad_gateway"),
    503: StatusDecision(503, SWITCH_MODEL, "service_unavailable"),
    504: StatusDecision(504, RETRY_SAME_KEY, "gateway_timeout"),
}

_POLICIES: Mapping[str, Mapping[int, StatusDecision]] = {
    PROVIDER_GEMINI: _GEMINI_POLICIES,
    PROVIDER_GROQ: _GROQ_POLICIES,
}

# Unknown statuses: 5xx is a server problem (retry then move on), any
# other unknown status is treated as terminal for the model.
_DEFAULT_5XX = StatusDecision(0, RETRY_SAME_KEY, "server_error")
_DEFAULT_FAIL = StatusDecision(0, FAIL, "unexpected_status")


def status_policy(provider: str, status: int) -> StatusDecision:
    """The documented decision for one (provider, HTTP status) pair."""
    table = _POLICIES.get(provider)
    if table is not None:
        decision = table.get(status)
        if decision is not None:
            return decision
    if 500 <= status < 600:
        return _DEFAULT_5XX
    return _DEFAULT_FAIL


def policies_snapshot() -> dict[str, dict[int, dict[str, str]]]:
    """The policy tables as a dashboard-ready dict (which status maps to
    which action, per provider) — transparency for the ops view."""
    return {
        provider: {
            status: {"action": decision.action, "reason": decision.reason}
            for status, decision in table.items()
        }
        for provider, table in _POLICIES.items()
    }


__all__ = [
    "DISABLE_KEY",
    "FAIL",
    "PROVIDER_GEMINI",
    "PROVIDER_GROQ",
    "PROVIDER_SR",
    "RETRY_SAME_KEY",
    "ROTATE_KEY",
    "StatusDecision",
    "SWITCH_MODEL",
    "policies_snapshot",
    "status_policy",
]
