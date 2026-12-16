"""Retry OpenRouter's 402 "in_flight_budget_exhausted" for up to MAX_WAIT_S per request.

OpenRouter holds back credit for every request in flight and refuses one the rest of the balance cannot cover, with a
Retry-After header: the credit comes back when the other requests settle. Inspect ends the sample on any 402. On
2026-12-16 that ended both 48-agent runs of hetero_condemned_0, whose agents all call at once when a round opens, with
about half the balance unspent. `install()` patches `OpenRouterAPI.should_retry` so this 402 is a rate limit, which
also lowers Inspect's adaptive concurrency. A request refused for longer than MAX_WAIT_S ends the sample, so a box does
not bill while it waits for credit that never comes. Any other 402 (no credit left) keeps Inspect's decision. `python -m
src run` installs it.
"""
from __future__ import annotations

import sys
import time

from src.models.openrouter_google_400_retry import request_key

REASON = "in_flight_budget_exhausted"
MAX_WAIT_S = 900
_first_refused: dict[str, float] = {}


def is_in_flight_refusal(ex: BaseException) -> bool:
    """Whether ex is OpenRouter's 402 for the credit its requests in flight hold back."""
    return getattr(ex, "status_code", None) == 402 and REASON in f"{getattr(ex, 'body', None)} {ex}"


def decide(ex: BaseException) -> bool | None:
    """True to retry, False to stop, None when this module has no say."""
    if not is_in_flight_refusal(ex):
        return None
    now = time.monotonic()
    return now - _first_refused.setdefault(request_key(ex), now) <= MAX_WAIT_S


def install() -> bool:
    """Patch the OpenRouter provider once. True when the patch is in place."""
    try:
        from inspect_ai.model._model import RetryDecision
        from inspect_ai.model._providers.openrouter import OpenRouterAPI
    except ImportError as e:  # pragma: no cover - only when the provider is absent
        print(f"openrouter_in_flight_402_retry: not installed ({e})", file=sys.stderr)
        return False
    if getattr(OpenRouterAPI, "_retry_in_flight_402", False):
        return True
    original = OpenRouterAPI.should_retry

    def should_retry(self, ex: BaseException):
        verdict = decide(ex)
        if verdict is None:
            return original(self, ex)
        return RetryDecision.rate_limit() if verdict else RetryDecision.no()

    OpenRouterAPI._retry_in_flight_402 = True  # type: ignore[attr-defined]
    OpenRouterAPI.should_retry = should_retry  # type: ignore[method-assign]
    return True
