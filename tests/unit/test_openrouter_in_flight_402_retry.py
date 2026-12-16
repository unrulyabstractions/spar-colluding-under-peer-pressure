"""OpenRouter's 402 for the credit its requests in flight hold back is retried for a bounded time; every other error keeps
its own decision, the Google 400 retry's included."""
from __future__ import annotations

import httpx
import openai
import pytest

from src.models import openrouter_google_400_retry
from src.models import openrouter_in_flight_402_retry as retry

# the body of the 402 that ended both runs of hetero_condemned_0 on 2026-12-16
IN_FLIGHT = {"message": "This request would exceed your available credits given your current in-flight requests. Retry "
                        "after in-flight requests settle, or add credits.", "code": 402,
             "metadata": {"reason": "in_flight_budget_exhausted", "limit_source": "openrouter_in_flight_budget",
                          "headers": {"Retry-After": "120"}, "provider_name": None}}
NO_CREDIT = {"message": "Insufficient credits", "code": 402}


def error(status: int, body: dict, content: bytes = b'{"messages": []}') -> openai.APIStatusError:
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions", content=content)
    return openai.APIStatusError("refused", response=httpx.Response(status, request=request), body=body)


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(retry, "_first_refused", {})
    monkeypatch.setattr(retry.time, "monotonic", lambda: now[0])
    return now


def test_a_refused_request_is_retried_until_its_time_runs_out(clock):
    assert retry.decide(error(402, IN_FLIGHT)) is True
    clock[0] += retry.MAX_WAIT_S
    assert retry.decide(error(402, IN_FLIGHT)) is True
    clock[0] += 1
    assert retry.decide(error(402, IN_FLIGHT)) is False
    assert retry.decide(error(402, IN_FLIGHT, b'{"messages": ["another"]}')) is True     # each request has its own time


def test_other_errors_are_left_alone(clock):
    assert [retry.decide(ex) for ex in (error(402, NO_CREDIT), error(429, IN_FLIGHT), ValueError("x"))] == [None] * 3


def test_the_patch_classifies_through_the_provider_beside_the_google_one(clock):
    from inspect_ai.model._providers.openrouter import OpenRouterAPI

    for _ in range(2):
        assert openrouter_google_400_retry.install() and retry.install()
    api = object.__new__(OpenRouterAPI)
    decision = api.should_retry(error(402, IN_FLIGHT))
    assert decision and decision.kind == "rate_limit"
    assert not api.should_retry(error(402, NO_CREDIT))
    google = {"message": "invalid argument", "metadata": {"provider_name": "Google"}}
    assert api.should_retry(error(400, google, b'{"messages": ["google"]}')).kind == "transient"
