"""S2 provider: 429/5xx are retried (honouring Retry-After); limiter has no burst."""

import itertools
import time
from typing import Any, cast

import httpx
import pytest
import respx

from mas_deepr.mcp_backend.providers import semantic_scholar
from mas_deepr.mcp_backend.rate_limit import rate_limited, semantic_scholar_limit

_OK = {
    "data": [
        {"snippet": {"text": "T", "snippetKind": "title"}, "paper": {"title": "T"}},
        {
            "snippet": {"text": "a", "snippetKind": "body", "section": "Methods"},
            "paper": {"title": "T", "corpusId": "7"},
        },
    ]
}


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    retrying = cast(Any, semantic_scholar._s2_get).retry
    monkeypatch.setattr(retrying, "sleep", fake_sleep)
    return slept


@respx.mock
async def test_429_is_retried_with_retry_after(_no_sleep: list[float]) -> None:
    route = respx.get(semantic_scholar._API_URL).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "3"}),
            httpx.Response(429),
            httpx.Response(200, json=_OK),
        ]
    )
    hits = await semantic_scholar.search("q", max_results=5, api_key=None)
    assert hits == [
        {
            "title": "T",
            "url": "https://api.semanticscholar.org/CorpusID:7",
            "snippet": "[Methods] a",
        }
    ]
    assert route.call_count == 3
    assert _no_sleep[0] == 3.0
    assert 0 < _no_sleep[1] <= 30


@respx.mock
async def test_5xx_retried_4xx_not() -> None:
    respx.get(semantic_scholar._API_URL).mock(
        side_effect=[httpx.Response(503), httpx.Response(200, json=_OK)]
    )
    assert await semantic_scholar.search("q", max_results=5, api_key=None)

    respx.get(semantic_scholar._API_URL).mock(return_value=httpx.Response(400))
    with pytest.raises(httpx.HTTPStatusError):
        await semantic_scholar.search("q", max_results=5, api_key=None)


@respx.mock
async def test_gives_up_after_six_attempts() -> None:
    route = respx.get(semantic_scholar._API_URL).mock(return_value=httpx.Response(429))
    with pytest.raises(httpx.HTTPStatusError):
        await semantic_scholar.search("q", max_results=5, api_key=None)
    assert route.call_count == 6


async def test_limiter_has_no_burst() -> None:
    calls: list[float] = []

    @rate_limited("s2-test-burst", **semantic_scholar_limit(20.0))  # 50 ms
    async def hit() -> None:
        calls.append(time.monotonic())

    for _ in range(4):
        await hit()
    gaps = [b - a for a, b in itertools.pairwise(calls)]
    assert min(gaps) >= 0.04  # old (rate*10 per 10 s) bucket: gaps ~0


@respx.mock
async def test_every_retry_attempt_is_paced() -> None:
    """Backoff sleep is patched to 0, so any gap between attempts comes from
    the limiter: retries must not bypass pacing."""
    sent: list[float] = []

    def record(request: httpx.Request) -> httpx.Response:
        sent.append(time.monotonic())
        return httpx.Response(429) if len(sent) < 3 else httpx.Response(200, json=_OK)

    respx.get(semantic_scholar._API_URL).mock(side_effect=record)
    await semantic_scholar.search("q", max_results=5, api_key=None, rate_per_sec=20.0)
    gaps = [b - a for a, b in itertools.pairwise(sent)]
    assert len(sent) == 3
    assert min(gaps) >= 0.04  # 1 / 20 req/s
