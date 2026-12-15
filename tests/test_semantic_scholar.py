"""Semantic Scholar 429 handling (#19): honour Retry-After, otherwise
exponential backoff capped at 60 s, and a burst-free server-side limiter."""

import asyncio
import time
from pathlib import Path

import httpx
import pytest
import respx
from fastmcp import Client

from mas_deepr.mcp_backend.providers import semantic_scholar

_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
_OK = {"data": [{"title": "T", "url": "u", "abstract": "a"}]}


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    recorded: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        recorded.append(seconds)

    monkeypatch.setattr(semantic_scholar, "_sleep", fake_sleep)
    return recorded


@pytest.mark.asyncio
@respx.mock
async def test_429_honours_retry_after_then_succeeds(sleeps: list[float]) -> None:
    respx.get(_URL).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "7"}),
            httpx.Response(200, json=_OK),
        ]
    )
    hits = await semantic_scholar.search("q", max_results=1, api_key=None)
    assert hits[0]["title"] == "T"
    assert sleeps == [7.0]


@pytest.mark.asyncio
@respx.mock
async def test_429_without_retry_after_backs_off_exponentially_then_gives_up(
    sleeps: list[float],
) -> None:
    route = respx.get(_URL).mock(return_value=httpx.Response(429))
    with pytest.raises(httpx.HTTPStatusError):
        await semantic_scholar.search("q", max_results=1, api_key=None)
    assert route.call_count == 5
    assert len(sleeps) == 4
    assert sleeps == sorted(sleeps)
    assert all(0 < s <= 60 for s in sleeps)


@pytest.mark.asyncio
@respx.mock
async def test_non_429_http_error_is_not_retried(sleeps: list[float]) -> None:
    route = respx.get(_URL).mock(return_value=httpx.Response(400))
    with pytest.raises(httpx.HTTPStatusError):
        await semantic_scholar.search("q", max_results=1, api_key=None)
    assert route.call_count == 1


@pytest.mark.asyncio
async def test_server_s2_calls_are_spaced_with_no_burst_and_one_at_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The old AsyncLimiter(rate*10, 10 s) let 9 calls through at once."""
    from mas_deepr.config import Settings
    from mas_deepr.mcp_backend import build_server

    starts: list[float] = []
    in_flight = 0
    max_in_flight = 0

    async def fake_search(
        query: str, *, max_results: int, api_key: str | None
    ) -> list[dict[str, str]]:
        nonlocal in_flight, max_in_flight
        starts.append(time.monotonic())
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return [{"title": query, "url": "", "snippet": ""}]

    monkeypatch.setattr(semantic_scholar, "search", fake_search)
    settings = Settings(
        data_dir=tmp_path / "data",
        runs_dir=tmp_path / "runs",
        cache_db=tmp_path / "cache.sqlite3",
        searxng_base_url="http://searxng.invalid",
        semantic_scholar_rate_per_sec=10.0,  # one call per 0.1 s
    )
    async with Client(build_server(settings)) as client:
        await asyncio.gather(
            *(
                client.call_tool("semantic_scholar_search", {"query": f"q{i}"})
                for i in range(3)
            )
        )
    assert max_in_flight == 1
    gaps = [b - a for a, b in zip(sorted(starts), sorted(starts)[1:], strict=False)]
    assert all(gap >= 0.08 for gap in gaps), gaps
