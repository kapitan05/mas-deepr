"""Semantic Scholar Graph API paper search -- free, no key required (an
optional key raises the rate limit but isn't needed to function).
"""

import asyncio
import logging

import httpx
from tenacity import (
    RetryCallState,
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

_API_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
_RETRYABLE = (httpx.TransportError, httpx.TimeoutException)
# 429 backoff (#19): 16-29% of S2 calls failed with 429 in v4 because only
# transport errors were retried.
_MAX_ATTEMPTS = 5
_MAX_WAIT_S = 60.0
_exponential = wait_exponential(multiplier=2, min=2, max=_MAX_WAIT_S)


def _is_rate_limited(exc: BaseException) -> bool:
    return isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429


def _should_retry(exc: BaseException) -> bool:
    return isinstance(exc, _RETRYABLE) or _is_rate_limited(exc)


def _retry_after_s(exc: BaseException | None) -> float | None:
    """Seconds from a 429's ``Retry-After`` header (delta-seconds form),
    capped at ``_MAX_WAIT_S``; None if absent/unparseable."""
    if exc is None or not _is_rate_limited(exc):
        return None
    assert isinstance(exc, httpx.HTTPStatusError)
    try:
        value = float(exc.response.headers.get("Retry-After", ""))
    except ValueError:
        return None
    return min(max(value, 0.0), _MAX_WAIT_S)


def _wait(state: RetryCallState) -> float:
    """Honour Retry-After on a 429, otherwise exponential backoff (<= 60 s)."""
    exc = state.outcome.exception() if state.outcome else None
    retry_after = _retry_after_s(exc)
    return retry_after if retry_after is not None else _exponential(state)


async def _sleep(seconds: float) -> None:
    # Module-level seam so tests can skip the real backoff.
    await asyncio.sleep(seconds)


@retry(
    stop=stop_after_attempt(_MAX_ATTEMPTS),
    wait=_wait,
    retry=retry_if_exception(_should_retry),
    reraise=True,
    before_sleep=before_sleep_log(logger, logging.WARNING),
    sleep=lambda seconds: _sleep(seconds),
)
async def _s2_get(query: str, max_results: int, api_key: str | None) -> dict:
    headers = {"x-api-key": api_key} if api_key else {}
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(
            _API_URL,
            params={
                "query": query,
                "limit": max_results,
                "fields": "title,abstract,url,year,authors",
            },
            headers=headers,
        )
        resp.raise_for_status()
        data: dict = resp.json()
        return data


async def search(
    query: str, *, max_results: int, api_key: str | None
) -> list[dict[str, str]]:
    """Semantic Scholar paper search, normalized to ``{"title","url","snippet"}``."""
    data = await _s2_get(query, max_results, api_key)
    hits = [
        {
            "title": p.get("title") or "",
            "url": p.get("url") or "",
            "snippet": (p.get("abstract") or "")[:1000],
        }
        for p in (data.get("data") or [])[:max_results]
    ]
    logger.info("semantic_scholar_search query=%r hits=%d", query, len(hits))
    return hits
