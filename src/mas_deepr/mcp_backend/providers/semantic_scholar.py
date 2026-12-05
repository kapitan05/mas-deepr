"""Semantic Scholar Graph API paper search -- free, no key required (an
optional key raises the rate limit but isn't needed to function).
"""

import logging

import httpx
from tenacity import (
    RetryCallState,
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from mas_deepr.mcp_backend.rate_limit import limiter_for, semantic_scholar_limit

logger = logging.getLogger(__name__)

_API_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
_RETRYABLE = (httpx.TransportError, httpx.TimeoutException)
_MAX_RETRY_AFTER_S = 60.0
_backoff = wait_random_exponential(multiplier=2, min=2, max=30)


def _retryable(exc: BaseException) -> bool:
    """Transport errors, 429 (rate limit) and 5xx. A 429 used to be raised
    straight to the model as a failed tool call (24-29% of S2 calls in the
    Eden generation runs)."""
    if isinstance(exc, _RETRYABLE):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status == 429 or status >= 500
    return False


def _wait(state: RetryCallState) -> float:
    """Honour ``Retry-After`` (seconds) when S2 sends it, else jittered
    exponential backoff (jitter spreads retries of parallel rollouts)."""
    exc = state.outcome.exception() if state.outcome else None
    if isinstance(exc, httpx.HTTPStatusError):
        header = exc.response.headers.get("retry-after", "")
        try:
            return min(max(float(header), 0.0), _MAX_RETRY_AFTER_S)
        except ValueError:
            pass
    return float(_backoff(state))


@retry(
    stop=stop_after_attempt(6),
    wait=_wait,
    retry=retry_if_exception(_retryable),
    reraise=True,
    before_sleep=before_sleep_log(logger, logging.WARNING),
)
async def _s2_get(
    query: str, max_results: int, api_key: str | None, rate_per_sec: float | None
) -> dict:
    """One HTTP attempt per call; tenacity re-calls it, so every attempt --
    retries included -- takes its own limiter token. (Retrying inside one
    token let retries bypass pacing: live replay 2026-12-03 still saw 8-13%
    429s at 8 concurrent callers.)"""
    if rate_per_sec is None:
        return await _s2_request(query, max_results, api_key)
    async with limiter_for("semantic_scholar", **semantic_scholar_limit(rate_per_sec)):
        return await _s2_request(query, max_results, api_key)


async def _s2_request(query: str, max_results: int, api_key: str | None) -> dict:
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
    query: str,
    *,
    max_results: int,
    api_key: str | None,
    rate_per_sec: float | None = None,
) -> list[dict[str, str]]:
    """Semantic Scholar paper search, normalized to ``{"title","url","snippet"}``."""
    data = await _s2_get(query, max_results, api_key, rate_per_sec)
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
