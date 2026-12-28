"""Semantic Scholar passage search (``snippet/search``): paragraphs from inside
papers, the endpoint DR-Tulu's ``snippet_search`` uses. Free, no key required
(an optional key raises the rate limit but isn't needed to function).
"""

import logging
import re
from typing import Any, cast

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

_API_URL = "https://api.semanticscholar.org/graph/v1/snippet/search"
# Up to 70% of hits are bare titles (4 live queries, 2026-12-15), dropped below;
# 30 left at least 9 passages. One request either way.
_REQUEST_LIMIT = 30
PASSAGE_MAX_CHARS = 1500
_NOTICE_URL = re.compile(r"https?://[^\s,]+")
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
                "limit": max(_REQUEST_LIMIT, max_results),
            },
            headers=headers,
        )
        resp.raise_for_status()
        data: dict = resp.json()
        return data


def _source_url(paper: dict) -> str:
    """Open-access link named in the licence notice (arXiv, PMC, or the DOI
    behind an Unpaywall link), else the Semantic Scholar page."""
    notice = (paper.get("openAccessInfo") or {}).get("disclaimer") or ""
    match = _NOTICE_URL.search(notice)
    if match:
        url = match.group(0).rstrip(".,")
        _, unpaywall, rest = url.partition("api.unpaywall.org/v2/")
        return f"https://doi.org/{rest.split('?')[0]}" if unpaywall else url
    corpus_id = paper.get("corpusId")
    return f"https://api.semanticscholar.org/CorpusID:{corpus_id}" if corpus_id else ""


def _passage_hit(item: dict) -> dict[str, str] | None:
    """One API item -> hit; title-only matches carry no evidence -> None."""
    snippet, paper = item.get("snippet") or {}, item.get("paper") or {}
    text = (snippet.get("text") or "").strip()
    if not text or snippet.get("snippetKind") == "title":
        return None
    section = snippet.get("section") or ""
    prefix = f"[{section}] " if section else ""
    return {
        "title": paper.get("title") or "",
        "url": _source_url(paper),
        "snippet": prefix + text[:PASSAGE_MAX_CHARS],
    }


async def search(
    query: str,
    *,
    max_results: int,
    api_key: str | None,
    rate_per_sec: float | None = None,
    max_attempts: int | None = None,
) -> list[dict[str, str]]:
    """Passages from paper full texts that match ``query``, normalized to
    ``{"title","url","snippet"}``.

    ``max_attempts`` caps retries (default 6) -- lower when a fallback
    provider takes over (see ``search_with_fallback``)."""
    get = _s2_get
    if max_attempts is not None:
        get = cast(Any, _s2_get).retry_with(stop=stop_after_attempt(max_attempts))
    data = await get(query, max_results, api_key, rate_per_sec)
    passages = (_passage_hit(item) for item in data.get("data") or [])
    hits = [p for p in passages if p is not None][:max_results]
    logger.info("semantic_scholar_search query=%r hits=%d", query, len(hits))
    return hits


async def search_with_fallback(
    query: str,
    *,
    max_results: int,
    api_key: str | None,
    rate_per_sec: float | None = None,
    attempts: int = 4,
    fallback: str = "openalex",
    openalex_api_key: str | None = None,
) -> list[dict[str, str]]:
    """S2 passages first; after ``attempts`` failed tries or when S2 has no
    passage, OpenAlex abstracts (same output format). ``fallback="none"`` keeps
    the S2-only behaviour (6 attempts).

    Why: S2 rate-limits our keyed traffic most of the time (live 2026-12-07:
    12/40 OK at 1 query / 3 s), so the paper tool returned errors the model
    read as "no papers"."""
    from mas_deepr.mcp_backend.providers import openalex

    if fallback == "none":
        return await search(
            query, max_results=max_results, api_key=api_key, rate_per_sec=rate_per_sec
        )
    reason = "no passages"
    try:
        hits = await search(
            query,
            max_results=max_results,
            api_key=api_key,
            rate_per_sec=rate_per_sec,
            max_attempts=attempts,
        )
        if hits:
            return hits
    except Exception as exc:
        reason = type(exc).__name__
    logger.warning("semantic_scholar failed (%s); served by %s", reason, fallback)
    if fallback != "openalex":
        raise ValueError(f"unknown semantic_scholar fallback {fallback!r}")
    return await openalex.search(
        query, max_results=max_results, api_key=openalex_api_key
    )
