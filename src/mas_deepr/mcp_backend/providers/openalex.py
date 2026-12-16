"""OpenAlex works search -- free, no key required. Fallback for
``semantic_scholar_search`` when Semantic Scholar rate-limits.

Live check 2026-12-07 (Eden, 40 logged S2 queries, 1 query / 3 s): S2 with
our key 12/40 OK (28 x 429); OpenAlex 40/40 OK, 197 hits, 178 with abstract.
OpenAlex stores abstracts as an inverted index (word -> positions); it is
rebuilt into text here. Output matches the S2 provider:
``{"title", "url", "snippet"}``.
"""

import logging

import httpx
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

logger = logging.getLogger(__name__)

_API_URL = "https://api.openalex.org/works"
_FIELDS = "title,doi,id,abstract_inverted_index,publication_year"


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError | httpx.TimeoutException):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status == 429 or status >= 500
    return False


def abstract_text(inverted: dict[str, list[int]] | None) -> str:
    """Rebuild an abstract from OpenAlex's ``abstract_inverted_index``."""
    if not inverted:
        return ""
    words: dict[int, str] = {}
    for word, positions in inverted.items():
        for position in positions:
            words[position] = word
    return " ".join(words[i] for i in sorted(words))


@retry(
    stop=stop_after_attempt(3),
    wait=wait_random_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception(_retryable),
    reraise=True,
    before_sleep=before_sleep_log(logger, logging.WARNING),
)
async def _get(query: str, max_results: int, api_key: str | None) -> dict:
    params: dict[str, str | int] = {
        "search": query,
        "per_page": max_results,
        "select": _FIELDS,
    }
    if api_key:
        params["api_key"] = api_key
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(_API_URL, params=params)
        resp.raise_for_status()
        data: dict = resp.json()
        return data


async def search(
    query: str, *, max_results: int, api_key: str | None = None
) -> list[dict[str, str]]:
    """OpenAlex works search, normalized to ``{"title","url","snippet"}``."""
    data = await _get(query, max_results, api_key)
    hits = [
        {
            "title": w.get("title") or "",
            "url": w.get("doi") or w.get("id") or "",
            "snippet": abstract_text(w.get("abstract_inverted_index"))[:1000],
        }
        for w in (data.get("results") or [])[:max_results]
    ]
    logger.info("openalex_search query=%r hits=%d", query, len(hits))
    return hits
