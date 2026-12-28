"""PubMed search via NCBI E-utilities -- free, no key required.

Two-step API: ``esearch`` for matching PMIDs, then ``efetch`` for title,
authors, year and abstract. The abstract comes with the search because the
PubMed website often answers ``fetch_page`` with a bot check.
"""

import logging
import xml.etree.ElementTree as ET

import httpx
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from mas_deepr.mcp_backend.rate_limit import limiter_for, strict_limit

logger = logging.getLogger(__name__)

_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
ABSTRACT_MAX_CHARS = 2500  # the conclusion comes last


def _retryable(exc: BaseException) -> bool:
    """Transport errors, 429 (rate limit) and 5xx."""
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status == 429 or status >= 500
    return isinstance(exc, httpx.TransportError)


@retry(
    stop=stop_after_attempt(5),
    wait=wait_random_exponential(multiplier=1, min=1, max=20),
    retry=retry_if_exception(_retryable),
    reraise=True,
    before_sleep=before_sleep_log(logger, logging.WARNING),
)
async def _get(
    client: httpx.AsyncClient,
    url: str,
    params: dict[str, str | int],
    rate_per_sec: float | None,
) -> httpx.Response:
    """One HTTP attempt. Every attempt takes its own limiter token: one search
    is two requests, and NCBI counts requests (3/s without a key)."""
    if rate_per_sec is not None:
        async with limiter_for("pubmed", **strict_limit(rate_per_sec)):
            pass
    resp = await client.get(url, params=params)
    resp.raise_for_status()
    return resp


def _text(element: ET.Element | None) -> str:
    """All text below ``element`` (titles/abstracts hold <i>, <sup>, ...)."""
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


def _abstract(article: ET.Element) -> str:
    """Abstract sections joined, with their labels (``METHODS: ...``)."""
    parts = []
    for section in article.iterfind(".//Article/Abstract/AbstractText"):
        text, label = _text(section), section.get("Label")
        if text:
            parts.append(f"{label}: {text}" if label else text)
    return " ".join(parts)


def _parse_articles(xml: str) -> dict[str, dict[str, str]]:
    """``efetch`` XML -> ``{pmid: hit}``."""
    hits: dict[str, dict[str, str]] = {}
    for article in ET.fromstring(xml).iterfind("PubmedArticle"):
        pmid = _text(article.find("MedlineCitation/PMID"))
        if not pmid:
            continue
        authors = ", ".join(
            f"{_text(a.find('LastName'))} {_text(a.find('Initials'))}".strip()
            for a in article.findall(".//Article/AuthorList/Author")[:3]
            if a.find("LastName") is not None
        )
        date = article.find(".//Article/Journal/JournalIssue/PubDate")
        year = ""
        if date is not None:
            year = _text(date.find("Year")) or _text(date.find("MedlineDate"))[:4]
        byline = f"{authors} ({year})" if authors else year
        abstract = _abstract(article)[:ABSTRACT_MAX_CHARS] or "(no abstract)"
        hits[pmid] = {
            "title": _text(article.find(".//Article/ArticleTitle")),
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            "snippet": f"{byline}. {abstract}" if byline else abstract,
        }
    return hits


async def search(
    query: str, *, max_results: int, rate_per_sec: float | None = None
) -> list[dict[str, str]]:
    """PubMed search, normalized to ``{"title","url","snippet"}``; ``snippet``
    is authors, year and abstract."""
    async with httpx.AsyncClient(timeout=15.0) as client:
        found = await _get(
            client,
            _ESEARCH_URL,
            {"db": "pubmed", "term": query, "retmax": max_results, "retmode": "json"},
            rate_per_sec,
        )
        pmids: list[str] = found.json().get("esearchresult", {}).get("idlist", [])
        if not pmids:
            logger.info("pubmed_search query=%r hits=0", query)
            return []
        articles = await _get(
            client,
            _EFETCH_URL,
            {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"},
            rate_per_sec,
        )
    by_pmid = _parse_articles(articles.text)
    hits = [by_pmid[pmid] for pmid in pmids if pmid in by_pmid]  # relevance order
    logger.info("pubmed_search query=%r hits=%d", query, len(hits))
    return hits
