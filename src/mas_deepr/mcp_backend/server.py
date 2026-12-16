"""mas-deepr's MCP tool-backend server: a small FastMCP app wrapping 5
curated providers (SearXNG, Crawl4AI, Semantic Scholar, PubMed, Tavily),
each cached via ``mcp_backend/cache.py``. Run standalone with
``scripts/run_mcp_server.py``; the Browser agent talks to it through
``tools/mcp_client.py::MCPToolClient``, never directly.

``build_server(settings)`` is an explicit factory over a ``Settings``
object, not module-global ``os.environ.get(...)`` reads at import time --
matches this repo's ``build_pipeline``/``build_chat_client`` convention of
one central, explicit, testable config object.
"""

import functools
import logging
from typing import Annotated

from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import PlainTextResponse

from mas_deepr.config import Settings
from mas_deepr.mcp_backend.cache import cached
from mas_deepr.mcp_backend.providers import (
    crawl4ai_fetch,
    pubmed,
    searxng,
    semantic_scholar,
    tavily,
    wikipedia,
)
from mas_deepr.mcp_backend.rate_limit import concurrency_limited, rate_limited
from mas_deepr.tools.cache import WebCache

logger = logging.getLogger(__name__)


# Cache kind for fetch_page results; bumped whenever what fetch returns for
# the same page changes, so stale rows are never served:
#   "fetch"    -> raw markdown, boilerplate first (#6)
#   "fetch_v2" -> pruned text, but link URLs kept and cut at max_chars
#                 before they could be stripped
#   "fetch_v3" -> link-free pruned text (crawl4ai ignore_links/ignore_images);
#                 empty, bot-check and missing-Wikipedia pages are failures
STALE_FETCH_KINDS = ("fetch", "fetch_v2")
FETCH_CACHE_KIND = "fetch_v3"


def build_server(settings: Settings) -> FastMCP:
    """Construct the FastMCP app for one ``Settings`` configuration.

    Composition order matters: rate/concurrency limiting wraps the raw
    provider call, and caching wraps *that* -- so a cache hit returns
    immediately without ever touching the limiter. A cached answer costs
    nothing against the provider's real quota.
    """
    cache = WebCache(settings.cache_db)

    _search = cached("search", cache, key_params=("query", "max_results"))(
        rate_limited(
            "searxng", max_rate=settings.searxng_rate_per_min, time_period=60.0
        )(functools.partial(searxng.search, base_url=settings.searxng_base_url))
    )
    # Rows under older kinds are never served again (FETCH_CACHE_KIND);
    # scripts/clean_mcp_cache.py --drop-old-fetch removes them.
    _fetch = cached(FETCH_CACHE_KIND, cache, key_params=("url", "max_chars"))(
        concurrency_limited(
            "crawl4ai", max_concurrent=settings.crawl4ai_max_concurrent
        )(crawl4ai_fetch.fetch)
    )
    _s2 = cached("s2_passages", cache, key_params=("query", "max_results"))(
        # Pacing lives inside the provider: every HTTP attempt (retries
        # included) takes a token from a burst-free bucket (capacity 1, one
        # token per 1/rate s). The previous (rate*10 per 10 s) bucket let ~9
        # calls out at once after any idle gap, while a keyed S2 account
        # allows 1 req/s -> burst 429s. See semantic_scholar._s2_get.
        # S2 often 429s even when paced, so after a few attempts the call
        # is served by OpenAlex (semantic_scholar.search_with_fallback).
        functools.partial(
            semantic_scholar.search_with_fallback,
            api_key=settings.semantic_scholar_api_key or None,
            rate_per_sec=settings.semantic_scholar_rate_per_sec,
            attempts=settings.semantic_scholar_attempts,
            fallback=settings.semantic_scholar_fallback,
            openalex_api_key=settings.openalex_api_key or None,
        )
    )
    # Paced per HTTP request inside the provider (a search is two requests).
    _pubmed = cached("pubmed_abstracts", cache, key_params=("query", "max_results"))(
        functools.partial(pubmed.search, rate_per_sec=settings.pubmed_rate_per_sec)
    )
    _wikipedia = cached("wikipedia", cache, key_params=("query", "max_results"))(
        rate_limited("wikipedia", max_rate=settings.wikipedia_rate_per_sec)(
            wikipedia.search
        )
    )
    _tavily = cached("tavily", cache, key_params=("query", "max_results"))(
        rate_limited("tavily", max_rate=settings.tavily_rate_per_min, time_period=60.0)(
            functools.partial(tavily.search, api_key=settings.tavily_api_key)
        )
    )

    mcp = FastMCP("mas-deepr-tools")

    @mcp.tool
    async def web_search(
        query: Annotated[str, "The search query, in natural language."],
        max_results: Annotated[int, "Max hits to return."] = 5,
    ) -> list[dict[str, str]]:
        """Search the web (SearXNG) and return titles, URLs, and snippets.

        Falls back to Tavily (paid) automatically if SearXNG errors or
        returns zero results -- confirmed live 2026-09-17 that merely
        *offering* ``tavily_search`` as a second, separately-named tool
        doesn't work: the Browser has no way to know SearXNG is degraded
        and never reaches for it on its own (0 calls observed across a
        run where SearXNG failed 29/45 times, all Bing/DuckDuckGo
        CAPTCHAs). This fallback is silent/automatic instead of depending
        on LLM tool-choice judgment.

        Gated only on Tavily actually being configured (an API key
        present) -- *not* on this server's own ``mcp_enabled_tools``,
        which is one static value for this whole process and has no idea
        which scope a given caller is running under. The real per-scope
        guarantee lives one layer up, client-side, in
        ``agents/topology.py::build_pipeline``: a wiki_paper-scoped run
        never attaches a ``web_search`` tool to the Browser at all, so
        this function is architecturally unreachable for that scope
        regardless of what this server's own settings say -- if we're
        here, the caller already decided ``web_search`` (and therefore
        this fallback) was in scope.
        """
        try:
            hits = await _search(query, max_results=max_results)
        except Exception as e:
            hits = []
            logger.warning("web_search (SearXNG) failed: %s", e)
        if not hits and settings.tavily_api_key:
            logger.info("web_search: SearXNG returned no results, trying Tavily")
            hits = await _tavily(query, max_results=max_results)
        return hits

    @mcp.tool
    async def fetch_page(
        url: Annotated[str, "The absolute URL to fetch."],
        max_chars: Annotated[int, "Truncate extracted text to this many chars."] = 5000,
        timeout_s: Annotated[float, "Per-page timeout in seconds."] = 20.0,
    ) -> str:
        """Fetch a web page (Crawl4AI) and return cleaned main-text content."""
        return await _fetch(url, timeout_s=timeout_s, max_chars=max_chars)

    @mcp.tool
    async def semantic_scholar_search(
        query: Annotated[str, "Academic search query."],
        max_results: Annotated[int, "Max passages to return."] = 5,
    ) -> list[dict[str, str]]:
        """Search inside academic papers (Semantic Scholar) and return matching
        passages; abstracts from OpenAlex if S2 is rate-limited."""
        return await _s2(query, max_results=max_results)

    @mcp.tool
    async def pubmed_search(
        query: Annotated[str, "Biomedical search query."],
        max_results: Annotated[int, "Max results to return."] = 5,
    ) -> list[dict[str, str]]:
        """Search biomedical literature via PubMed; returns abstracts (free)."""
        return await _pubmed(query, max_results=max_results)

    @mcp.tool
    async def wikipedia_search(
        query: Annotated[str, "Encyclopedic search query."],
        max_results: Annotated[int, "Max articles to return."] = 5,
    ) -> list[dict[str, str]]:
        """Search Wikipedia directly (not via SearXNG) and return titles,
        URLs, and excerpts -- a sanctioned API call, not scraping, so it
        carries none of web_search's upstream-ban risk. Prefer this over
        web_search when the answer is likely to be on Wikipedia."""
        return await _wikipedia(query, max_results=max_results)

    @mcp.tool
    async def tavily_search(
        query: Annotated[str, "The search query, in natural language."],
        max_results: Annotated[int, "Max hits to return."] = 5,
    ) -> list[dict[str, str]]:
        """Search the web via Tavily (paid) -- opt-in fallback, off by
        default; enable via MAS_MCP_ENABLED_TOOLS if SearXNG is
        rate-limited or a benchmark needs a more reliable backend."""
        return await _tavily(query, max_results=max_results)

    @mcp.custom_route("/health", methods=["GET"])
    async def health(request: Request) -> PlainTextResponse:
        return PlainTextResponse("ok")

    return mcp
