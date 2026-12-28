"""Primary fetch: Crawl4AI, a free, self-hosted, Playwright-based crawler.

Replaces the plain httpx+trafilatura fetch outright -- same $0 marginal
cost, but handles JS-rendered pages plain httpx silently can't (no JS
execution), and Crawl4AI's pruning filter gives better signal-to-noise on
long pages than trafilatura's extraction alone.

Requires ``crawl4ai-setup`` (installs a Playwright/Chromium binary)
wherever the MCP server process runs -- a deploy-time step, not something
``uv sync`` provides on its own (see docs/running-phase-1.md).
"""

import asyncio
import logging
import re
from urllib.parse import urlparse

from crawl4ai import AsyncWebCrawler, BrowserConfig, CacheMode, CrawlerRunConfig
from crawl4ai.content_filter_strategy import PruningContentFilter
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator

logger = logging.getLogger(__name__)

# Bot-check interstitials that Crawl4AI reports as success (PubMed/PMC served
# one for 6 of 133 fetches in a 50-question run). Only short pages are tested,
# so an article that merely mentions one of these phrases is kept.
_BOT_CHECK = re.compile(
    r"checking your browser|just a moment\.\.\.|verify (?:that )?you are (?:a )?human"
    r"|enable javascript and cookies|captcha",
    re.IGNORECASE,
)
_BOT_CHECK_MAX_CHARS = 1000

_BROWSER_CONFIG = BrowserConfig(headless=True, verbose=False)

# One Chromium per MCP server process, started on first fetch and shared by
# every later call (``arun`` opens its own page, so concurrent calls are
# fine; ``concurrency_limited`` in server.py caps them). Starting a browser
# per call cost seconds and a process each time.
_crawler: AsyncWebCrawler | None = None
_crawler_lock = asyncio.Lock()


async def _get_crawler() -> AsyncWebCrawler:
    global _crawler
    async with _crawler_lock:
        if _crawler is None:
            crawler = AsyncWebCrawler(config=_BROWSER_CONFIG)
            await crawler.__aenter__()
            _crawler = crawler
        return _crawler


async def close_crawler() -> None:
    """Close the shared browser; the next fetch starts a new one."""
    global _crawler
    async with _crawler_lock:
        crawler, _crawler = _crawler, None
    if crawler is not None:
        try:
            await crawler.__aexit__(None, None, None)
        except Exception as e:  # a dead browser may fail to close
            logger.warning("crawl4ai close failed: %s: %s", type(e).__name__, e)


def _page_text(markdown: object) -> str:
    """Pruned text (``fit_markdown``) when the filter produced some, else the
    raw markdown. ``str(result.markdown)`` is the raw, unpruned page."""
    fit = getattr(markdown, "fit_markdown", None)
    if isinstance(fit, str) and fit.strip():
        return fit
    raw = getattr(markdown, "raw_markdown", None)
    return raw if isinstance(raw, str) else str(markdown or "")


def _unusable_reason(text: str) -> str | None:
    """Why a "successful" page carries no evidence, or ``None`` if it may."""
    body = text.strip()
    if not body:
        return "empty page"
    if len(body) <= _BOT_CHECK_MAX_CHARS and _BOT_CHECK.search(body):
        return "blocked by bot check"
    return None


async def fetch(url: str, *, timeout_s: float, max_chars: int) -> str:
    """Fetch a URL via a headless browser and return cleaned markdown text,
    truncated to ``max_chars``.

    Never raises -- a failed fetch (bad URL, timeout, render error, bot-check
    or empty page) returns
    an inline ``"[fetch_failed: ...]"`` marker, mirroring the convention
    the pre-MCP ``tools/fetch.py`` already established, so one bad URL
    doesn't abort the agent loop.
    """
    run_config = CrawlerRunConfig(
        # caching is mcp_backend/cache.py's job, not crawl4ai's
        cache_mode=CacheMode.BYPASS,
        page_timeout=int(timeout_s * 1000),
        markdown_generator=DefaultMarkdownGenerator(
            content_filter=PruningContentFilter(),
            # Link targets were ~31% of the fetched characters and the model
            # gets its URLs from the search tools (DR-Tulu: ignore_links=True).
            options={"ignore_links": True, "ignore_images": True},
        ),
    )
    try:
        crawler = await _get_crawler()
        result = await crawler.arun(url=url, config=run_config)
    except Exception as e:
        logger.warning(
            "crawl4ai_fetch failed url=%s error=%s: %s", url, type(e).__name__, e
        )
        # the browser may be dead: start a fresh one on the next call
        await close_crawler()
        return f"[fetch_failed: {type(e).__name__}: {e}]"[:max_chars]

    if not result.success:
        logger.warning(
            "crawl4ai_fetch unsuccessful url=%s error=%s", url, result.error_message
        )
        return f"[fetch_failed: {result.error_message}]"[:max_chars]

    text = _page_text(result.markdown)
    if reason := _unusable_reason(text):
        logger.warning("crawl4ai_fetch unusable url=%s reason=%s", url, reason)
        return f"[fetch_failed: {reason}]"[:max_chars]
    if _is_missing_wikipedia_article(url, text):
        logger.info("crawl4ai_fetch no wikipedia article url=%s", url)
        return _NO_WIKI_ARTICLE[:max_chars]
    text = text[:max_chars]
    logger.info("crawl4ai_fetch ok url=%s chars=%d", url, len(text))
    return text


_NO_WIKI_ARTICLE = (
    "[fetch_failed: no Wikipedia article at this URL -- use a URL from "
    "wikipedia_search results instead of guessing one]"
)


def _is_missing_wikipedia_article(url: str, text: str) -> bool:
    """Wikipedia's page for a title that doesn't exist (the model guessed
    the URL -- 123 of v5's 1,308 Wikipedia fetches) only lists sister
    projects; it always carries this sentence."""
    host = urlparse(url).hostname or ""
    return host.endswith("wikipedia.org") and (
        "does not have an article with this exact name" in text
    )
