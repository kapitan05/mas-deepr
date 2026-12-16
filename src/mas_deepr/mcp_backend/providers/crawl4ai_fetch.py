"""Primary fetch: Crawl4AI, a free, self-hosted, Playwright-based crawler.

Replaces the plain httpx+trafilatura fetch outright -- same $0 marginal
cost, but handles JS-rendered pages plain httpx silently can't (no JS
execution), and Crawl4AI's pruning filter gives better signal-to-noise on
long pages than trafilatura's extraction alone.

Requires ``crawl4ai-setup`` (installs a Playwright/Chromium binary)
wherever the MCP server process runs -- a deploy-time step, not something
``uv sync`` provides on its own (see docs/running-phase-1.md).
"""

import logging
import re
from urllib.parse import urlparse

from crawl4ai import AsyncWebCrawler, BrowserConfig, CacheMode, CrawlerRunConfig
from crawl4ai.content_filter_strategy import PruningContentFilter
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator

logger = logging.getLogger(__name__)

_BROWSER_CONFIG = BrowserConfig(headless=True, verbose=False)


async def fetch(url: str, *, timeout_s: float, max_chars: int) -> str:
    """Fetch a URL via a headless browser and return cleaned markdown text,
    truncated to ``max_chars``.

    Never raises -- a failed fetch (bad URL, timeout, render error) returns
    an inline ``"[fetch_failed: ...]"`` marker, mirroring the convention
    the pre-MCP ``tools/fetch.py`` already established, so one bad URL
    doesn't abort the agent loop.
    """
    run_config = CrawlerRunConfig(
        # caching is mcp_backend/cache.py's job, not crawl4ai's
        cache_mode=CacheMode.BYPASS,
        page_timeout=int(timeout_s * 1000),
        markdown_generator=DefaultMarkdownGenerator(
            content_filter=PruningContentFilter()
        ),
    )
    try:
        async with AsyncWebCrawler(config=_BROWSER_CONFIG) as crawler:
            result = await crawler.arun(url=url, config=run_config)
    except Exception as e:
        logger.warning(
            "crawl4ai_fetch failed url=%s error=%s: %s", url, type(e).__name__, e
        )
        return f"[fetch_failed: {type(e).__name__}: {e}]"[:max_chars]

    if not result.success:
        logger.warning(
            "crawl4ai_fetch unsuccessful url=%s error=%s", url, result.error_message
        )
        return f"[fetch_failed: {result.error_message}]"[:max_chars]

    # Links stripped BEFORE the cut, so the freed space holds article text.
    text = strip_links(_markdown_text(result.markdown))
    if not text.strip():
        # Whitespace-only used to pass as a successful page (and be cached).
        logger.warning("crawl4ai_fetch empty page url=%s", url)
        return "[fetch_failed: empty page]"[:max_chars]
    if _is_missing_wikipedia_article(url, text):
        logger.info("crawl4ai_fetch no wikipedia article url=%s", url)
        return _NO_WIKI_ARTICLE[:max_chars]
    text = text[:max_chars]
    logger.info("crawl4ai_fetch ok url=%s chars=%d", url, len(text))
    return text


# Markdown link parts. URLs may hold escaped characters (``\(``) and one
# level of parentheses (``Crewe_(town)``); titles may hold unescaped quotes.
_URL = r"(?:[^()\s\\]|\\.|\((?:[^()\s\\]|\\.)*\))*"
_TITLE = r'(?:\s+"[^\n]*?")?'
_IMAGE = re.compile(r"!\[[^\]]*\]\(" + _URL + _TITLE + r"\)")
# Wikipedia footnote markers: [[1]](url#cite_note-1), [[note 1]](...).
_FOOTNOTE = re.compile(r"\[\[[^\[\]\n]{1,24}\]\]\(" + _URL + _TITLE + r"\)")
# [text](url "title"); text may contain one level of [...] -- which is how
# links nested in link text (Wikipedia map captions) look before the inner
# ones are stripped on the next pass.
_LINK = re.compile(r"\[((?:[^\[\]\\]|\\.|\[[^\[\]]*\])*)\]\(" + _URL + _TITLE + r"\)")
_EMPTY_BRACKETS = re.compile(r"\[\s*\]")


def strip_links(markdown: str) -> str:
    """Markdown with link URLs removed, link text kept; images and
    footnote markers dropped.

    Checked against v5's 1,579 real fetch results: link markup was about
    half of every Wikipedia result (median 8,000 chars -> about 4,000 after
    stripping, with the same article text), crowding the article out of
    ``max_chars``."""
    markdown = _IMAGE.sub("", markdown)
    markdown = _FOOTNOTE.sub("", markdown)
    for _ in range(3):  # nested links: the inner ones go on the next pass
        stripped = _LINK.sub(r"\1", markdown)
        if stripped == markdown:
            break
        markdown = stripped
    return _EMPTY_BRACKETS.sub("", markdown)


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


def _markdown_text(markdown: object) -> str:
    """The pruned page text: ``fit_markdown`` (PruningContentFilter's
    output), falling back to ``raw_markdown``. ``str(result.markdown)`` is
    the raw page -- nav menus and boilerplate first -- so on long pages the
    article body never made it into ``max_chars`` (#6). None/empty -> "".
    """
    if markdown is None:
        return ""
    fit = getattr(markdown, "fit_markdown", None)
    if fit:
        return str(fit)
    raw = getattr(markdown, "raw_markdown", None)
    if raw:
        return str(raw)
    return markdown if isinstance(markdown, str) else ""
