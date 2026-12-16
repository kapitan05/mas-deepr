"""Tests for the primary fetch provider (Crawl4AI). Mocks
``AsyncWebCrawler`` -- these must not require a real Playwright/Chromium
install to run."""

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from mas_deepr.mcp_backend.providers.crawl4ai_fetch import fetch


class _FakeResult:
    def __init__(
        self, *, success: bool, markdown: str = "", error_message: str = ""
    ) -> None:
        self.success = success
        self.markdown = markdown
        self.error_message = error_message


def _fake_crawler(result: _FakeResult) -> Any:
    crawler = AsyncMock()
    crawler.arun = AsyncMock(return_value=result)
    crawler.__aenter__ = AsyncMock(return_value=crawler)
    crawler.__aexit__ = AsyncMock(return_value=False)
    return crawler


@pytest.mark.asyncio
async def test_fetch_extracts_markdown() -> None:
    result = _FakeResult(success=True, markdown="Hello world, article body.")
    with patch(
        "mas_deepr.mcp_backend.providers.crawl4ai_fetch.AsyncWebCrawler",
        return_value=_fake_crawler(result),
    ):
        text = await fetch("http://example.com", timeout_s=5.0, max_chars=1000)

    assert "Hello world" in text


@pytest.mark.asyncio
async def test_fetch_truncates_to_max_chars() -> None:
    result = _FakeResult(success=True, markdown="word " * 500)
    with patch(
        "mas_deepr.mcp_backend.providers.crawl4ai_fetch.AsyncWebCrawler",
        return_value=_fake_crawler(result),
    ):
        text = await fetch("http://x.com", timeout_s=5.0, max_chars=50)

    assert len(text) <= 50


@pytest.mark.asyncio
async def test_fetch_unsuccessful_result_does_not_raise() -> None:
    result = _FakeResult(success=False, error_message="404 not found")
    with patch(
        "mas_deepr.mcp_backend.providers.crawl4ai_fetch.AsyncWebCrawler",
        return_value=_fake_crawler(result),
    ):
        text = await fetch("http://x.com", timeout_s=5.0, max_chars=100)

    assert "fetch_failed" in text


@pytest.mark.asyncio
async def test_fetch_exception_does_not_raise() -> None:
    crawler = AsyncMock()
    crawler.__aenter__ = AsyncMock(side_effect=RuntimeError("boom"))
    with patch(
        "mas_deepr.mcp_backend.providers.crawl4ai_fetch.AsyncWebCrawler",
        return_value=crawler,
    ):
        text = await fetch("http://x.com", timeout_s=5.0, max_chars=100)

    assert "fetch_failed" in text


class _FakeMarkdown:
    """crawl4ai's MarkdownGenerationResult: str() is raw_markdown, the
    PruningContentFilter output is .fit_markdown."""

    def __init__(self, raw_markdown: str, fit_markdown: str) -> None:
        self.raw_markdown = raw_markdown
        self.fit_markdown = fit_markdown

    def __str__(self) -> str:
        return self.raw_markdown


async def _fetch_with(
    markdown: Any, *, max_chars: int = 1000, url: str = "http://x.com"
) -> str:
    result = _FakeResult(success=True)
    result.markdown = markdown
    with patch(
        "mas_deepr.mcp_backend.providers.crawl4ai_fetch.AsyncWebCrawler",
        return_value=_fake_crawler(result),
    ):
        return await fetch(url, timeout_s=5.0, max_chars=max_chars)


@pytest.mark.asyncio
async def test_fetch_prefers_pruned_fit_markdown_over_raw() -> None:
    """#6: str(result.markdown) is the raw page -- nav/boilerplate first --
    so the pruning filter's output was thrown away."""
    text = await _fetch_with(_FakeMarkdown("NAV MENU boilerplate", "Article body."))
    assert text == "Article body."


@pytest.mark.asyncio
async def test_fetch_falls_back_to_raw_markdown_when_fit_is_empty() -> None:
    text = await _fetch_with(_FakeMarkdown("Raw page text.", ""))
    assert text == "Raw page text."


@pytest.mark.asyncio
async def test_fetch_none_markdown_is_a_failure_marker_not_none() -> None:
    assert await _fetch_with(None) == "[fetch_failed: empty page]"


@pytest.mark.asyncio
async def test_fetch_empty_markdown_is_a_failure_marker() -> None:
    assert await _fetch_with(_FakeMarkdown("", "")) == "[fetch_failed: empty page]"


# --- link stripping, blank pages, missing Wikipedia articles ---------------

# Real crawl4ai fit_markdown from v5 training rollouts (shortened).
_WIKI_MD = (
    "[Jump to content](https://en.wikipedia.org/wiki/Bentley_Crewe#bodyContent)\n"
    "From Wikipedia, the free encyclopedia\n"
    "| [ [Wikimedia](https://foundation.wikimedia.org/wiki/Maps_Terms_of_Use) | "
    "\u00a9 [OpenStreetMap](https://www.openstreetmap.org/copyright) ]"
    '(https://en.wikipedia.org/wiki/Bentley_Crewe#/map/0 "Show in full screen") |\n'
    "![Crewe works](https://upload.wikimedia.org/x/Crewe.jpg)\n"
    "**Bentley Crewe** is the head office of [Bentley](https://en.wikipedia.org/"
    'wiki/Bentley "Bentley") in [Crewe](https://en.wikipedia.org/wiki/Crewe_\\(town\\)'
    ' "Crewe \\(town\\)").[[note 1]](https://en.wikipedia.org/wiki/Bentley_Crewe'
    "#cite_note-5) Built in 1938.[]\n"
    '  * [James "Jammer" Lyman](https://en.wikipedia.org/wiki/James_"Jammer"_Lyman '
    '"James "Jammer" Lyman")\n'
    "Icelandic: [[pj\u0153r\u0325k \u02c8kv\u028f\u00f0m\u028fnts\u02cctouht"
    "\u026ar\u0325]](https://en.wikipedia.org/wiki/Help:IPA/Icelandic "
    '"Help:IPA/Icelandic")\n'
)


def test_strip_links_keeps_anchor_text_and_drops_urls() -> None:
    """Half of every fetched Wikipedia page was link markup
    (``[NA](https://... "North America")``), crowding the article out of
    the 8,000-char budget."""
    from mas_deepr.mcp_backend.providers.crawl4ai_fetch import strip_links

    out = strip_links(_WIKI_MD)
    assert "http" not in out
    assert "](" not in out
    assert "Jump to content" in out
    assert "| [ Wikimedia | \u00a9 OpenStreetMap ] |" in out or (
        "Wikimedia | \u00a9 OpenStreetMap" in out
    )
    assert "Crewe works" not in out  # images dropped
    assert (
        "**Bentley Crewe** is the head office of Bentley in Crewe. Built in 1938.\n"
        in out
    )
    assert '  * James "Jammer" Lyman\n' in out
    assert "note 1" not in out  # footnote markers dropped
    assert "[]" not in out


@pytest.mark.asyncio
async def test_links_are_stripped_before_truncation() -> None:
    """Stripping after the cut would only shorten the result; stripping
    first lets more article text fit into max_chars."""
    nav = "".join(
        f"[Item {i}](https://en.wikipedia.org/wiki/Some_Long_Article_Name_{i} "
        f'"Some Long Article Name {i}")\n'
        for i in range(30)
    )
    text = await _fetch_with(_FakeMarkdown(nav, nav + "ARTICLE BODY"), max_chars=1000)
    assert text.endswith("ARTICLE BODY")


@pytest.mark.asyncio
@pytest.mark.parametrize("blank", ["\n\n  \n", "[](https://x.org/a)\n []"])
async def test_blank_page_is_a_failure_marker(blank: str) -> None:
    """53 v5 fetches (49 of them IMDb) returned whitespace, which passed the
    old emptiness check as a successful page -- and was cached."""
    text = await _fetch_with(_FakeMarkdown(blank, blank))
    assert text == "[fetch_failed: empty page]"


@pytest.mark.asyncio
async def test_missing_wikipedia_article_says_so() -> None:
    """123 v5 fetches went to Wikipedia URLs the model made up; the page
    then just listed sister projects. Say plainly there is no article."""
    page = (
        "From Wikipedia, the free encyclopedia\nLook for **Warlocked (game)** on "
        "one of Wikipedia's sister projects\n**Wikipedia does not have an article "
        "with this exact name.** Please search for Warlocked (game) in Wikipedia."
    )
    text = await _fetch_with(
        _FakeMarkdown(page, page), url="https://en.wikipedia.org/wiki/Warlocked_(game)"
    )
    assert text.startswith("[fetch_failed: no Wikipedia article at this URL")
    assert "wikipedia_search" in text


@pytest.mark.asyncio
async def test_missing_article_phrase_on_other_sites_is_left_alone() -> None:
    page = "Wikipedia does not have an article with this exact name, says this blog."
    text = await _fetch_with(
        _FakeMarkdown(page, page), url="https://blog.example.com/x"
    )
    assert text == page
