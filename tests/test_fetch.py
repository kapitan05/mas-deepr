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


async def _fetch_with(markdown: Any) -> str:
    result = _FakeResult(success=True)
    result.markdown = markdown
    with patch(
        "mas_deepr.mcp_backend.providers.crawl4ai_fetch.AsyncWebCrawler",
        return_value=_fake_crawler(result),
    ):
        return await fetch("http://x.com", timeout_s=5.0, max_chars=1000)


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
