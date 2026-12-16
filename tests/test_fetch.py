"""Tests for the primary fetch provider (Crawl4AI). Mocks
``AsyncWebCrawler`` -- these must not require a real Playwright/Chromium
install to run."""

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from mas_deepr.mcp_backend.providers import crawl4ai_fetch
from mas_deepr.mcp_backend.providers.crawl4ai_fetch import fetch


@pytest.fixture(autouse=True)
def _fresh_crawler() -> Any:
    """The shared browser is module state; each test starts without one."""
    crawl4ai_fetch._crawler = None
    yield
    crawl4ai_fetch._crawler = None


class _FakeMarkdown:
    def __init__(self, raw: str, fit: str) -> None:
        self.raw_markdown = raw
        self.fit_markdown = fit

    def __str__(self) -> str:
        return self.raw_markdown


class _FakeResult:
    def __init__(
        self, *, success: bool, markdown: Any = "", error_message: str = ""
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


@pytest.mark.asyncio
async def test_fetch_prefers_pruned_fit_markdown() -> None:
    md = _FakeMarkdown(raw="nav menu footer ads " * 50 + "article", fit="article")
    with patch(
        "mas_deepr.mcp_backend.providers.crawl4ai_fetch.AsyncWebCrawler",
        return_value=_fake_crawler(_FakeResult(success=True, markdown=md)),
    ):
        text = await fetch("http://x.com", timeout_s=5.0, max_chars=10_000)

    assert text == "article"


@pytest.mark.asyncio
async def test_fetch_falls_back_to_raw_when_pruning_empty() -> None:
    md = _FakeMarkdown(raw="short page body", fit="  ")
    with patch(
        "mas_deepr.mcp_backend.providers.crawl4ai_fetch.AsyncWebCrawler",
        return_value=_fake_crawler(_FakeResult(success=True, markdown=md)),
    ):
        text = await fetch("http://x.com", timeout_s=5.0, max_chars=10_000)

    assert text == "short page body"


@pytest.mark.asyncio
async def test_fetch_reuses_one_browser_across_calls() -> None:
    crawler = _fake_crawler(_FakeResult(success=True, markdown="body"))
    with patch(
        "mas_deepr.mcp_backend.providers.crawl4ai_fetch.AsyncWebCrawler",
        return_value=crawler,
    ) as cls:
        await fetch("http://a.com", timeout_s=5.0, max_chars=100)
        await fetch("http://b.com", timeout_s=5.0, max_chars=100)

    assert cls.call_count == 1
    assert crawler.__aenter__.await_count == 1
    assert crawler.arun.await_count == 2


@pytest.mark.asyncio
async def test_fetch_restarts_browser_after_crash() -> None:
    dead = _fake_crawler(_FakeResult(success=True))
    dead.arun = AsyncMock(side_effect=RuntimeError("browser closed"))
    alive = _fake_crawler(_FakeResult(success=True, markdown="ok"))
    with patch(
        "mas_deepr.mcp_backend.providers.crawl4ai_fetch.AsyncWebCrawler",
        side_effect=[dead, alive],
    ):
        first = await fetch("http://a.com", timeout_s=5.0, max_chars=100)
        second = await fetch("http://b.com", timeout_s=5.0, max_chars=100)

    assert "fetch_failed" in first
    assert dead.__aexit__.await_count == 1
    assert second == "ok"


@pytest.mark.asyncio
async def test_fetch_drops_link_targets() -> None:
    crawler = _fake_crawler(_FakeResult(success=True, markdown="body"))
    with patch(
        "mas_deepr.mcp_backend.providers.crawl4ai_fetch.AsyncWebCrawler",
        return_value=crawler,
    ):
        await fetch("http://a.com", timeout_s=5.0, max_chars=100)

    generator = crawler.arun.await_args.kwargs["config"].markdown_generator
    html = "<p>" + "Runcie was born in " * 20 + '<a href="/wiki/Birkenhead">B</a></p>'
    md = generator.generate_markdown(html, base_url="https://x.org", citations=False)
    assert "Runcie was born" in md.raw_markdown
    assert "/wiki/Birkenhead" not in md.raw_markdown + md.fit_markdown


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("page", "reason"),
    [
        ("\n", "empty page"),
        (
            "Checking your browser before accessing pmc.ncbi.nlm.nih.gov ...\n"
            "Click here if you are not automatically redirected after 5 seconds.",
            "blocked by bot check",
        ),
    ],
)
async def test_fetch_reports_unusable_page_as_failure(page: str, reason: str) -> None:
    with patch(
        "mas_deepr.mcp_backend.providers.crawl4ai_fetch.AsyncWebCrawler",
        return_value=_fake_crawler(_FakeResult(success=True, markdown=page)),
    ):
        text = await fetch("http://x.com", timeout_s=5.0, max_chars=100)

    assert text == f"[fetch_failed: {reason}]"


@pytest.mark.asyncio
async def test_fetch_keeps_article_that_mentions_captcha() -> None:
    page = "A CAPTCHA is a challenge-response test. " * 50
    with patch(
        "mas_deepr.mcp_backend.providers.crawl4ai_fetch.AsyncWebCrawler",
        return_value=_fake_crawler(_FakeResult(success=True, markdown=page)),
    ):
        text = await fetch("http://x.com", timeout_s=5.0, max_chars=5000)

    assert text == page
