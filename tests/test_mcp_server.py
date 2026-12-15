"""Server-level tests: tool registration, via an in-process
``fastmcp.Client`` (see ``conftest.py::mcp_test_client`` -- no subprocess,
no network to a real SearXNG/Crawl4AI/Semantic Scholar/PubMed instance).

Caching behavior is tested directly against ``mcp_backend/cache.py`` in
``test_mcp_cache.py`` instead of through the server: ``build_server``
binds each provider function via ``functools.partial`` at server-build
time, so monkeypatching a provider module's function *after* the server
is built (i.e. inside a test using the ``mcp_test_client`` fixture)
wouldn't actually intercept the call -- the cache decorator already holds
a direct reference to the original function.
"""

from pathlib import Path

import pytest
from fastmcp import Client


@pytest.mark.asyncio
async def test_server_registers_all_six_tools(mcp_test_client: Client) -> None:
    tools = await mcp_test_client.list_tools()
    names = {t.name for t in tools}
    assert names == {
        "web_search",
        "fetch_page",
        "wikipedia_search",
        "semantic_scholar_search",
        "pubmed_search",
        "tavily_search",
    }


@pytest.mark.asyncio
async def test_unknown_tool_call_is_not_a_crash(mcp_test_client: Client) -> None:
    result = await mcp_test_client.call_tool(
        "not_a_real_tool", {"query": "x"}, raise_on_error=False
    )
    assert result.is_error


@pytest.mark.asyncio
async def test_fetch_page_ignores_rows_cached_by_the_old_fetch_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#6: rows cached under kind "fetch" hold raw-markdown boilerplate; the
    fixed fetch must use a new kind so those are never served again."""
    from mas_deepr.config import Settings
    from mas_deepr.mcp_backend import build_server
    from mas_deepr.mcp_backend.providers import crawl4ai_fetch
    from mas_deepr.tools.cache import WebCache

    async def fake_fetch(url: str, *, timeout_s: float, max_chars: int) -> str:
        return "fresh article body"

    monkeypatch.setattr(crawl4ai_fetch, "fetch", fake_fetch)
    db = tmp_path / "cache.sqlite3"
    cache = WebCache(db)
    old_key = cache.make_key("fetch", url="http://x", timeout_s=20.0, max_chars=8000)
    cache.set(old_key, "fetch", {"value": "OLD BOILERPLATE"})

    settings = Settings(
        data_dir=tmp_path / "data",
        runs_dir=tmp_path / "runs",
        cache_db=db,
        searxng_base_url="http://searxng.invalid",
    )
    async with Client(build_server(settings)) as client:
        result = await client.call_tool("fetch_page", {"url": "http://x"})
    assert result.data == "fresh article body"
