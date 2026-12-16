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
@pytest.mark.parametrize("old_kind", ["fetch", "fetch_v2"])
async def test_fetch_page_ignores_rows_cached_by_the_old_fetch_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, old_kind: str
) -> None:
    """Rows under "fetch" hold raw-markdown boilerplate (#6) and rows under
    "fetch_v2" still hold link URLs, truncated before stripping -- the
    current fetch must use a new kind so neither is served again."""
    from mas_deepr.config import Settings
    from mas_deepr.mcp_backend import build_server
    from mas_deepr.mcp_backend.providers import crawl4ai_fetch
    from mas_deepr.tools.cache import WebCache

    async def fake_fetch(url: str, *, timeout_s: float, max_chars: int) -> str:
        return "fresh article body"

    monkeypatch.setattr(crawl4ai_fetch, "fetch", fake_fetch)
    db = tmp_path / "cache.sqlite3"
    cache = WebCache(db)
    old_key = cache.make_key(old_kind, url="http://x", timeout_s=20.0, max_chars=8000)
    cache.set(old_key, old_kind, {"value": "OLD BOILERPLATE"})

    settings = Settings(
        data_dir=tmp_path / "data",
        runs_dir=tmp_path / "runs",
        cache_db=db,
        searxng_base_url="http://searxng.invalid",
    )
    async with Client(build_server(settings)) as client:
        result = await client.call_tool("fetch_page", {"url": "http://x"})
    assert result.data == "fresh article body"


def test_clean_up_drops_every_stale_fetch_kind() -> None:
    from mas_deepr.mcp_backend.server import FETCH_CACHE_KIND, STALE_FETCH_KINDS

    assert FETCH_CACHE_KIND == "fetch_v3"
    assert STALE_FETCH_KINDS == ("fetch", "fetch_v2")
    script = Path(__file__).resolve().parents[1] / "scripts" / "clean_mcp_cache.py"
    assert "drop_kinds=STALE_FETCH_KINDS if args.drop_old_fetch" in script.read_text()
