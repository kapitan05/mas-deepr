"""``mcp_backend/cache.py``'s signature-aware ``@cached`` decorator,
tested in isolation against a fake async provider function -- not through
the server, so there's no functools.partial-binding-timing subtlety to
worry about (see test_mcp_server.py's docstring)."""

from pathlib import Path

import pytest

from mas_deepr.mcp_backend.cache import cached
from mas_deepr.tools.cache import WebCache


@pytest.mark.asyncio
async def test_cached_hits_backend_once_then_serves_from_cache(
    tmp_path: Path,
) -> None:
    calls = []
    cache = WebCache(tmp_path / "cache.sqlite3")

    @cached("search", cache)
    async def fake_search(query: str, *, max_results: int) -> list[str]:
        calls.append(query)
        return [f"hit for {query}"]

    r1 = await fake_search("france", max_results=2)
    r2 = await fake_search("france", max_results=2)

    assert len(calls) == 1
    assert r1 == r2 == ["hit for france"]


@pytest.mark.asyncio
async def test_cached_key_is_signature_normalized(tmp_path: Path) -> None:
    """Positional and keyword calls with the same effective arguments (and
    the same defaults applied) must collide on one cache key."""
    calls = []
    cache = WebCache(tmp_path / "cache.sqlite3")

    @cached("search", cache)
    async def fake_search(query: str, *, max_results: int = 5) -> list[str]:
        calls.append(query)
        return [query]

    await fake_search("q", max_results=5)
    await fake_search(query="q")  # same effective call: max_results defaults to 5

    assert len(calls) == 1


@pytest.mark.asyncio
async def test_cached_distinguishes_different_arguments(tmp_path: Path) -> None:
    calls = []
    cache = WebCache(tmp_path / "cache.sqlite3")

    @cached("search", cache)
    async def fake_search(query: str, *, max_results: int) -> list[str]:
        calls.append((query, max_results))
        return [query]

    await fake_search("q", max_results=2)
    await fake_search("q", max_results=3)

    assert len(calls) == 2


@pytest.mark.asyncio
async def test_failed_fetch_is_not_cached(tmp_path: Path) -> None:
    """#9: a transient "[fetch_failed: ...]" used to be cached forever."""
    cache = WebCache(tmp_path / "cache.sqlite3")
    replies = iter(["[fetch_failed: Unexpected error in _crawl_web]", "page text"])

    @cached("fetch_v2", cache)
    async def fake_fetch(url: str) -> str:
        return next(replies)

    assert (await fake_fetch("http://x")).startswith("[fetch_failed")
    assert await fake_fetch("http://x") == "page text"
    assert await fake_fetch("http://x") == "page text"  # success IS cached


@pytest.mark.asyncio
async def test_empty_list_is_not_cached_but_non_empty_is(tmp_path: Path) -> None:
    cache = WebCache(tmp_path / "cache.sqlite3")
    calls: list[str] = []

    @cached("wikipedia", cache)
    async def fake_search(query: str) -> list[str]:
        calls.append(query)
        return [] if query == "empty" else [f"hit {query}"]

    await fake_search("empty")
    await fake_search("empty")
    await fake_search("full")
    await fake_search("full")
    assert calls == ["empty", "empty", "full"]


def test_purge_counts_then_deletes_failures_empty_lists_and_old_fetch(
    tmp_path: Path,
) -> None:
    """#9 one-off clean-up: dry run only counts; apply deletes exactly the
    failure / empty-list rows (and, opted in, the stale "fetch" kind)."""
    from mas_deepr.mcp_backend.cache import purge_uncacheable_rows

    db = tmp_path / "cache.sqlite3"
    cache = WebCache(db)
    rows = {
        "a": ("fetch_v2", "[fetch_failed: timeout]"),
        "b": ("fetch_v2", "good page"),
        "c": ("wikipedia", []),
        "d": ("wikipedia", [{"title": "Paris"}]),
        "e": ("fetch", "old boilerplate"),
    }
    for key, (kind, value) in rows.items():
        cache.set(key, kind, {"value": value})

    counts = purge_uncacheable_rows(db, drop_kinds=("fetch",), apply=False)
    assert counts == {"fetch_v2:failure": 1, "wikipedia:empty_list": 1, "fetch": 1}
    assert all(cache.get(k) is not None for k in rows)  # dry run deleted nothing

    purge_uncacheable_rows(db, drop_kinds=("fetch",), apply=True)
    assert {k for k in rows if cache.get(k) is not None} == {"b", "d"}


def test_whitespace_only_result_is_not_cached() -> None:
    """A blank page that slipped through as "\n\n" used to be cached as a
    success; the clean-up must also find such rows."""
    from mas_deepr.mcp_backend.cache import should_cache

    assert should_cache("\n \n") is False
    assert should_cache("text") is True
