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
async def test_fetch_failure_is_not_cached(tmp_path: Path) -> None:
    """A transient ``[fetch_failed: ...]`` must not become permanent."""
    results = iter(["[fetch_failed: TimeoutError: slow]", "# page", "# other"])
    cache = WebCache(tmp_path / "cache.sqlite3")

    @cached("fetch", cache)
    async def fake_fetch(url: str) -> str:
        return next(results)

    assert (await fake_fetch("u")).startswith("[fetch_failed:")
    assert await fake_fetch("u") == "# page"  # retried, not served from cache
    assert await fake_fetch("u") == "# page"  # success is cached


@pytest.mark.asyncio
async def test_cached_key_params_ignores_partial_config_and_secrets(
    tmp_path: Path,
) -> None:
    """Changing api_key/rate_per_sec/base_url/openalex_api_key on partial wrappers
    must still hit the same cached entry when key_params excludes them."""
    import functools

    cache = WebCache(tmp_path / "cache.sqlite3")
    calls: list[str] = []

    async def raw_s2(
        query: str,
        *,
        max_results: int = 5,
        api_key: str | None = None,
        rate_per_sec: float = 0.9,
        attempts: int = 2,
        fallback: str = "openalex",
        openalex_api_key: str | None = None,
    ) -> list[str]:
        calls.append(f"{query}:{api_key}:{rate_per_sec}:{attempts}:{openalex_api_key}")
        return [f"paper:{query}"]

    first = cached("s2", cache, key_params=("query", "max_results"))(
        functools.partial(
            raw_s2,
            api_key="key-1",
            rate_per_sec=0.9,
            attempts=2,
            fallback="openalex",
            openalex_api_key="oa-1",
        )
    )
    second = cached("s2", cache, key_params=("query", "max_results"))(
        functools.partial(
            raw_s2,
            api_key="key-2",
            rate_per_sec=0.5,
            attempts=4,
            fallback="none",
            openalex_api_key=None,
        )
    )

    assert await first("transformers", max_results=3) == ["paper:transformers"]
    assert await second(query="transformers", max_results=3) == ["paper:transformers"]
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_cached_fetch_ignores_timeout_but_keeps_max_chars(
    tmp_path: Path,
) -> None:
    cache = WebCache(tmp_path / "cache.sqlite3")
    calls: list[tuple[str, float, int]] = []

    @cached("fetch", cache, key_params=("url", "max_chars"))
    async def fake_fetch(url: str, *, timeout_s: float, max_chars: int) -> str:
        calls.append((url, timeout_s, max_chars))
        return f"content-{max_chars}"

    assert await fake_fetch("https://x.test", timeout_s=10.0, max_chars=500) == (
        "content-500"
    )
    assert await fake_fetch("https://x.test", timeout_s=30.0, max_chars=500) == (
        "content-500"
    )
    assert await fake_fetch("https://x.test", timeout_s=30.0, max_chars=1000) == (
        "content-1000"
    )
    assert len(calls) == 2


def test_cached_unknown_key_params_raises(tmp_path: Path) -> None:
    cache = WebCache(tmp_path / "cache.sqlite3")
    with pytest.raises(ValueError, match="unknown key_params"):

        @cached("search", cache, key_params=("query", "nonexistent"))
        async def fake_search(query: str) -> list[str]:
            return [query]
