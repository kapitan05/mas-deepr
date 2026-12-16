"""Signature-aware cache decorator for MCP provider functions.

The one genuinely-worth-porting idea from DR-Tulu's own
``mcp_backend/cache.py``: bind a call's actual arguments against the
wrapped function's real signature (defaults included) before hashing, so
``search(q="x")`` and ``search("x")`` collide correctly. Everything else
about that file (diskcache, TTL) is deliberately NOT ported -- this reuses
``tools/cache.py::WebCache`` (SQLite) and its documented indefinite-TTL,
cache-forever-for-reproducibility intent, except that failures and empty
results are never stored (``should_cache``).
"""

import functools
import inspect
import json
import sqlite3
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path
from typing import Any, TypeVar

from mas_deepr.tools.cache import WebCache

F = TypeVar("F", bound=Callable[..., Awaitable[Any]])


# Failure markers providers return as normal strings (crawl4ai_fetch's
# never-raise convention) -- mostly transient (browser crashes, timeouts).
_FAILURE_PREFIXES = ("[fetch_failed",)


def should_cache(result: Any) -> bool:
    """Whether a provider result is worth keeping forever (#9).

    Not cached: ``"[fetch_failed..."`` strings (transient failures used to
    become permanent), whitespace-only strings (blank pages) and empty lists
    (an empty search is often a provider hiccup or rate limit, and caching
    it pins the miss). Everything else is cached exactly as before."""
    if isinstance(result, str) and (
        result.startswith(_FAILURE_PREFIXES) or not result.strip()
    ):
        return False
    return not (isinstance(result, list) and not result)


def cached(kind: str, cache: WebCache) -> Callable[[F], F]:
    """Decorator: cache an async provider function's result in ``cache``,
    keyed by ``kind`` + its bound arguments (signature-normalized)."""

    def decorator(func: F) -> F:
        sig = inspect.signature(func)

        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            bound = sig.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            key = cache.make_key(kind, **bound.arguments)
            hit = cache.get(key)
            if hit is not None:
                return hit["value"]
            result = await func(*args, **kwargs)
            if should_cache(result):
                cache.set(key, kind, {"value": result})
            return result

        return wrapper  # type: ignore[return-value]

    return decorator


def purge_uncacheable_rows(
    db_path: Path, *, drop_kinds: Iterable[str] = (), apply: bool = False
) -> dict[str, int]:
    """One-off clean-up for caches written before ``should_cache`` (#9).

    Counts rows whose stored value ``should_cache`` would now reject
    (``"<kind>:failure"`` / ``"<kind>:empty_list"``), plus every row of each
    kind in ``drop_kinds`` (e.g. the stale ``"fetch"`` kind, #6). Deletes
    them only when ``apply`` is True; returns the counts either way.
    """
    drop = set(drop_kinds)
    counts: Counter[str] = Counter()
    doomed: list[str] = []
    conn = sqlite3.connect(db_path, timeout=30)
    try:
        for key, kind, payload in conn.execute(
            "SELECT key, kind, payload FROM http_cache"
        ):
            if kind in drop:
                counts[kind] += 1
                doomed.append(key)
                continue
            value = json.loads(payload).get("value")
            if should_cache(value):
                continue
            reason = "empty_list" if isinstance(value, list) else "failure"
            counts[f"{kind}:{reason}"] += 1
            doomed.append(key)
        if apply and doomed:
            conn.executemany(
                "DELETE FROM http_cache WHERE key = ?", [(k,) for k in doomed]
            )
            conn.commit()
    finally:
        conn.close()
    return dict(counts)
