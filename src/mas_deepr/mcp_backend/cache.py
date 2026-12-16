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
from collections.abc import Awaitable, Callable, Collection, Iterable
from pathlib import Path
from typing import Any, TypeVar

from mas_deepr.tools.cache import WebCache

F = TypeVar("F", bound=Callable[..., Awaitable[Any]])

# Providers that never raise return these inline on failure. Caching one
# would turn a transient error (timeout, Cloudflare page, 5xx) into a
# permanent answer for that URL/query in every later run.
FAILURE_PREFIXES = ("[fetch_failed:",)


def is_failure(result: object) -> bool:
    return isinstance(result, str) and result.startswith(FAILURE_PREFIXES)


def should_cache(result: Any) -> bool:
    """Whether a provider result is worth keeping forever (#9).

    Not cached: failure markers (``is_failure`` -- transient failures used
    to become permanent), whitespace-only strings (blank pages) and empty
    lists (an empty search is often a provider hiccup or rate limit, and
    caching it pins the miss). Everything else is cached exactly as before."""
    if is_failure(result) or (isinstance(result, str) and not result.strip()):
        return False
    return not (isinstance(result, list) and not result)


def cached(
    kind: str,
    cache: WebCache,
    *,
    key_params: Collection[str] | None = None,
) -> Callable[[F], F]:
    """Decorator: cache an async provider function's result in ``cache``,
    keyed by ``kind`` + its bound arguments (signature-normalized).

    When ``key_params`` is set, only those parameter names are hashed into the
    cache key -- operational/secret bindings on a ``functools.partial`` (such
    as ``api_key``, ``base_url``, ``rate_per_sec``, ``timeout_s``) must be
    excluded so rotating keys or tuning limits does not invalidate the cache.
    """

    def decorator(func: F) -> F:
        sig = inspect.signature(func)
        has_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        allowed: frozenset[str] | None = None
        if key_params is not None:
            allowed = frozenset(key_params)
            if not has_varkw:
                unknown = allowed - set(sig.parameters)
                if unknown:
                    raise ValueError(
                        f"cached({kind!r}): unknown key_params {sorted(unknown)}"
                    )

        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            bound = sig.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            if allowed is None:
                params: dict[str, Any] = dict(bound.arguments)
            elif has_varkw:
                params = {}
                for k, v in bound.arguments.items():
                    param = sig.parameters.get(k)
                    if k in allowed or (
                        param is not None
                        and param.kind == inspect.Parameter.VAR_POSITIONAL
                    ):
                        params[k] = v
                    elif (
                        param is not None
                        and param.kind == inspect.Parameter.VAR_KEYWORD
                    ):
                        params.update(
                            {kw_k: kw_v for kw_k, kw_v in v.items() if kw_k in allowed}
                        )
            else:
                params = {k: v for k, v in bound.arguments.items() if k in allowed}
            key = cache.make_key(kind, **params)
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
