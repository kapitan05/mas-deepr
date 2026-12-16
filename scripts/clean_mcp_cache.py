"""Remove cached failures and empty results from the MCP tool cache (#9).

Before ``mcp_backend/cache.py::should_cache`` existed, every provider
result was cached forever -- including transient ``"[fetch_failed: ...]"``
markers and empty search lists -- so a one-off browser crash or rate limit
became a permanent miss. This deletes those rows, and blank (whitespace-only)
results. ``--drop-old-fetch`` also deletes every row of the old fetch kinds
the server no longer reads (``mcp_backend/server.py::STALE_FETCH_KINDS``):
``"fetch"`` (raw-markdown boilerplate) and ``"fetch_v2"`` (link URLs kept).

Dry run by default: prints counts per kind and deletes nothing. Run it on
the VM's cache, and on a pulled copy of the R2 one if that is synced back.

Usage:
    uv run python scripts/clean_mcp_cache.py                     # counts only
    uv run python scripts/clean_mcp_cache.py --drop-old-fetch    # counts only
    uv run python scripts/clean_mcp_cache.py --drop-old-fetch --apply
    uv run python scripts/clean_mcp_cache.py --db path/to/cache.sqlite3
"""

import argparse
from pathlib import Path

from mas_deepr.config import get_settings
from mas_deepr.mcp_backend.cache import purge_uncacheable_rows
from mas_deepr.mcp_backend.server import STALE_FETCH_KINDS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db", type=Path, default=None, help="Cache file (default: Settings.cache_db)"
    )
    parser.add_argument(
        "--drop-old-fetch",
        action="store_true",
        help='Also delete every row of the old fetch kinds ("fetch", "fetch_v2")',
    )
    parser.add_argument(
        "--apply", action="store_true", help="Actually delete (default: dry run)"
    )
    args = parser.parse_args(argv)
    db: Path = args.db or get_settings().cache_db
    if not db.exists():
        print(f"no cache at {db}")
        return 1
    counts = purge_uncacheable_rows(
        db,
        drop_kinds=STALE_FETCH_KINDS if args.drop_old_fetch else (),
        apply=args.apply,
    )
    for name, n in sorted(counts.items()):
        print(f"{name:32s} {n}")
    total = sum(counts.values())
    verb = "deleted" if args.apply else "would delete (dry run; pass --apply)"
    print(f"{verb}: {total} rows from {db}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
