"""Deterministic stratified sampling for benchmark evaluation subsets."""

import random
from collections import defaultdict
from collections.abc import Callable, Sequence


def sample_items[T](
    items: Sequence[T],
    *,
    limit: int | None,
    seed: int | None = None,
    stratum: Callable[[T], str] | None = None,
) -> list[T]:
    """Select up to ``limit`` items deterministically.

    When ``seed is None``, preserves legacy prefix slicing (``items[:limit]``).
    When ``seed`` is set and ``stratum`` is given, draws a stratified sample
    using largest-remainder proportional allocation across strata, shuffled
    with ``random.Random(seed)``.
    """
    if limit is None or limit >= len(items):
        return list(items)
    if limit <= 0:
        return []
    if seed is None:
        return list(items[:limit])

    rng = random.Random(seed)
    if stratum is None:
        pool = list(items)
        rng.shuffle(pool)
        return pool[:limit]

    groups: defaultdict[str, list[T]] = defaultdict(list)
    for item in items:
        groups[stratum(item)].append(item)

    keys = sorted(groups)
    for k in keys:
        rng.shuffle(groups[k])

    total = len(items)
    quotas = {k: (limit * len(groups[k])) / total for k in keys}
    take = {k: int(q) for k, q in quotas.items()}
    remainder = limit - sum(take.values())
    if remainder > 0:
        ranked = sorted(
            (k for k in keys if take[k] < len(groups[k])),
            key=lambda k: (quotas[k] - take[k], len(groups[k]), k),
            reverse=True,
        )
        for k in ranked[:remainder]:
            take[k] += 1

    selected = [item for k in keys for item in groups[k][: take[k]]]
    rng.shuffle(selected)
    return selected
