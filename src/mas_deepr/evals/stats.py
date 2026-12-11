"""Bootstrap confidence intervals and cross-judge / paired statistics."""

import math
import random
import statistics


def bootstrap_ci(
    scores: list[float], *, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Return (mean, lower, upper) for a ``1 - alpha`` bootstrap CI over ``scores``."""
    if not scores:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    n = len(scores)
    means = [statistics.fmean(rng.choices(scores, k=n)) for _ in range(n_boot)]
    means.sort()
    lo_idx = int((alpha / 2) * n_boot)
    hi_idx = int((1 - alpha / 2) * n_boot) - 1
    return statistics.fmean(scores), means[lo_idx], means[hi_idx]


def aggregate_clipped_bootstrap_ci(
    raw_scores: list[float], *, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Official HealthBench CI: average signed scores, clip aggregate to [0, 1]."""
    mean, lo, hi = bootstrap_ci(raw_scores, n_boot=n_boot, alpha=alpha, seed=seed)
    return (
        max(0.0, min(1.0, mean)),
        max(0.0, min(1.0, lo)),
        max(0.0, min(1.0, hi)),
    )


def _rank_with_ties(values: list[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=values.__getitem__)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and values[order[j]] == values[order[i]]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    return ranks


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    denom = math.sqrt(sum(a * a for a in dx) * sum(b * b for b in dy))
    if denom == 0.0:
        return None
    return sum(a * b for a, b in zip(dx, dy, strict=True)) / denom


def cross_judge_agreement(
    scores_a: list[float], scores_b: list[float]
) -> dict[str, float | int | None]:
    """Compare two judges scoring the same outputs (bias, MAE, r, rho, kappa)."""
    if len(scores_a) != len(scores_b):
        raise ValueError(
            f"agreement needs equal-length score lists: "
            f"{len(scores_a)} vs {len(scores_b)}"
        )
    n = len(scores_a)
    if n == 0:
        return {
            "n": 0,
            "mean_a": 0.0,
            "mean_b": 0.0,
            "mean_bias": 0.0,
            "mae": 0.0,
            "pearson_r": None,
            "spearman_rho": None,
            "cohen_kappa": None,
        }
    mean_a = statistics.fmean(scores_a)
    mean_b = statistics.fmean(scores_b)
    mae = statistics.fmean(abs(a - b) for a, b in zip(scores_a, scores_b, strict=True))
    pearson_r = _pearson(scores_a, scores_b)
    spearman_rho = _pearson(_rank_with_ties(scores_a), _rank_with_ties(scores_b))

    kappa: float | None = None
    if all(x in (0.0, 1.0) for x in scores_a) and all(
        y in (0.0, 1.0) for y in scores_b
    ):
        po = sum(a == b for a, b in zip(scores_a, scores_b, strict=True)) / n
        pa_yes = sum(a == 1.0 for a in scores_a) / n
        pb_yes = sum(b == 1.0 for b in scores_b) / n
        pe = pa_yes * pb_yes + (1.0 - pa_yes) * (1.0 - pb_yes)
        kappa = 1.0 if pe == 1.0 else (po - pe) / (1.0 - pe)

    return {
        "n": n,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_bias": mean_a - mean_b,
        "mae": mae,
        "pearson_r": pearson_r,
        "spearman_rho": spearman_rho,
        "cohen_kappa": kappa,
    }


def paired_bootstrap_diff(
    scores_a: list[float],
    scores_b: list[float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap CI on the paired per-question score difference (A - B).

    ``scores_a[i]`` and ``scores_b[i]`` must be the same question, in the
    same order. The CI not containing 0 is the "A beats B" (or vice-versa)
    signal for baseline-vs-DSPy, strategy-vs-strategy, etc. Resamples
    question indices (not the two lists independently) so the pairing is
    preserved.
    """
    if len(scores_a) != len(scores_b):
        raise ValueError(
            f"paired diff needs equal-length score lists: "
            f"{len(scores_a)} vs {len(scores_b)}"
        )
    diffs = [a - b for a, b in zip(scores_a, scores_b, strict=True)]
    if not diffs:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    n = len(diffs)
    means = [statistics.fmean(rng.choices(diffs, k=n)) for _ in range(n_boot)]
    means.sort()
    lo_idx = int((alpha / 2) * n_boot)
    hi_idx = int((1 - alpha / 2) * n_boot) - 1
    return statistics.fmean(diffs), means[lo_idx], means[hi_idx]
