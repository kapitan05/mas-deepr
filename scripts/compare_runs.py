"""Offline paired statistical comparison and cross-judge agreement CLI.

Usage::

    # Compare two strategies/runs on matched questions (95% paired bootstrap CI):
    uv run python scripts/compare_runs.py run_folding.parquet run_stateless.parquet \
        --mode paired

    # Compare two judges grading the exact same saved generations:
    uv run python scripts/compare_runs.py res_20b.parquet res_flash.parquet \
        --mode judges
"""

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import polars as pl

from mas_deepr.evals.stats import cross_judge_agreement, paired_bootstrap_diff


def _align_scores(
    df_a: pl.DataFrame,
    df_b: pl.DataFrame,
    *,
    score_col: str = "score",
    include_errors: bool = False,
) -> tuple[list[float], list[float]]:
    if score_col not in df_a.columns or score_col not in df_b.columns:
        raise ValueError(f"Column {score_col!r} missing from input parquet")
    a = df_a if include_errors else df_a.filter(pl.col("error").is_null())
    b = df_b if include_errors else df_b.filter(pl.col("error").is_null())
    joined = (
        a.select(pl.col("question_id"), pl.col(score_col).alias("score_a"))
        .join(
            b.select(pl.col("question_id"), pl.col(score_col).alias("score_b")),
            on="question_id",
            how="inner",
        )
        .filter(pl.col("score_a").is_not_null() & pl.col("score_b").is_not_null())
        .sort("question_id")
    )
    return (
        [float(x) for x in joined["score_a"].to_list()],
        [float(x) for x in joined["score_b"].to_list()],
    )


def compare_paired(
    df_a: pl.DataFrame,
    df_b: pl.DataFrame,
    *,
    score_col: str = "score",
    include_errors: bool = False,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute paired bootstrap diff and win/loss/tie counts (run_a - run_b)."""
    scores_a, scores_b = _align_scores(
        df_a, df_b, score_col=score_col, include_errors=include_errors
    )
    diff, lo, hi = paired_bootstrap_diff(scores_a, scores_b, n_boot=n_boot, seed=seed)
    a_wins = sum(1 for a, b in zip(scores_a, scores_b, strict=True) if a > b)
    b_wins = sum(1 for a, b in zip(scores_a, scores_b, strict=True) if b > a)
    ties = len(scores_a) - a_wins - b_wins
    return {
        "n_matched": len(scores_a),
        "mean_a": statistics.fmean(scores_a) if scores_a else 0.0,
        "mean_b": statistics.fmean(scores_b) if scores_b else 0.0,
        "diff": diff,
        "ci_lo": lo,
        "ci_hi": hi,
        "significant": bool(scores_a and (lo > 0.0 or hi < 0.0)),
        "a_wins": a_wins,
        "b_wins": b_wins,
        "ties": ties,
    }


def compare_judges(
    df_a: pl.DataFrame,
    df_b: pl.DataFrame,
    *,
    score_col: str = "score",
) -> dict[str, float | int | None]:
    """Compute automated cross-judge agreement metrics across matched items."""
    scores_a, scores_b = _align_scores(
        df_a, df_b, score_col=score_col, include_errors=False
    )
    return cross_judge_agreement(scores_a, scores_b)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_a", type=Path)
    parser.add_argument("run_b", type=Path)
    parser.add_argument("--mode", choices=("paired", "judges"), default="paired")
    parser.add_argument(
        "--score-col",
        default="score",
        choices=("score", "raw_score", "em_score", "f1_score"),
    )
    parser.add_argument("--include-errors", action="store_true")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    df_a = pl.read_parquet(args.run_a)
    df_b = pl.read_parquet(args.run_b)
    if args.mode == "paired":
        report: dict[str, Any] = compare_paired(
            df_a,
            df_b,
            score_col=args.score_col,
            include_errors=args.include_errors,
            n_boot=args.n_boot,
            seed=args.seed,
        )
    else:
        report = compare_judges(df_a, df_b, score_col=args.score_col)

    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for k, v in report.items():
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
