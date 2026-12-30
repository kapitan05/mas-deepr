"""How eval errors are counted (#13) -- one definition shared by
``scripts/run_milestone_eval.py``'s summary.parquet and ``evals/charts.py``.

Two error kinds (``EvalRecord.error_kind``):

* ``"model"`` -- the model failed to produce an answer: generation timeouts,
  agent crashes, bad requests. Scored 0 and counted, so a model that crashes
  on hard questions does not look better than one that answers them badly.
* ``"infra"`` -- the measurement failed, not the model: judge errors
  (including ``JudgeParseError``), an unreachable inference/MCP endpoint.
  Excluded from scores, and re-gradable (``--regrade-errors``).

Result files written before #13 have no ``error_kind``; their errors count
as ``"model"`` (v4's errors were generation timeouts).
"""

import asyncio
from typing import Any, Literal, cast

import httpx
import openai
import polars as pl

from mas_deepr.evals.stats import bootstrap_ci

ErrorKind = Literal["model", "infra"]
ErrorPolicy = Literal["as_zero", "exclude"]

_TIMEOUTS: tuple[type[BaseException], ...] = (
    openai.APITimeoutError,
    TimeoutError,
    asyncio.TimeoutError,
    httpx.TimeoutException,
)
_UNREACHABLE: tuple[type[BaseException], ...] = (
    openai.APIConnectionError,  # APITimeoutError subclasses it: checked first
    ConnectionError,
    httpx.ConnectError,
)


def _chain(exc: BaseException) -> list[BaseException]:
    """``exc`` and everything it was raised from (MAF re-raises OpenAI
    errors as ``ChatClientException(...) from ex``)."""
    seen: list[BaseException] = []
    cur: BaseException | None = exc
    while cur is not None and cur not in seen:
        seen.append(cur)
        cur = cur.__cause__ or cur.__context__
    return seen


def classify_generation_error(exc: BaseException) -> ErrorKind:
    """Kind of an exception raised while *generating* an answer: a timeout
    is the model's (a runaway reply), an unreachable endpoint is infra,
    anything else (agent crash, bad request) is the model's."""
    chain = _chain(exc)
    if any(isinstance(e, _TIMEOUTS) for e in chain):
        return "model"
    if any(isinstance(e, _UNREACHABLE) for e in chain):
        return "infra"
    return "model"


def with_error_kind(df: pl.DataFrame) -> pl.DataFrame:
    """``df`` with an ``error_kind`` column; errors without one (pre-#13
    files) become ``"model"``."""
    if "error_kind" not in df.columns:
        df = df.with_columns(pl.lit(None, dtype=pl.Utf8).alias("error_kind"))
    return df.with_columns(
        pl.when(pl.col("error").is_not_null() & pl.col("error_kind").is_null())
        .then(pl.lit("model"))
        .otherwise(pl.col("error_kind"))
        .alias("error_kind")
    )


def scored_rows(df: pl.DataFrame, *, errors: ErrorPolicy = "as_zero") -> pl.DataFrame:
    """The rows a score/latency/cost mean is taken over.

    ``"as_zero"`` (the main number): infra errors dropped, model errors kept
    with score 0. ``"exclude"``: every error row dropped."""
    df = with_error_kind(df)
    if errors == "exclude":
        return df.filter(pl.col("error").is_null())
    # fill_null: a null kind (no error) must not be dropped by the != test.
    return df.filter(pl.col("error_kind").fill_null("") != "infra").with_columns(
        pl.when(pl.col("error").is_not_null())
        .then(pl.lit(0.0))
        .otherwise(pl.col("score"))
        .alias("score")
    )


def _mean(series: pl.Series) -> float:
    return cast(float, series.mean() or 0.0)


def summarize_results(df: pl.DataFrame) -> dict[str, Any]:
    """Per-(model, benchmark) summary row: both scores with bootstrap CIs,
    error counts per kind, latency/cost over the same rows as
    ``score_mean_all``. ``score_mean``/``score_ci_*``/``n_errors`` are kept
    as aliases of the main number for existing readers."""
    df = with_error_kind(df)
    all_rows = scored_rows(df, errors="as_zero")
    ok_rows = scored_rows(df, errors="exclude")
    mean_all, all_lo, all_hi = bootstrap_ci(all_rows["score"].to_list())
    mean_ok, ok_lo, ok_hi = bootstrap_ci(ok_rows["score"].to_list())
    n_model = df.filter(pl.col("error_kind") == "model").height
    n_infra = df.filter(pl.col("error_kind") == "infra").height
    return {
        "n": df.height,
        "score_mean_all": mean_all,
        "score_all_ci_lo": all_lo,
        "score_all_ci_hi": all_hi,
        "score_mean_ok": mean_ok,
        "score_ok_ci_lo": ok_lo,
        "score_ok_ci_hi": ok_hi,
        "n_errors_model": n_model,
        "n_errors_infra": n_infra,
        "score_mean": mean_all,
        "score_ci_lo": all_lo,
        "score_ci_hi": all_hi,
        "n_errors": n_model + n_infra,
        "latency_s_mean": _mean(all_rows["latency_s"]),
        "cost_usd_mean": _mean(all_rows["cost_usd"]),
        "cost_usd_total": float(df["cost_usd"].sum() or 0.0),
    }
