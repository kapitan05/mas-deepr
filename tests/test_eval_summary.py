"""#13: one definition of how errors count, shared by summary.parquet and
the charts. "model" errors (generation timeouts, agent crashes) score 0 and
count; "infra" errors (judge failures, endpoint/MCP down) are excluded."""

from typing import Any, cast

import httpx
import openai
import polars as pl
import pytest
from agent_framework.exceptions import ChatClientException
from matplotlib.patches import Rectangle

from mas_deepr.evals.charts import accuracy_comparison_chart, cost_latency_chart
from mas_deepr.evals.summary import classify_generation_error, summarize_results

_REQ = httpx.Request("POST", "http://vllm.local/v1/chat/completions")


def _wrapped(inner: BaseException) -> BaseException:
    """How MAF's OpenAI client re-raises: ChatClientException from ex."""
    try:
        try:
            raise inner
        except Exception as ex:
            raise ChatClientException("service failed", inner_exception=ex) from ex
    except ChatClientException as outer:
        return outer


@pytest.mark.parametrize(
    ("exc", "kind"),
    [
        (_wrapped(openai.APITimeoutError(request=_REQ)), "model"),
        (TimeoutError("agent timed out"), "model"),
        (_wrapped(openai.APIConnectionError(request=_REQ)), "infra"),
        (ConnectionRefusedError("vLLM down"), "infra"),
        (ValueError("agent crashed"), "model"),
    ],
)
def test_classify_generation_error(exc: BaseException, kind: str) -> None:
    assert classify_generation_error(exc) == kind


def _df(with_kind: bool = True) -> pl.DataFrame:
    data: dict[str, list[object]] = {
        "model": ["m"] * 4,
        "source": ["frames"] * 4,
        "score": [1.0, 0.5, 0.0, 0.0],
        "latency_s": [10.0, 20.0, 60.0, 5.0],
        "cost_usd": [0.1, 0.2, 0.3, 0.4],
        "error": [None, None, "APITimeoutError: timed out", "JudgeParseError: x"],
    }
    if with_kind:
        data["error_kind"] = [None, None, "model", "infra"]
    return pl.DataFrame(data)


def test_summary_counts_model_errors_as_zero_and_excludes_infra() -> None:
    s = summarize_results(_df())
    assert s["n"] == 4
    assert s["n_errors_model"] == 1
    assert s["n_errors_infra"] == 1
    assert s["score_mean_all"] == pytest.approx(0.5)  # (1 + 0.5 + 0) / 3
    assert s["score_mean_ok"] == pytest.approx(0.75)
    assert s["score_all_ci_lo"] <= s["score_mean_all"] <= s["score_all_ci_hi"]
    assert s["score_ok_ci_lo"] <= s["score_mean_ok"] <= s["score_ok_ci_hi"]
    # latency/cost over the same rows as score_mean_all (infra excluded)
    assert s["latency_s_mean"] == pytest.approx(30.0)
    assert s["cost_usd_mean"] == pytest.approx(0.2)
    # main-number alias kept for existing readers (W&B mirror, watchers)
    assert s["score_mean"] == s["score_mean_all"]
    assert s["n_errors"] == 2


def test_summary_of_results_without_error_kind_treats_errors_as_model() -> None:
    """Pre-#13 parquet (v4) has no error_kind column."""
    s = summarize_results(_df(with_kind=False))
    assert s["n_errors_model"] == 2
    assert s["n_errors_infra"] == 0
    assert s["score_mean_all"] == pytest.approx(1.5 / 4)


def test_charts_agree_with_summary() -> None:
    df = _df()
    s = summarize_results(df)
    bar = cast(Rectangle, accuracy_comparison_chart(df).axes[0].patches[0])
    assert bar.get_height() == pytest.approx(s["score_mean_all"] * 100)
    offsets: Any = cost_latency_chart(df).axes[0].collections[0].get_offsets()
    x, y = float(offsets[0][0]), float(offsets[0][1])
    assert x == pytest.approx(s["latency_s_mean"])
    assert y == pytest.approx(s["cost_usd_mean"])


def test_charts_can_still_exclude_all_errors() -> None:
    chart = accuracy_comparison_chart(_df(), errors="exclude")
    bar = cast(Rectangle, chart.axes[0].patches[0])
    assert bar.get_height() == pytest.approx(75.0)
