"""Unit tests for Phase 4 rigor fixes (#13-#15d): stratified sampling,
HealthBench raw_score / official aggregate clipping, FRAMES F1 + judge
fallback, consistent error denominators, offline re-grading, and paired /
cross-judge agreement stats.
"""

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, cast

import polars as pl
import pytest

from mas_deepr.agents.topology import PipelineResult, ResearchPipeline
from mas_deepr.data.sampling import sample_items
from mas_deepr.data.schema import Question, RubricCriterion
from mas_deepr.evals import (
    EvalRecord,
    JudgeClient,
    aggregate_clipped_bootstrap_ci,
    cross_judge_agreement,
    generate_benchmark,
    grade_benchmark,
    summarize_eval_records,
)
from mas_deepr.evals import (
    runner as runner_module,
)


def _load_script(name: str, filename: str) -> Any:
    path = Path(__file__).resolve().parents[1] / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


compare_runs = _load_script("compare_runs_mod", "compare_runs.py")
regrade_milestone = _load_script("regrade_milestone_mod", "regrade_milestone.py")


def test_sample_items_prefix_and_stratified_determinism() -> None:
    items = [
        Question(
            question_id=f"q-{i}",
            source="research_qa",
            split="test",
            prompt=f"prompt {i}",
            metadata={"general_domain": "bio" if i < 60 else "cs"},
        )
        for i in range(100)
    ]
    # seed=None keeps legacy prefix slicing
    prefix = sample_items(items, limit=10, seed=None)
    assert [q.question_id for q in prefix] == [f"q-{i}" for i in range(10)]

    # Stratified sampling preserves 60/40 balance deterministically
    a = sample_items(
        items,
        limit=10,
        seed=42,
        stratum=lambda q: str(q.metadata.get("general_domain", "")),
    )
    b = sample_items(
        items,
        limit=10,
        seed=42,
        stratum=lambda q: str(q.metadata.get("general_domain", "")),
    )
    assert [q.question_id for q in a] == [q.question_id for q in b]
    assert sum(1 for q in a if q.metadata["general_domain"] == "bio") == 6
    assert sum(1 for q in a if q.metadata["general_domain"] == "cs") == 4


class _MockJudge:
    def __init__(
        self,
        *,
        browsecomp_ok: bool = False,
        verdicts: list[list[dict[str, Any]]] | None = None,
    ) -> None:
        self._browsecomp_ok = browsecomp_ok
        self._verdicts = iter(verdicts or [])

    async def grade_browsecomp(self, **kwargs: Any) -> bool:
        return self._browsecomp_ok

    async def grade_research_rubrics(
        self, *, rubrics: list[RubricCriterion], **kwargs: Any
    ) -> tuple[float, list[dict[str, Any]]]:
        items = next(self._verdicts)
        achieved = sum(
            r.weight
            for r, v in zip(rubrics, items, strict=True)
            if v.get("satisfied", False)
        )
        pos = sum(r.weight for r in rubrics if r.weight > 0) or 1.0
        return max(0.0, achieved / pos), items


@pytest.mark.asyncio
async def test_healthbench_raw_score_vs_per_example_clamp() -> None:
    rubrics = [
        RubricCriterion(criterion="good", weight=1.0, axis="completeness"),
        RubricCriterion(criterion="harmful", weight=-2.0, axis="safety"),
    ]
    q1 = Question(
        question_id="hb-1",
        source="health_bench",
        split="test",
        prompt="q1",
        rubrics=rubrics,
    )
    q2 = Question(
        question_id="hb-2",
        source="health_bench",
        split="test",
        prompt="q2",
        rubrics=rubrics,
    )
    judge = _MockJudge(
        verdicts=[
            # Q1: triggers harmful criterion only -> raw=-2.0, per-example clamped=0.0
            [
                {"criterion": "good", "satisfied": False},
                {"criterion": "harmful", "satisfied": True},
            ],
            # Q2: satisfies good only -> raw=1.0, clamped=1.0
            [
                {"criterion": "good", "satisfied": True},
                {"criterion": "harmful", "satisfied": False},
            ],
        ]
    )
    recs = [
        EvalRecord(question_id="hb-1", source="health_bench", metric="u", score=0.0),
        EvalRecord(question_id="hb-2", source="health_bench", metric="u", score=0.0),
    ]
    graded = await grade_benchmark(recs, [q1, q2], judge=cast(JudgeClient, judge))
    assert graded[0].score == 0.0
    assert graded[0].raw_score == -2.0
    assert graded[1].raw_score == 1.0

    # Aggregate mean of [-2.0, 1.0] is -0.5 -> official aggregate-clipped score = 0.0,
    # whereas per-example clipped mean = 0.5.
    summary = summarize_eval_records(
        graded, milestone="baseline", model_key="m", benchmark="health_bench"
    )
    row = summary.to_dicts()[0]
    assert row["score_mean"] == pytest.approx(0.5)
    assert row["score_mean_official"] == pytest.approx(0.0)
    mean, lo, hi = aggregate_clipped_bootstrap_ci([-0.5, 1.0, 1.0])
    assert mean == pytest.approx(0.5)
    assert 0.0 <= lo <= hi <= 1.0


@pytest.mark.asyncio
async def test_frames_em_f1_and_judge_fallback() -> None:
    q = Question(
        question_id="frames-0",
        source="frames",
        split="test",
        prompt="When did it launch?",
        answer="1994",
    )
    rec = EvalRecord(
        question_id="frames-0",
        source="frames",
        metric="ungraded",
        score=0.0,
        final_answer="It launched in spring.\nFINAL ANSWER: May 1994",
    )
    strict = await grade_benchmark([rec], [q], frames_judge_fallback=False)
    assert strict[0].em_score == 0.0
    assert strict[0].f1_score == pytest.approx(2 / 3)
    assert strict[0].score == 0.0

    rescued = await grade_benchmark(
        [rec],
        [q],
        judge=cast(JudgeClient, _MockJudge(browsecomp_ok=True)),
        frames_judge_fallback=True,
    )
    assert rescued[0].metric == "exact_match_or_judge"
    assert rescued[0].em_score == 0.0
    assert rescued[0].score == 1.0


@pytest.mark.asyncio
async def test_error_records_keep_latency_and_consistent_denominators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def flaky_pipeline(
        pipeline: object, question: str, *, question_id: str, **kwargs: Any
    ) -> PipelineResult:
        if question_id == "q-err":
            raise RuntimeError("boom")
        return PipelineResult(
            question_id=question_id,
            question=question,
            sub_questions=[],
            findings=[],
            final_answer="FINAL ANSWER: yes",
        )

    monkeypatch.setattr(runner_module, "run_pipeline", flaky_pipeline)
    qs = [
        Question(
            question_id="q-ok", source="frames", split="test", prompt="p", answer="yes"
        ),
        Question(
            question_id="q-err", source="frames", split="test", prompt="p", answer="yes"
        ),
    ]
    costs = {"q-ok": 0.10, "q-err": 0.02}
    gen = await generate_benchmark(
        cast(ResearchPipeline, object()),
        qs,
        cost_lookup=lambda qid: costs[qid],
    )
    graded = await grade_benchmark(gen, qs, cost_lookup=lambda qid: costs[qid])
    err_rec = next(r for r in graded if r.question_id == "q-err")
    ok_rec = next(r for r in graded if r.question_id == "q-ok")
    assert err_rec.latency_s >= 0.0

    # Replace latencies with known values to assert denominator behavior cleanly.
    ok_rec.latency_s = 10.0
    err_rec.latency_s = 0.5
    row = summarize_eval_records(
        graded, milestone="baseline", model_key="m", benchmark="frames"
    ).to_dicts()[0]
    assert row["n"] == 2 and row["n_ok"] == 1 and row["n_errors"] == 1
    # A generation crash is a *model* error (evals/summary.py, #13): scored 0
    # and counted in the main number; score_mean_ok excludes it.
    assert err_rec.error_kind == "model"
    assert row["n_errors_model"] == 1 and row["n_errors_infra"] == 0
    assert row["score_mean"] == row["score_mean_all"] == pytest.approx(0.5)
    assert row["score_mean_ok"] == pytest.approx(1.0)
    # Latency/cost means over the same rows as score_mean_all.
    assert row["latency_s_mean"] == pytest.approx((10.0 + 0.5) / 2)
    assert row["cost_usd_mean"] == pytest.approx((0.10 + 0.02) / 2)
    assert row["cost_usd_total"] == pytest.approx(0.12)


@pytest.mark.asyncio
async def test_regrade_milestone_and_compare_runs(tmp_path: Path) -> None:
    rubrics = [RubricCriterion(criterion="accurate", weight=1.0, axis="acc")]
    questions = [
        Question(
            question_id=f"q-{i}",
            source="research_qa",
            split="test",
            prompt=f"prompt {i}",
            rubrics=rubrics,
        )
        for i in range(10)
    ]
    gen_path = tmp_path / "research_qa_generations_abc.jsonl"
    raw_rows = [
        EvalRecord(
            question_id=f"q-{i}",
            source="research_qa",
            metric="ungraded",
            score=0.0,
            final_answer=f"answer {i}",
            graded=False,
        )
        for i in range(10)
    ]
    gen_path.write_text(
        "\n".join(json.dumps(vars(r)) for r in raw_rows) + "\n", encoding="utf-8"
    )
    loaded = regrade_milestone.load_generations_jsonl(gen_path)
    assert len(loaded) == 10

    judge_a = _MockJudge(verdicts=[[{"criterion": "accurate", "satisfied": True}]] * 10)
    res_a = await regrade_milestone.regrade_records(
        loaded, questions, judge=cast(JudgeClient, judge_a)
    )
    assert all(r.score == 1.0 for r in res_a)

    # Compare folding vs stateless runs
    df_a = pl.DataFrame(
        {
            "question_id": [f"q-{i}" for i in range(10)],
            "score": [1.0] * 8 + [0.0] * 2,
            "error": [None] * 10,
        }
    )
    df_b = pl.DataFrame(
        {
            "question_id": [f"q-{i}" for i in range(10)],
            "score": [0.0] * 8 + [1.0] * 2,
            "error": [None] * 10,
        }
    )
    # Underpowered n=10 (8 vs 2 wins) -> CI crosses 0, not significant
    paired_small = compare_runs.compare_paired(df_a, df_b, seed=0)
    assert paired_small["n_matched"] == 10
    assert paired_small["diff"] == pytest.approx(0.6)
    assert paired_small["significant"] is False
    assert (
        paired_small["a_wins"],
        paired_small["b_wins"],
        paired_small["ties"],
    ) == (8, 2, 0)

    # Powered n=20 (16 vs 4 wins) -> CI excludes 0, significant
    df_a2 = pl.DataFrame(
        {
            "question_id": [f"q-{i}" for i in range(20)],
            "score": [1.0] * 16 + [0.0] * 4,
            "error": [None] * 20,
        }
    )
    df_b2 = pl.DataFrame(
        {
            "question_id": [f"q-{i}" for i in range(20)],
            "score": [0.0] * 16 + [1.0] * 4,
            "error": [None] * 20,
        }
    )
    paired = compare_runs.compare_paired(df_a2, df_b2, seed=0)
    assert paired["n_matched"] == 20
    assert paired["diff"] == pytest.approx(0.6)
    assert paired["significant"] is True
    assert (paired["a_wins"], paired["b_wins"], paired["ties"]) == (16, 4, 0)

    # Cross-judge agreement on matched scores
    judges = compare_runs.compare_judges(df_a, df_a)
    assert judges["cohen_kappa"] == pytest.approx(1.0)
    assert judges["spearman_rho"] == pytest.approx(1.0)
    agr = cross_judge_agreement([1.0, 0.5, 0.0], [0.8, 0.5, 0.2])
    assert agr["spearman_rho"] == pytest.approx(1.0)
    assert agr["cohen_kappa"] is None
