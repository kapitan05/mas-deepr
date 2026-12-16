"""Re-grade saved ``*_generations_<id>.jsonl`` outputs with another judge.

Decouples generation from grading (Phase 4 #13): lets you evaluate existing
saved responses under an independent frontier judge (or enable FRAMES LLM
equivalence grading) without re-running the agent pipeline.

Usage::

    uv run python scripts/regrade_milestone.py \
        --generations runs/milestones/post-grpo/qwen3-4b/generations.jsonl \
        --benchmark research_qa \
        --judge-model gemini-2.5-flash
"""

import argparse
import asyncio
import json
import uuid
from collections.abc import Callable
from pathlib import Path

from mas_deepr.config import Settings, get_model, get_settings
from mas_deepr.data import (
    Question,
    load_frames,
    load_health_bench,
    load_research_qa,
    load_research_rubrics,
)
from mas_deepr.evals import (
    EvalRecord,
    JudgeClient,
    grade_benchmark,
    summarize_eval_records,
    write_results,
)
from mas_deepr.telemetry import TelemetryTracker

LoaderFn = Callable[[Settings], list[Question]]

_BENCHMARK_LOADERS: dict[str, LoaderFn] = {
    "frames": lambda s: load_frames(s),
    "research_rubrics": lambda s: load_research_rubrics(s),
    "research_qa": lambda s: load_research_qa(s),
    "health_bench": lambda s: load_health_bench(s),
}


def load_generations_jsonl(path: Path) -> list[EvalRecord]:
    """Read generated ``EvalRecord`` rows from a JSONL file."""
    records: list[EvalRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(EvalRecord(**json.loads(line)))
    return records


async def regrade_records(
    records: list[EvalRecord],
    questions: list[Question],
    *,
    judge: JudgeClient | None,
    concurrency: int = 8,
    frames_judge_fallback: bool = False,
) -> list[EvalRecord]:
    """Re-grade non-error ``records`` against ``questions`` (preserving errors)."""
    reset = [
        EvalRecord(
            question_id=r.question_id,
            source=r.source,
            metric="ungraded",
            score=0.0,
            final_answer=r.final_answer,
            sub_questions=r.sub_questions,
            error=None,
            latency_s=r.latency_s,
            cost_usd=r.cost_usd,
            question=r.question,
            gold_answer=r.gold_answer,
            findings=r.findings,
            graded=False,
            context_stats=r.context_stats,
            tool_guard_stats=r.tool_guard_stats,
        )
        if r.error is None
        else r
        for r in records
    ]
    return await grade_benchmark(
        reset,
        questions,
        judge=judge,
        concurrency=concurrency,
        frames_judge_fallback=frames_judge_fallback,
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations", type=Path, required=True)
    parser.add_argument(
        "--benchmark", required=True, choices=sorted(_BENCHMARK_LOADERS)
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Registry key for judge (default: Settings.judge_model)",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--frames-judge", action="store_true")
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()

    settings = get_settings()
    judge_key = args.judge_model or settings.judge_model
    out_path = args.out or args.generations.with_name(
        f"{args.benchmark}_results_{judge_key}.parquet"
    )
    run_id = f"regrade-{args.benchmark}-{judge_key}-{uuid.uuid4().hex[:8]}"
    tracker = TelemetryTracker(
        out_path.with_suffix(".telemetry.jsonl"), run_id=run_id, phase="regrade"
    )
    judge = JudgeClient(spec=get_model(judge_key), settings=settings, tracker=tracker)

    records = load_generations_jsonl(args.generations)
    questions = _BENCHMARK_LOADERS[args.benchmark](settings)
    graded = await regrade_records(
        records,
        questions,
        judge=judge,
        concurrency=args.concurrency,
        frames_judge_fallback=args.frames_judge,
    )
    write_results(graded, out_path)
    summary = summarize_eval_records(
        graded,
        milestone="regrade",
        model_key=judge_key,
        benchmark=args.benchmark,
    )
    print(summary)
    print(f"Re-graded results written to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
