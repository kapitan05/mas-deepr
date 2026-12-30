"""Ad-hoc eval of a GRPO-trained checkpoint against the same capped
benchmark set used for the baseline/post-dspy runs, for a direct
before/after comparison.

A trained ``TrainableModel`` checkpoint is only servable through ART's own
registration mechanism (``model.get_inference_name(step=...)``), not
through a static registry key -- so this reuses ``run_milestone_eval.py``'s
own ``_run_one`` (generation + grading + telemetry, imported by path since
scripts/ isn't a package) against a ModelSpec built for that dynamic
endpoint, instead of duplicating any of that machinery.

Deliberately forces ``prefer_compiled=False`` (hand-written prompts) by
default: ``scripts/train_grpo.py`` was run with ``--no-prefer-compiled``
for this checkpoint (the DSPy-compiled prompts measurably hurt this model
on eval -- see the baseline/post-dspy comparison), so the fair "after GRPO"
number must be evaluated against the exact prompt source it was actually
trained against. Pass ``--prefer-compiled`` to override if you trained
against compiled prompts instead.

Usage:
    uv run python scripts/eval_grpo_checkpoint.py \\
        --model-name mas-deepr-grpo --base-model OpenPipe/Qwen3-14B-Instruct \\
        --benchmarks frames,research_qa,health_bench \\
        --benchmark-limit research_qa=100,health_bench=80,frames=50
"""

import argparse
import asyncio
import importlib.util
import sys
import uuid
from pathlib import Path
from typing import Any

import polars as pl

from mas_deepr.rl.checkpoint_serving import (
    checkpoint_spec,  # noqa: F401 -- re-exported for tests/test_eval_grpo_checkpoint.py
    register_checkpoint_spec,
    serve_checkpoint,
)

_SCRIPT_PATH = Path(__file__).resolve().with_name("run_milestone_eval.py")


def _load_run_milestone_eval() -> Any:
    spec = importlib.util.spec_from_file_location(
        "run_milestone_eval_grpo_checkpoint", _SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_milestone_eval_grpo_checkpoint"] = module
    spec.loader.exec_module(module)
    return module


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default="mas-deepr-grpo")
    parser.add_argument("--project", default="mas-deepr")
    parser.add_argument("--base-model", default="OpenPipe/Qwen3-14B-Instruct")
    parser.add_argument(
        "--step",
        type=int,
        default=None,
        help="Checkpoint step to eval (default: latest, via model.get_step())",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="Registry key + output dir name (default: <model-name>-step<N>)",
    )
    parser.add_argument("--benchmarks", default="frames,research_qa,health_bench")
    parser.add_argument(
        "--benchmark-limit", default="research_qa=100,health_bench=80,frames=50"
    )
    parser.add_argument(
        "--prefer-compiled", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable the optional W&B mirror even if WANDB_API_KEY is set",
    )
    parser.add_argument(
        "--memory",
        default="stateless",
        help="Memory/context strategy (memory/), e.g. 'folding' -- see "
        "docs/memory-strategies-notes.md. Previously hardcoded to "
        "'stateless'.",
    )
    parser.add_argument(
        "--r2-sync",
        action="store_true",
        help="When the run finishes, upload its output folder plus the W&B "
        "run folder(s) it created to Cloudflare R2 (needs the r2 extra and "
        "the R2 vars in .env). Failures only warn.",
    )
    parser.add_argument(
        "--backend",
        choices=("serverless", "local"),
        default="serverless",
        help="Where the checkpoint is served: W&B (serverless) or this "
        "machine's GPU (local, for checkpoints trained with train_grpo.py "
        "--backend local -- pass the same local-GPU flags used in training).",
    )
    from mas_deepr.rl.local_backend import add_local_gpu_args, local_model_kwargs

    parser.add_argument(
        "--sampling-profile",
        choices=("train", "eval"),
        default="train",
        help="Sampling for vLLM endpoints (item 8b). 'train' (default) = vLLM "
        "defaults, temperature 1.0 with no top-p/top-k: exactly how GRPO "
        "rollouts sample, and how v4 was evaluated. 'eval' = Qwen's recommended "
        "temperature 0.7 / top-p 0.8 / top-k 20. Evaluate the base model and "
        "every arm with the same profile.",
    )
    add_local_gpu_args(parser)
    args = parser.parse_args()

    from mas_deepr.config import PROJECT_ROOT, get_settings
    from mas_deepr.storage import RunSync

    r2 = RunSync(enabled=args.r2_sync, settings=get_settings(), root=PROJECT_ROOT)

    served = await serve_checkpoint(
        model_name=args.model_name,
        project=args.project,
        base_model=args.base_model,
        backend_kind=args.backend,
        model_kwargs=local_model_kwargs(args),
        step=args.step,
    )
    step = served.step
    print(f"Evaluating checkpoint step={step}: {served.inference_name}")
    if step == 0:
        print(
            "WARNING: step=0 is the untrained base model (no training has "
            "happened yet for this model name) -- did you mean to pass "
            "--step explicitly, or train first?"
        )

    rme = _load_run_milestone_eval()

    # Memory suffix goes before "-step<N>", not after, so the result still
    # matches watch_grpo_progress.py's "<arm>-step<N>" parsing convention.
    memory_suffix = f"-{args.memory}" if args.memory != "stateless" else ""
    model_key = args.label or f"{args.model_name}{memory_suffix}-step{step}"
    register_checkpoint_spec(served, model_key=model_key, base_model=args.base_model)

    milestone = "post-grpo"
    benchmark_limits = rme._parse_benchmark_limits(args.benchmark_limit)
    invocation_id = uuid.uuid4().hex[:8]
    benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    print(f"Invocation id: {invocation_id}")

    rows: list[pl.DataFrame] = []
    for benchmark in benchmarks:
        print(f"Running {milestone} / {model_key} / {benchmark} ...")
        df = await rme._run_one(
            model_key=model_key,
            benchmark=benchmark,
            milestone=milestone,
            smoke_limit=None,
            benchmark_limits=benchmark_limits,
            memory=args.memory,
            invocation_id=invocation_id,
            prefer_compiled_override=args.prefer_compiled,
            sampling_profile=args.sampling_profile,
        )
        rows.append(df)

    summary_df = pl.concat(rows)
    print(summary_df)
    out_dir = rme.get_settings().runs_dir / "milestones" / milestone / model_key
    out_path = out_dir / "summary.parquet"
    summary_df.write_parquet(out_path)
    print(f"\nSummary written to {out_path}")

    # Was previously missing entirely -- run_milestone_eval.py's own main()
    # calls this, but this script calls _run_one directly (see module
    # docstring) and never reached the mirror, so no GRPO checkpoint eval
    # ever showed up in W&B despite the sink existing and working.
    rme._mirror_to_wandb(
        summary_df, rme.get_settings(), milestone, disabled=args.no_wandb
    )
    r2.finish([out_dir])
    await served.close()


if __name__ == "__main__":
    asyncio.run(main())
