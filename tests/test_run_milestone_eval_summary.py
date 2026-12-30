"""``scripts/run_milestone_eval.py``'s summary row and --regrade-errors
wiring (#12, #13) -- imported by path like the other run_milestone tests."""

import asyncio
import importlib.util
import sys
from pathlib import Path

import pytest

from mas_deepr.evals.runner import EvalRecord

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_milestone_eval.py"
_spec = importlib.util.spec_from_file_location(
    "run_milestone_eval_summary", _SCRIPT_PATH
)
assert _spec is not None and _spec.loader is not None
module = importlib.util.module_from_spec(_spec)
sys.modules["run_milestone_eval_summary"] = module
_spec.loader.exec_module(module)


def _rec(score: float, error: str | None = None, kind: str | None = None) -> EvalRecord:
    return EvalRecord(
        question_id=f"q{score}{error}",
        source="frames",
        metric="error" if error else "exact_match",
        score=score,
        error=error,
        error_kind=kind,
        latency_s=10.0,
        graded=True,
    )


def test_summary_row_reports_both_scores_and_error_kinds() -> None:
    records = [
        _rec(1.0),
        _rec(0.0, "APITimeoutError: x", "model"),
        _rec(0.0, "JudgeParseError: y", "infra"),
    ]
    row = module.summarize_eval_records(
        records, milestone="m", model_key="k", benchmark="frames"
    ).row(0, named=True)
    assert row["score_mean_all"] == pytest.approx(0.5)
    assert row["score_mean_ok"] == pytest.approx(1.0)
    assert (row["n_errors_model"], row["n_errors_infra"]) == (1, 1)
    assert row["score_mean"] == row["score_mean_all"]
    assert (row["milestone"], row["model"], row["benchmark"]) == ("m", "k", "frames")


def test_regrade_errors_requires_resume_id(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without --resume-id there is no generations file to re-grade from --
    it would silently re-generate everything."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_milestone_eval.py",
            "--milestone",
            "baseline",
            "--models",
            "x",
            "--regrade-errors",
        ],
    )
    with pytest.raises(SystemExit):
        asyncio.run(module.main())
    assert "--regrade-errors needs --resume-id" in capsys.readouterr().err


def test_regrade_errors_is_wired_into_run_one() -> None:
    source = _SCRIPT_PATH.read_text()
    assert "merge_for_regrade(" in source
    assert "regrade_errors=args.regrade_errors" in source


def test_eval_scripts_default_to_the_train_sampling_profile() -> None:
    """Eval samples exactly like training and v4 (vLLM defaults: temperature
    1, no top-p/top-k) unless --sampling-profile eval is passed."""
    for script in ("run_milestone_eval.py", "eval_grpo_checkpoint.py"):
        source = (_SCRIPT_PATH.parent / script).read_text()
        assert '"--sampling-profile"' in source
        assert 'default="train"' in source, script
        assert 'default="eval"' not in source, script
    source = _SCRIPT_PATH.read_text()
    assert 'sampling_profile: Literal["train", "eval"] = "train"' in source
    assert "settings.sampling_profile = sampling_profile" in source
    ckpt = (_SCRIPT_PATH.parent / "eval_grpo_checkpoint.py").read_text()
    assert "sampling_profile=args.sampling_profile" in ckpt
