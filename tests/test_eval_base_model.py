"""scripts/eval_base_model.py: serve an untrained registry model through
ART's own vLLM runtime (same vLLM as the GRPO evals), check thinking mode,
run the baseline milestone eval, keep each condition's results apart."""

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "eval_base_model.py"
_spec = importlib.util.spec_from_file_location("eval_base_model", _SCRIPT_PATH)
assert _spec is not None and _spec.loader is not None
ebm = importlib.util.module_from_spec(_spec)
sys.modules["eval_base_model"] = ebm
_spec.loader.exec_module(ebm)


def _args(*extra: str) -> Any:
    return ebm.parse_args(["--thinking", "on", *extra])


def test_defaults_target_qwen3_8b_fp8_with_a_label_per_condition() -> None:
    args = _args()
    assert (args.registry_key, args.weights) == ("qwen3-8b", "Qwen/Qwen3-8B-FP8")
    assert ebm.label_for(args) == "qwen3-8b-fp8-think-on"
    assert ebm.label_for(ebm.parse_args(["--thinking", "off"])) == (
        "qwen3-8b-fp8-think-off"
    )
    assert ebm.label_for(_args("--label", "custom")) == "custom"


@pytest.mark.parametrize(("thinking", "enabled"), [("on", True), ("off", False)])
def test_vllm_args_match_art_serving_and_switch_only_thinking(
    thinking: str, enabled: bool
) -> None:
    engine, server = ebm.vllm_launch_args(ebm.parse_args(["--thinking", thinking]))
    # Same as ART serves the 4B model (art/dev/openai_server.py): hermes tool
    # parser, generation_config="vllm" (temperature 1 unless a request says
    # otherwise -- not Qwen3-8B's own 0.6/0.95/20 defaults).
    assert engine == {
        "max_model_len": 32768,
        "gpu_memory_utilization": 0.9,
        "generation_config": "vllm",
    }
    assert server == {
        "enable_auto_tool_choice": True,
        "tool_call_parser": "hermes",
        # Thinking text goes to a separate field in BOTH conditions, never
        # into the reply the pipeline parses.
        "reasoning_parser": "qwen3",
        "default_chat_template_kwargs": {"enable_thinking": enabled},
    }


def test_eval_argv_is_the_standard_baseline_eval() -> None:
    argv = ebm.eval_argv(_args(), python="py")
    assert argv[:2] == ["py", "scripts/run_milestone_eval.py"]
    joined = " ".join(argv)
    assert "--milestone baseline --models qwen3-8b --memory folding" in joined
    assert "--benchmarks frames,research_qa,health_bench" in joined
    assert "--benchmark-limit frames=50,research_qa=100,health_bench=80" in joined
    assert "--sampling-profile train" in joined
    assert "--smoke-limit" not in joined
    smoke = ebm.eval_argv(_args("--smoke"), python="py")
    assert smoke[-2:] == ["--smoke-limit", "2"]


def test_eval_env_raises_caps_and_points_at_the_served_model() -> None:
    env = ebm.eval_env(_args("--port", "8123"), base={"KEEP": "1"})
    assert env["KEEP"] == "1"
    assert env["MAS_SLM_BASE_URL"] == "http://127.0.0.1:8123/v1"
    assert env["MAS_MAX_TOKENS_MANAGER"] == "4096"
    assert env["MAS_MAX_TOKENS_BROWSER"] == "8192"
    assert env["MAS_MAX_TOKENS_SYNTHESIZER"] == "8192"
    assert env["MAS_MAX_TOKENS_COMPRESSOR"] == "4096"
    assert env["MAS_SLM_REQUEST_TIMEOUT_S"] == "900"


@pytest.mark.parametrize(
    ("message", "thinking", "problem"),
    [
        ({"content": "391", "reasoning_content": "17*23=391"}, True, None),
        ({"content": "391", "reasoning": "17*23=391"}, True, None),  # newer field
        ({"content": "391", "reasoning_content": None}, False, None),
        ({"content": "391", "reasoning_content": None}, True, "no reasoning"),
        ({"content": "391", "reasoning_content": "hmm"}, False, "reasoning"),
        ({"content": "<think>x</think>391"}, False, "<think>"),
        ({"content": "", "reasoning_content": "17*23"}, True, "empty"),
    ],
)
def test_thinking_check(
    message: dict[str, Any], thinking: bool, problem: str | None
) -> None:
    found = ebm.thinking_problem(message, thinking=thinking)
    if problem is None:
        assert found is None
    else:
        assert found is not None and problem in found


def test_results_are_moved_to_the_condition_folder_never_overwritten(
    tmp_path: Path,
) -> None:
    baseline = tmp_path / "runs" / "milestones" / "baseline"
    for attempt in range(2):
        (baseline / "qwen3-8b").mkdir(parents=True)
        (baseline / "qwen3-8b" / "frames_results.parquet").write_text(str(attempt))
        (baseline / "summary.parquet").write_text(f"summary {attempt}")
        dest = ebm.finalize_outputs(
            _args(), runs_dir=tmp_path / "runs", serving={"thinking": "on"}
        )
        assert not (baseline / "qwen3-8b").exists()
        assert (dest / "frames_results.parquet").read_text() == str(attempt)
        assert (dest / "summary.parquet").read_text() == f"summary {attempt}"
        assert json.loads((dest / "serving.json").read_text()) == {"thinking": "on"}
    names = sorted(p.name for p in baseline.iterdir() if p.is_dir())
    assert names[0] == "qwen3-8b-fp8-think-on"
    assert names[1].startswith("qwen3-8b-fp8-think-on-")  # second run kept apart


def test_smoke_results_get_their_own_folder(tmp_path: Path) -> None:
    (tmp_path / "runs" / "milestones" / "baseline" / "qwen3-8b").mkdir(parents=True)
    dest = ebm.finalize_outputs(
        _args("--smoke"), runs_dir=tmp_path / "runs", serving={}
    )
    assert dest.name == "qwen3-8b-fp8-think-on-smoke"


def test_refuses_to_start_over_a_leftover_results_folder(tmp_path: Path) -> None:
    (tmp_path / "runs" / "milestones" / "baseline" / "qwen3-8b").mkdir(parents=True)
    with pytest.raises(SystemExit, match="already exists"):
        ebm.check_no_leftover(_args(), runs_dir=tmp_path / "runs")


@pytest.mark.art
def test_vllm_command_goes_through_arts_runtime_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from art import vllm_runtime

    monkeypatch.setattr(
        vllm_runtime,
        "_runtime_command_prefix",
        lambda **kw: ["/rt/.venv/bin/art-vllm-runtime-server"],
    )
    cmd, env, _cwd = ebm.vllm_command(_args(), served_name="Qwen/Qwen3-8B")
    assert cmd[0] == "/rt/.venv/bin/art-vllm-runtime-server"
    assert "--model=Qwen/Qwen3-8B-FP8" in cmd
    assert "--served-model-name=Qwen/Qwen3-8B" in cmd
    assert "--port=8000" in cmd
    server = json.loads(
        next(a for a in cmd if a.startswith("--server-args-json=")).split("=", 1)[1]
    )
    assert server["reasoning_parser"] == "qwen3"
    assert env["CUDA_VISIBLE_DEVICES"] == "0"
