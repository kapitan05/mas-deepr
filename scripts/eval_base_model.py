"""Evaluate an untrained base model (default: Qwen3-8B, FP8) on the baseline
benchmarks, served by ART's own vLLM runtime -- the same vLLM build that
serves the GRPO checkpoints -- with Qwen3's thinking mode switched on or off.

One command on the GPU VM does everything:

1. starts the MCP tool server (unless one is already running);
2. starts vLLM with the model, configured like ART serves the 4B policy
   (hermes tool parser, ``generation_config="vllm"`` = temperature 1) plus
   Qwen3's reasoning parser, with thinking switched by
   ``default_chat_template_kwargs`` -- so ``--thinking on`` and ``off``
   differ in nothing else;
3. sends one test question and refuses to go on if thinking is not in the
   requested state (no hours wasted on a misconfigured server);
4. runs ``run_milestone_eval.py --milestone baseline`` on FRAMES 50 /
   ResearchQA 100 / HealthBench 80 with folding memory, hand-written
   prompts and the wiki_paper tools -- the same eval as the 4B models;
5. moves the results to ``runs/milestones/baseline/<label>/`` (never over an
   earlier run) with the milestone summary and a ``serving.json`` record;
6. uploads ``runs/milestones`` to R2, stops the servers, and with
   ``--shutdown`` powers the machine off -- also when a step failed.

Why FP8: in bf16 the 8B weights alone take ~16.4 GB of the L4's 24 GB,
leaving vLLM less KV cache than one 32K-token conversation. Qwen's official
FP8 checkpoint takes ~9 GB and leaves about as much KV cache as the 4B runs.

Output caps are raised for both thinking conditions (thinking traces run to
thousands of tokens; without thinking, replies stay far below the caps --
0.4% truncated in v5), with a 900 s request timeout: see GENERATION_ENV.

Usage (on the VM, in the project folder, inside tmux):
    .venv-gpu/bin/python scripts/eval_base_model.py --thinking on --smoke
    .venv-gpu/bin/python scripts/eval_base_model.py --thinking on --shutdown
    .venv-gpu/bin/python scripts/eval_base_model.py --thinking off --shutdown
    .venv-gpu/bin/python scripts/eval_base_model.py --thinking on --dry-run
"""

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ART_CACHE_DIR = PROJECT_ROOT / ".cache" / "art"

BENCHMARKS = "frames,research_qa,health_bench"
BENCHMARK_LIMITS = "frames=50,research_qa=100,health_bench=80"
SMOKE_LIMIT = 2
MILESTONE = "baseline"

# Output caps (max_tokens per role) and request timeout for the eval run --
# config/settings.py fields, overridden through their MAS_ env vars.
GENERATION_ENV = {
    "MAS_MAX_TOKENS_MANAGER": "4096",
    "MAS_MAX_TOKENS_BROWSER": "8192",
    "MAS_MAX_TOKENS_SYNTHESIZER": "8192",
    "MAS_MAX_TOKENS_COMPRESSOR": "4096",
    "MAS_SLM_REQUEST_TIMEOUT_S": "900",
}

VLLM_START_TIMEOUT_S = 1800.0  # first start downloads the weights (~9 GB)
THINKING_TEST_PROMPT = "What is 17 * 23? Answer with the number only."


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--thinking",
        required=True,
        choices=("on", "off"),
        help="Qwen3 thinking mode (the only difference between conditions)",
    )
    parser.add_argument(
        "--registry-key",
        default="qwen3-8b",
        help="Model registry key the eval runs as (its model_id is the name "
        "vLLM serves the weights under)",
    )
    parser.add_argument(
        "--weights",
        default="Qwen/Qwen3-8B-FP8",
        help="Hugging Face weights vLLM loads",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="Results folder name (default: <key>[-fp8]-think-<on|off>)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=f"{SMOKE_LIMIT} questions per benchmark -- a wiring check, not a result",
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument(
        "--no-r2", action="store_true", help="Don't upload runs/milestones to R2"
    )
    parser.add_argument(
        "--shutdown",
        action="store_true",
        help="Power the machine off at the end (also after a failure)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the vLLM and eval commands, start nothing",
    )
    return parser.parse_args(argv)


def label_for(args: argparse.Namespace) -> str:
    if args.label:
        return str(args.label)
    fp8 = "-fp8" if "fp8" in args.weights.lower() else ""
    return f"{args.registry_key}{fp8}-think-{args.thinking}"


def vllm_launch_args(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """(engine_args, server_args) for ART's vLLM runtime server."""
    engine = {
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        # Like ART's own serving: temperature 1 unless a request says
        # otherwise, not the model's generation_config.json defaults.
        "generation_config": "vllm",
    }
    server = {
        "enable_auto_tool_choice": True,
        "tool_call_parser": "hermes",
        # The trace goes to a separate response field in both conditions,
        # never into the reply text the pipeline parses.
        "reasoning_parser": "qwen3",
        "default_chat_template_kwargs": {"enable_thinking": args.thinking == "on"},
    }
    return engine, server


def vllm_command(
    args: argparse.Namespace, *, served_name: str
) -> tuple[list[str], dict[str, str], Path]:
    """Command, environment and working folder for ART's vLLM runtime
    server -- built by ART's own helpers, exactly as ART starts it."""
    from art import vllm_runtime

    engine, server = vllm_launch_args(args)
    config = vllm_runtime.VllmRuntimeLaunchConfig(
        base_model=args.weights,
        port=args.port,
        host="127.0.0.1",
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        served_model_name=served_name,
        engine_args=engine,
        server_args=server,
    )
    cmd = vllm_runtime.build_vllm_runtime_server_cmd(config)
    # Private in ART 0.5.20 (pinned): the env/cwd ART itself uses for this
    # process (isolated PATH and CUDA libraries of the runtime venv).
    env = dict(vllm_runtime._vllm_runtime_subprocess_env(cmd))
    env["CUDA_VISIBLE_DEVICES"] = config.visible_devices
    cwd = Path(vllm_runtime._vllm_runtime_subprocess_cwd(cmd))
    return cmd, env, cwd


def eval_argv(args: argparse.Namespace, *, python: str) -> list[str]:
    argv = [
        python,
        "scripts/run_milestone_eval.py",
        "--milestone", MILESTONE,
        "--models", args.registry_key,
        "--memory", "folding",
        "--benchmarks", BENCHMARKS,
        "--benchmark-limit", BENCHMARK_LIMITS,
        "--sampling-profile", "train",
    ]  # fmt: skip
    if args.smoke:
        argv += ["--smoke-limit", str(SMOKE_LIMIT)]
    return argv


def eval_env(
    args: argparse.Namespace, *, base: Mapping[str, str] | None = None
) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    env.update(GENERATION_ENV)
    env["MAS_SLM_BASE_URL"] = f"http://127.0.0.1:{args.port}/v1"
    return env


def thinking_problem(message: Mapping[str, Any], *, thinking: bool) -> str | None:
    """None if a chat reply shows thinking in the requested state, else why
    not. Reads both vLLM field names for the parsed trace."""
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    if "<think>" in content:
        return "<think> text in the reply -- the reasoning parser is not active"
    if not content.strip():
        return "empty reply text"
    if thinking and not reasoning.strip():
        return "thinking requested but the reply has no reasoning trace"
    if not thinking and reasoning.strip():
        return "thinking switched off but the reply has a reasoning trace"
    return None


def results_dir(args: argparse.Namespace, runs_dir: Path) -> Path:
    """Where run_milestone_eval.py writes (named after the registry key)."""
    return runs_dir / "milestones" / MILESTONE / args.registry_key


def check_no_leftover(args: argparse.Namespace, *, runs_dir: Path) -> None:
    leftover = results_dir(args, runs_dir)
    if leftover.exists():
        raise SystemExit(
            f"{leftover} already exists (an earlier, unfinished run?) -- a new "
            "eval would mix its files with it. Rename or remove it first."
        )


def finalize_outputs(
    args: argparse.Namespace, *, runs_dir: Path, serving: Mapping[str, Any]
) -> Path:
    """Move the eval's folder to its condition's name (adding a timestamp
    rather than overwriting an earlier run), with the milestone summary and
    a record of how the model was served."""
    src = results_dir(args, runs_dir)
    name = label_for(args) + ("-smoke" if args.smoke else "")
    dest = src.parent / name
    if dest.exists():
        dest = src.parent / f"{name}-{datetime.now(UTC):%Y%m%d-%H%M%S}"
    shutil.move(str(src), str(dest))
    summary = src.parent / "summary.parquet"
    if summary.exists():
        shutil.copy2(summary, dest / "summary.parquet")
    (dest / "serving.json").write_text(json.dumps(dict(serving), indent=2))
    return dest


def _port_open(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket() as s:
        s.settimeout(1.0)
        return s.connect_ex((host, port)) == 0


def _start_mcp_server(python: str, log_path: Path) -> subprocess.Popen[bytes] | None:
    from mas_deepr.config import get_settings

    port = get_settings().mcp_server_port
    if _port_open(port):
        print(f"MCP server already running on port {port}", flush=True)
        return None
    proc = subprocess.Popen(
        [python, "scripts/run_mcp_server.py"],
        cwd=PROJECT_ROOT,
        stdout=log_path.open("ab"),
        stderr=subprocess.STDOUT,
        start_new_session=True,  # own process group, so _stop can end it
    )
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"MCP server exited early -- see {log_path}")
        if _port_open(port):
            print(f"MCP server up on port {port}", flush=True)
            return proc
        time.sleep(2)
    raise SystemExit("MCP server didn't come up within 180 s")


def _wait_for_vllm(proc: subprocess.Popen[bytes], port: int, log_path: Path) -> None:
    deadline = time.monotonic() + VLLM_START_TIMEOUT_S
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"vLLM exited during start-up -- see {log_path}")
        try:
            with urllib.request.urlopen(url, timeout=5):
                print(f"vLLM up on port {port}", flush=True)
                return
        except (urllib.error.URLError, OSError):
            time.sleep(5)
    raise SystemExit(f"vLLM didn't come up within {VLLM_START_TIMEOUT_S:.0f} s")


def _check_thinking(args: argparse.Namespace, served_name: str) -> None:
    body = json.dumps(
        {
            "model": served_name,
            "messages": [{"role": "user", "content": THINKING_TEST_PROMPT}],
            "max_tokens": 4096,
        }
    ).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{args.port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        message = json.load(response)["choices"][0]["message"]
    problem = thinking_problem(message, thinking=args.thinking == "on")
    print(f"Thinking check: reply={message.get('content')!r}", flush=True)
    if problem:
        raise SystemExit(f"Thinking check failed ({problem}) -- not starting the eval")
    print(f"Thinking check passed (thinking {args.thinking})", flush=True)


def _stop(proc: subprocess.Popen[bytes] | None, name: str) -> None:
    if proc is None or proc.poll() is not None:
        return
    print(f"Stopping {name}", flush=True)
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        proc.terminate()
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.chdir(PROJECT_ROOT)
    # Same cache location and vLLM runner as scripts/run_queue.py.
    os.environ.setdefault("ART_MEGATRON_CACHE_ROOT", str(ART_CACHE_DIR))
    os.environ.setdefault("HF_HOME", str(ART_CACHE_DIR / "huggingface"))
    os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "0")
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from mas_deepr.config import get_model, get_settings

    spec = get_model(args.registry_key)
    if not spec.self_hosted:
        raise SystemExit(f"{args.registry_key} is not a self-hosted registry model")
    served_name = spec.model_id
    runs_dir = get_settings().runs_dir
    python = sys.executable
    label = label_for(args) + ("-smoke" if args.smoke else "")
    serving = {
        "registry_key": args.registry_key,
        "served_as": served_name,
        "weights": args.weights,
        "thinking": args.thinking,
        "smoke": args.smoke,
        "engine_args": vllm_launch_args(args)[0],
        "server_args": vllm_launch_args(args)[1],
        "generation_env": GENERATION_ENV,
    }

    if args.dry_run:
        cmd, _env, cwd = vllm_command(args, served_name=served_name)
        print("vLLM (cwd " + str(cwd) + "):\n  " + " ".join(cmd))
        print("eval:\n  " + " ".join(eval_argv(args, python=python)))
        print(
            "eval env overrides:",
            {**GENERATION_ENV, "MAS_SLM_BASE_URL": eval_env(args)["MAS_SLM_BASE_URL"]},
        )
        print(f"results -> {results_dir(args, runs_dir).parent / label}")
        return 0

    check_no_leftover(args, runs_dir=runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    vllm_log = runs_dir / f"vllm-{label}.log"
    mcp: subprocess.Popen[bytes] | None = None
    vllm: subprocess.Popen[bytes] | None = None
    exit_code = 1
    try:
        mcp = _start_mcp_server(python, runs_dir / f"mcp-{label}.log")
        cmd, env, cwd = vllm_command(args, served_name=served_name)
        print(
            f"Starting vLLM ({args.weights}, thinking {args.thinking}); "
            f"log: {vllm_log}",
            flush=True,
        )
        vllm = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=vllm_log.open("ab"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        _wait_for_vllm(vllm, args.port, vllm_log)
        _check_thinking(args, served_name)

        exit_code = subprocess.run(
            eval_argv(args, python=python), cwd=PROJECT_ROOT, env=eval_env(args)
        ).returncode
        if results_dir(args, runs_dir).exists():
            dest = finalize_outputs(args, runs_dir=runs_dir, serving=serving)
            print(f"Results: {dest}", flush=True)
        if exit_code != 0:
            print(f"Eval exited with code {exit_code}", flush=True)
        if not args.smoke and not args.no_r2:
            subprocess.run(
                [python, "scripts/sync_to_r2.py", "runs/milestones"], cwd=PROJECT_ROOT
            )
    finally:
        _stop(vllm, "vLLM")
        _stop(mcp, "MCP server")
        if args.shutdown:
            print("Shutting down", flush=True)
            subprocess.run(["sudo", "shutdown", "-h", "now"])
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
