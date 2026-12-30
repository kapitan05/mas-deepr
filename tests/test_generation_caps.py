"""Item 8: per-role output caps, train/eval sampling profiles, truncation
accounting, timeout sizing and error-path latency -- fake agents, no LLM."""

import asyncio
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from agent_framework import Agent

from mas_deepr.agents import build_pipeline
from mas_deepr.agents.topology import ResearchPipeline, run_pipeline
from mas_deepr.config import ModelSpec, Settings
from mas_deepr.telemetry import TelemetryTracker, read_telemetry

_SELF_HOSTED = ModelSpec(key="qwen", model_id="Qwen/Qwen3-4B", family="qwen3")
_HOSTED = ModelSpec(
    key="frontier",
    model_id="gpt-x",
    family="frontier",
    self_hosted=False,
    api_key_env="OPENAI_API_KEY",
)
_CAPS = {"manager": 512, "browser": 1024, "synthesizer": 2048}
_EVAL_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "extra_body": {"top_k": 20}}


class _Resp:
    def __init__(self, text: str, finish_reason: str | None = "stop") -> None:
        self.text = text
        self.finish_reason = finish_reason
        self.usage_details = {"input_token_count": 1, "output_token_count": 1}


class _RecordingAgent:
    def __init__(self, replies: list[Any]) -> None:
        self._replies = iter(replies)
        self.options: list[dict[str, Any] | None] = []

    async def run(self, prompt: str, *, options: Any = None, **kw: Any) -> _Resp:
        self.options.append(options)
        reply = next(self._replies)
        if isinstance(reply, BaseException):
            await asyncio.sleep(0.02)
            raise reply
        return reply if isinstance(reply, _Resp) else _Resp(reply)


def _pipeline(
    tmp_path: Path,
    *,
    browser_replies: list[Any] | None = None,
    sampling: dict[str, Any] | None = None,
) -> tuple[ResearchPipeline, dict[str, _RecordingAgent]]:
    agents = {
        "manager": _RecordingAgent(["1. What is X?"]),
        "browser": _RecordingAgent(browser_replies or ["Finding"]),
        "synthesizer": _RecordingAgent(["Final"]),
    }
    pipeline = ResearchPipeline(
        manager=cast(Agent, agents["manager"]),
        browser=cast(Agent, agents["browser"]),
        synthesizer=cast(Agent, agents["synthesizer"]),
        spec=_SELF_HOSTED,
        tracker=TelemetryTracker(tmp_path / "t.jsonl", run_id="r", phase="test"),
        role_max_tokens=dict(_CAPS),
        sampling_options=sampling or {},
    )
    return pipeline, agents


@pytest.mark.asyncio
@pytest.mark.parametrize("capture_logprobs", [False, True])
async def test_every_role_call_sends_its_max_tokens(
    tmp_path: Path, capture_logprobs: bool
) -> None:
    pipeline, agents = _pipeline(tmp_path)
    await run_pipeline(
        pipeline, "q", question_id="q1", capture_logprobs=capture_logprobs
    )
    for role, agent in agents.items():
        (options,) = agent.options
        assert options is not None
        assert options["max_tokens"] == _CAPS[role]
        assert ("logprobs" in options) is capture_logprobs


@pytest.mark.asyncio
async def test_eval_sampling_merges_with_training_extra_body(tmp_path: Path) -> None:
    pipeline, agents = _pipeline(tmp_path, sampling=_EVAL_SAMPLING)
    await run_pipeline(pipeline, "q", question_id="q1", capture_logprobs=True)
    (options,) = agents["browser"].options
    assert options is not None
    assert options["temperature"] == 0.7
    assert options["top_p"] == 0.8
    assert options["extra_body"] == {"top_k": 20, "return_token_ids": True}


@pytest.mark.asyncio
async def test_truncated_reply_is_flagged_on_turn_and_telemetry(
    tmp_path: Path,
) -> None:
    pipeline, _ = _pipeline(
        tmp_path, browser_replies=[_Resp("rambling...", finish_reason="length")]
    )
    result = await run_pipeline(pipeline, "q", question_id="q1", capture_logprobs=True)
    truncated = {role: turn.truncated for role, turn in result.role_turns}
    assert truncated == {"manager": False, "browser": True, "synthesizer": False}
    rows = read_telemetry(tmp_path / "t.jsonl")
    assert rows.filter(rows["role"] == "browser")["truncated"].to_list() == [True]


@pytest.mark.asyncio
async def test_failed_call_records_its_real_latency(tmp_path: Path) -> None:
    """8e: the error path recorded latency inside the Timer block -> 0."""
    pipeline, _ = _pipeline(tmp_path, browser_replies=[TimeoutError("60 s")])
    with pytest.raises(TimeoutError):
        await run_pipeline(pipeline, "q", question_id="q1")
    rows = read_telemetry(tmp_path / "t.jsonl")
    failed = rows.filter(rows["error"].is_not_null())
    assert failed["latency_s"][0] >= 0.02


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    return Settings()


def test_build_pipeline_eval_profile_self_hosted(
    settings: Settings, tmp_path: Path
) -> None:
    settings.sampling_profile = "eval"
    p = build_pipeline(spec=_SELF_HOSTED, settings=settings, tracker=_t(tmp_path))
    assert p.sampling_options == _EVAL_SAMPLING
    assert p.role_max_tokens == {
        "manager": 512,
        "browser": 1024,
        "browser_recovery": 1024,
        "synthesizer": 2048,
        "compressor": 1024,
    }


def test_build_pipeline_train_profile_sends_no_sampling_params(
    settings: Settings, tmp_path: Path
) -> None:
    """GRPO must sample from the model's true distribution: no top-p/top-k."""
    settings.sampling_profile = "train"
    p = build_pipeline(spec=_SELF_HOSTED, settings=settings, tracker=_t(tmp_path))
    assert p.sampling_options == {}
    assert p.role_max_tokens["browser"] == 1024


def test_build_pipeline_hosted_spec_gets_no_qwen_sampling_or_caps(
    settings: Settings, tmp_path: Path
) -> None:
    settings.sampling_profile = "eval"
    p = build_pipeline(spec=_HOSTED, settings=settings, tracker=_t(tmp_path))
    assert p.sampling_options == {}
    assert p.role_max_tokens == {}


def test_self_hosted_client_uses_the_longer_slm_timeout(settings: Settings) -> None:
    from mas_deepr.llm import build_chat_client

    self_hosted = build_chat_client(_SELF_HOSTED, settings)
    hosted = build_chat_client(_HOSTED, settings)
    assert _read_timeout(self_hosted) == settings.slm_request_timeout_s == 180.0
    assert _read_timeout(hosted) == settings.llm_request_timeout_s


def _read_timeout(client: Any) -> float:
    timeout = client.client.timeout
    assert isinstance(timeout, httpx.Timeout) and timeout.read is not None
    return timeout.read


def _t(tmp_path: Path) -> TelemetryTracker:
    return TelemetryTracker(tmp_path / "t.jsonl", run_id="r", phase="test")


def _checkpoint_spec(monkeypatch: pytest.MonkeyPatch) -> ModelSpec:
    """An ART checkpoint (GRPO arm or step 0) is routed like a hosted API
    (self_hosted=False, api_base_url) but is a vLLM endpoint: it must get the
    same caps, sampling profile and timeout as the self-hosted base model."""
    from mas_deepr.rl.checkpoint_serving import CHECKPOINT_API_KEY_ENV, checkpoint_spec

    monkeypatch.setenv(CHECKPOINT_API_KEY_ENV, "EMPTY")
    return checkpoint_spec(
        model_key="arm-s3-step100",
        inference_name="arm-s3:step100",
        base_url="http://localhost:8000/v1",
        base_model="Qwen/Qwen3-4B-Instruct-2507",
    )


def test_checkpoint_spec_gets_eval_sampling_and_caps(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings.sampling_profile = "eval"
    spec = _checkpoint_spec(monkeypatch)
    p = build_pipeline(spec=spec, settings=settings, tracker=_t(tmp_path))
    assert p.sampling_options == _EVAL_SAMPLING
    assert p.role_max_tokens["synthesizer"] == 2048


def test_checkpoint_client_uses_the_longer_slm_timeout(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mas_deepr.llm import build_chat_client

    client = build_chat_client(_checkpoint_spec(monkeypatch), settings)
    assert _read_timeout(client) == settings.slm_request_timeout_s
