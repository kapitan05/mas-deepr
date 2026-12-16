"""Explicit sampling options reach every agent call (eval reproducibility)."""

from pathlib import Path
from typing import Any, cast

import pytest
from agent_framework import Agent

from mas_deepr.agents.topology import ResearchPipeline, run_pipeline, sampling_options
from mas_deepr.config import Settings
from mas_deepr.config.models import ModelSpec
from mas_deepr.telemetry import TelemetryTracker

_SPEC = ModelSpec(key="fake-model", model_id="fake/model", family="qwen3")


class _Resp:
    def __init__(self, text: str) -> None:
        self.text = text
        self.usage_details = {"input_token_count": 1, "output_token_count": 1}


class _Agent:
    def __init__(self, texts: list[str]) -> None:
        self._texts = iter(texts)
        self.options: list[Any] = []

    async def run(self, prompt: str, **kwargs: Any) -> _Resp:
        self.options.append(kwargs.get("options"))
        return _Resp(next(self._texts))


def test_sampling_options_only_set_values() -> None:
    assert sampling_options(Settings(_env_file=None)) == {}  # type: ignore[call-arg]
    settings = Settings(_env_file=None, llm_temperature=0.0, llm_seed=7)  # type: ignore[call-arg]
    assert sampling_options(settings) == {"temperature": 0.0, "seed": 7}


@pytest.mark.asyncio
async def test_every_role_call_gets_sampling(tmp_path: Path) -> None:
    manager, browser = _Agent(["1. a?"]), _Agent(["finding"])
    synthesizer = _Agent(["FINAL ANSWER: x"])
    pipeline = ResearchPipeline(
        manager=cast(Agent, manager),
        browser=cast(Agent, browser),
        synthesizer=cast(Agent, synthesizer),
        spec=_SPEC,
        tracker=TelemetryTracker(tmp_path / "t.jsonl", run_id="r", phase="dev"),
        sampling={"temperature": 0.0, "top_p": 1.0, "seed": 1},
    )
    await run_pipeline(pipeline, "q", question_id="q1")
    for agent in (manager, browser, synthesizer):
        assert agent.options == [{"temperature": 0.0, "top_p": 1.0, "seed": 1}]


@pytest.mark.asyncio
async def test_default_pipeline_sends_no_options(tmp_path: Path) -> None:
    manager, browser = _Agent(["1. a?"]), _Agent(["finding"])
    synthesizer = _Agent(["FINAL ANSWER: x"])
    pipeline = ResearchPipeline(
        manager=cast(Agent, manager),
        browser=cast(Agent, browser),
        synthesizer=cast(Agent, synthesizer),
        spec=_SPEC,
        tracker=TelemetryTracker(tmp_path / "t.jsonl", run_id="r", phase="dev"),
    )
    await run_pipeline(pipeline, "q", question_id="q1")
    assert manager.options == [None]
