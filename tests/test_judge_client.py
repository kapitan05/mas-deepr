"""JudgeClient retry / failure handling (#12) with a fake agent -- no network."""

from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from mas_deepr.config import ModelSpec
from mas_deepr.data.schema import RubricCriterion
from mas_deepr.evals.judge import JudgeClient, JudgeParseError
from mas_deepr.telemetry import TelemetryTracker, read_telemetry

_SPEC = ModelSpec(key="judge", model_id="judge/model", family="frontier")
_RUBRICS = [RubricCriterion(criterion="c", weight=1.0, axis="a")]


class _Resp:
    def __init__(self, text: str) -> None:
        self.text = text
        self.usage_details = {"input_token_count": 1, "output_token_count": 1}


class _ScriptedAgent:
    def __init__(self, replies: list[Any]) -> None:
        self._replies = iter(replies)
        self.prompts: list[str] = []

    async def run(self, prompt: str, **kwargs: Any) -> _Resp:
        self.prompts.append(prompt)
        reply = next(self._replies)
        if isinstance(reply, BaseException):
            raise reply
        return _Resp(reply)


def _judge(tmp_path: Path, replies: list[Any]) -> tuple[JudgeClient, _ScriptedAgent]:
    judge = object.__new__(JudgeClient)
    agent = _ScriptedAgent(replies)
    judge._agent = agent  # type: ignore[assignment]
    judge._spec = _SPEC
    judge._tracker = TelemetryTracker(tmp_path / "t.jsonl", run_id="r", phase="test")
    judge._sampling = {}
    judge._raise_on_parse_error = False
    judge.parse_failures = Counter()
    return judge, agent


@pytest.mark.asyncio
async def test_unparseable_reply_is_retried_once_asking_for_only_json(
    tmp_path: Path,
) -> None:
    judge, agent = _judge(
        tmp_path, ["I think it is fine.", '[{"index": 0, "satisfied": true}]']
    )
    score, _ = await judge.grade_research_rubrics(
        prompt="p", rubrics=_RUBRICS, response="r", question_id="q"
    )
    assert score == 1.0
    assert len(agent.prompts) == 2
    assert agent.prompts[1].rstrip().endswith("Return only the JSON.")


@pytest.mark.asyncio
async def test_rubric_grading_raises_after_two_unparseable_replies(
    tmp_path: Path,
) -> None:
    judge, _ = _judge(tmp_path, ["nope", "still nope"])
    with pytest.raises(JudgeParseError):
        await judge.grade_research_rubrics(
            prompt="p", rubrics=_RUBRICS, response="r", question_id="q"
        )


@pytest.mark.asyncio
async def test_hallucination_parse_failure_returns_none_not_a_penalty(
    tmp_path: Path,
) -> None:
    """Caller keeps the "not hallucinating" default but can count it."""
    judge, _ = _judge(tmp_path, ["?", "??"])
    verdict = await judge.grade_hallucination(
        question="q", findings=[], response="r", question_id="q"
    )
    assert verdict is None


@pytest.mark.asyncio
async def test_evolving_rubrics_parse_failure_returns_none(tmp_path: Path) -> None:
    judge, _ = _judge(tmp_path, ["?", "??"])
    out = await judge.generate_evolving_rubrics(
        prompt="p", rubrics=_RUBRICS, candidates=[([], "a")], question_id="q"
    )
    assert out is None


@pytest.mark.asyncio
async def test_failed_judge_call_is_recorded_in_telemetry(tmp_path: Path) -> None:
    judge, _ = _judge(tmp_path, [TimeoutError("judge timed out")])
    with pytest.raises(TimeoutError):
        await judge.grade_research_rubrics(
            prompt="p", rubrics=_RUBRICS, response="r", question_id="q"
        )
    rows = read_telemetry(tmp_path / "t.jsonl")
    assert rows.height == 1
    assert rows["role"][0] == "judge"
    assert "TimeoutError" in rows["error"][0]


@pytest.mark.asyncio
async def test_failed_judge_call_records_real_latency(tmp_path: Path) -> None:
    class _SlowFailingAgent:
        async def run(self, prompt: str, **kwargs: Any) -> Any:
            import asyncio

            await asyncio.sleep(0.02)
            raise TimeoutError("judge timed out")

    judge, _ = _judge(tmp_path, [])
    judge._agent = _SlowFailingAgent()  # type: ignore[assignment]
    with pytest.raises(TimeoutError):
        await judge.grade_research_rubrics(
            prompt="p", rubrics=_RUBRICS, response="r", question_id="q"
        )
    rows = read_telemetry(tmp_path / "t.jsonl")
    assert rows["latency_s"][0] >= 0.02
