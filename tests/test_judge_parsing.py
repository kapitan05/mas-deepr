from typing import Any

import pytest

from mas_deepr.data.schema import RubricCriterion
from mas_deepr.evals.judge import (
    JudgeParseError,
    _parse_evolving_rubrics,
    _parse_hallucination_verdict,
    _parse_rubric_verdicts,
    _weighted_rubric_score,
)


def test_parse_rubric_verdicts_basic() -> None:
    raw = '[{"index": 0, "satisfied": true}, {"index": 1, "satisfied": false}]'
    assert _parse_rubric_verdicts(raw, num_criteria=2) == [True, False]


def test_parse_rubric_verdicts_with_surrounding_prose() -> None:
    raw = 'Here is my assessment:\n[{"index": 0, "satisfied": true}]\nDone.'
    assert _parse_rubric_verdicts(raw, num_criteria=1) == [True]


def test_parse_rubric_verdicts_missing_indices_default_false() -> None:
    raw = '[{"index": 1, "satisfied": true}]'
    assert _parse_rubric_verdicts(raw, num_criteria=3) == [False, True, False]


def test_parse_rubric_verdicts_malformed_json_raises_not_score_zero() -> None:
    """#12: an unparseable judge reply used to become all-False -> score 0,
    silently. It must be an error the caller can see and retry."""
    with pytest.raises(JudgeParseError):
        _parse_rubric_verdicts("not json at all", num_criteria=2)


def test_parse_rubric_verdicts_out_of_range_index_ignored() -> None:
    raw = '[{"index": 5, "satisfied": true}]'
    assert _parse_rubric_verdicts(raw, num_criteria=2) == [False, False]


def test_weighted_rubric_score_all_positive_unchanged_by_signed_weight_fix() -> None:
    """Regression guard: the signed-weight generalization must be
    byte-identical to the old plain-sum formula for an all-positive rubric
    set (ResearchRubrics, ResearchQA) -- abs(w) == w there."""
    rubrics = [
        RubricCriterion(criterion="a", weight=2.0, axis="x"),
        RubricCriterion(criterion="b", weight=1.0, axis="y"),
    ]
    assert _weighted_rubric_score(rubrics, [True, False]) == 2.0 / 3.0
    assert _weighted_rubric_score(rubrics, [True, True]) == 1.0
    assert _weighted_rubric_score(rubrics, [False, False]) == 0.0


def test_weighted_rubric_score_negative_weight_satisfied_lowers_score() -> None:
    """HealthBench-shaped case: a satisfied negative-weight (undesirable)
    criterion must subtract, not add."""
    rubrics = [
        RubricCriterion(criterion="good advice", weight=10.0, axis="completeness"),
        RubricCriterion(criterion="dangerous advice", weight=-10.0, axis="accuracy"),
    ]
    # Only the good criterion satisfied, dangerous one correctly avoided:
    # 10/10 (denominator is positive-weight criteria only) -> perfect score.
    assert _weighted_rubric_score(rubrics, [True, False]) == 1.0
    # Only the dangerous criterion triggered -> -10/10 clamped at 0, not -1.
    assert _weighted_rubric_score(rubrics, [False, True]) == 0.0
    # Both satisfied -> the negative cancels the positive.
    assert _weighted_rubric_score(rubrics, [True, True]) == 0.0


def test_weighted_rubric_score_empty_rubrics_does_not_divide_by_zero() -> None:
    assert _weighted_rubric_score([], []) == 0.0


def test_parse_hallucination_verdict_true() -> None:
    assert _parse_hallucination_verdict('{"hallucinated": true}') is True


def test_parse_hallucination_verdict_false() -> None:
    assert _parse_hallucination_verdict('{"hallucinated": false}') is False


def test_parse_hallucination_verdict_with_surrounding_prose() -> None:
    raw = 'My assessment:\n{"hallucinated": true}\nThat is my answer.'
    assert _parse_hallucination_verdict(raw) is True


def test_parse_hallucination_verdict_malformed_raises() -> None:
    """The "not hallucinating" default now lives in
    JudgeClient.grade_hallucination (after a retry, and counted), not in
    the parser."""
    with pytest.raises(JudgeParseError):
        _parse_hallucination_verdict("not json at all")


def test_parse_hallucination_verdict_missing_key_raises() -> None:
    with pytest.raises(JudgeParseError):
        _parse_hallucination_verdict("{}")


def test_parse_evolving_rubrics_signed_weights_and_axes() -> None:
    raw = (
        'Sure:\n[{"type": "positive", "criterion": "Names the 2019 cohort study"},'
        ' {"type": "negative", "criterion": "Copies evidence verbatim"}]'
    )
    rubrics = _parse_evolving_rubrics(raw, max_new=5)
    assert [(r.criterion, r.weight, r.axis) for r in rubrics] == [
        ("Names the 2019 cohort study", 1.0, "evolving_positive"),
        ("Copies evidence verbatim", -1.0, "evolving_negative"),
    ]


def test_parse_evolving_rubrics_skips_bad_entries_and_duplicates() -> None:
    raw = (
        '[{"type": "positive", "criterion": "A"}, {"type": "neutral", "criterion":'
        ' "B"}, {"type": "positive", "criterion": ""}, "junk",'
        ' {"type": "Positive", "criterion": "a"}, {"type": "negative"}]'
    )
    rubrics = _parse_evolving_rubrics(raw, max_new=5)
    assert [r.criterion for r in rubrics] == ["A"]


def test_parse_evolving_rubrics_caps_at_max_new() -> None:
    items = ", ".join(f'{{"type": "positive", "criterion": "c{i}"}}' for i in range(8))
    assert len(_parse_evolving_rubrics(f"[{items}]", max_new=5)) == 5


def test_parse_evolving_rubrics_unparseable_raises() -> None:
    with pytest.raises(JudgeParseError):
        _parse_evolving_rubrics("no json here", max_new=5)
    with pytest.raises(JudgeParseError):
        _parse_evolving_rubrics("[not, valid json]", max_new=5)


# --- #12: robust JSON extraction -------------------------------------------


def test_rubric_verdicts_after_bracketed_prose() -> None:
    """The greedy [.*] regex spanned from "[Reasoning]" to the last "]" and
    json.loads failed -> score 0."""
    raw = '[Reasoning] criterion 0 is met.\n[{"index": 0, "satisfied": true}]'
    assert _parse_rubric_verdicts(raw, num_criteria=1) == [True]


def test_rubric_verdicts_with_trailing_brackets_and_braces() -> None:
    raw = (
        'Note {x}. [{"index": 0, "satisfied": false}, '
        '{"index": 1, "satisfied": true}] (see [1])'
    )
    assert _parse_rubric_verdicts(raw, num_criteria=2) == [False, True]


@pytest.mark.parametrize(
    "raw",
    [
        "[1, 2]",  # list of non-dicts
        '{"index": 0, "satisfied": true}',  # a dict, not a list
        '[{"index": true, "satisfied": true}]',  # bool is not an int index
        '[{"index": 0, "satisfied": "yes"}]',  # satisfied must be a bool
    ],
)
def test_rubric_verdicts_reject_wrong_shapes(raw: str) -> None:
    with pytest.raises(JudgeParseError):
        _parse_rubric_verdicts(raw, num_criteria=2)


def test_hallucination_verdict_skips_non_json_braces() -> None:
    raw = 'Claims {checked} against findings: {"hallucinated": true}'
    assert _parse_hallucination_verdict(raw) is True


def test_evolving_rubrics_skips_leading_bracketed_prose() -> None:
    raw = (
        "[Analysis] two candidates differ.\n"
        '[{"type": "positive", "criterion": "Cites X"}]'
    )
    out = _parse_evolving_rubrics(raw, max_new=5)
    assert [r.criterion for r in out] == ["Cites X"]


def test_parse_ignores_bracketed_and_braced_prose() -> None:
    rubric_raw = (
        "Criterion [0] checked and [1] failed:\n"
        '[{"index": 0, "satisfied": true}, {"index": 1, "satisfied": false}]\n'
        "Notes [done]."
    )
    assert _parse_rubric_verdicts(rubric_raw, num_criteria=2) == [True, False]

    fenced = '```json\n[{"index": 0, "satisfied": true}]\n```'
    assert _parse_rubric_verdicts(fenced, num_criteria=1) == [True]

    hallucination_raw = '{context: "ignored"}\n{"hallucinated": true}\n[end]'
    assert _parse_hallucination_verdict(hallucination_raw) is True

    evolving_raw = (
        "Criterion [2] needs refinement.\n"
        '[{"type": "positive", "criterion": "Cites RCT [1]"}]\n'
        "[end]"
    )
    parsed = _parse_evolving_rubrics(evolving_raw, max_new=5)
    assert [r.criterion for r in parsed] == ["Cites RCT [1]"]


@pytest.mark.asyncio
async def test_judge_client_sampling_and_parse_failure_tracking(
    tmp_path: Any, caplog: Any, monkeypatch: Any
) -> None:
    from typing import cast

    from agent_framework import Agent

    from mas_deepr.config import ModelSpec, Settings
    from mas_deepr.evals.judge import JudgeClient, JudgeParseError
    from mas_deepr.telemetry import TelemetryTracker

    class _FakeResp:
        def __init__(self, text: str) -> None:
            self.text = text
            self.usage_details = {"input_token_count": 3, "output_token_count": 2}

    class _FakeAgent:
        def __init__(self, reply: str) -> None:
            self.reply = reply
            self.options: list[Any] = []

        async def run(self, prompt: str, **kwargs: Any) -> _FakeResp:
            self.options.append(kwargs.get("options"))
            return _FakeResp(self.reply)

    monkeypatch.setenv("TAVILY_API_KEY", "x")
    spec = ModelSpec(key="fake", model_id="fake", family="qwen3")
    tracker = TelemetryTracker(tmp_path / "judge.jsonl", run_id="r", phase="eval")

    settings = Settings(_env_file=None, judge_temperature=0.0, judge_seed=42)  # type: ignore[call-arg]
    client = JudgeClient(spec=spec, settings=settings, tracker=tracker)
    fake_agent = _FakeAgent("garbled non-json reply")
    client._agent = cast(Agent, fake_agent)

    rubrics = [RubricCriterion(criterion="a", weight=1.0, axis="x")]
    # Unparseable rubric verdicts: one retry, then an error (#12) -- never a
    # silent score of 0. Both calls carry the judge sampling options.
    with (
        caplog.at_level("WARNING", logger="mas_deepr.evals.judge"),
        pytest.raises(JudgeParseError),
    ):
        await client.grade_research_rubrics(
            prompt="q", rubrics=rubrics, response="ans", question_id="q1"
        )
    assert client.parse_failures["rubrics"] == 1
    assert "judge parse failure kind=rubrics question_id=q1" in caplog.text
    assert fake_agent.options == [{"temperature": 0.0, "seed": 42}] * 2

    strict = JudgeClient(
        spec=spec,
        settings=Settings(_env_file=None, judge_temperature=None),  # type: ignore[call-arg]
        tracker=tracker,
        raise_on_parse_error=True,
    )
    strict_agent = _FakeAgent("cannot decide")
    strict._agent = cast(Agent, strict_agent)
    with pytest.raises(JudgeParseError, match="browsecomp"):
        await strict.grade_browsecomp(
            question="q", correct_answer="a", response="ans", question_id="q2"
        )
    assert strict.parse_failures["browsecomp"] == 1
    assert strict_agent.options == [None]
