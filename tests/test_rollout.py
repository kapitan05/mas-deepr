"""Pure, infra-free tests for the ART rollout wrapper.

``rollout_fn``/``run_rollout_group`` need a live ART backend + served model
and are explicitly not exercised here (see rl/rollout.py's own docstring
for that status) -- this only covers the deterministic conversion logic.

Marked ``art`` (excluded from the default suite by ``addopts`` in
pyproject.toml) for a confirmed reason, not a hypothetical one: importing
``art`` monkeypatches ``transformers.masking_utils`` process-globally, which
breaks plain-``transformers`` forward passes (``test_cold_start.py``,
``test_dpo.py``) for the rest of the interpreter once triggered. Run
ART-touching tests in their own process: ``uv run pytest tests/ -m art``.
"""

import asyncio
import time
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    # Type-checking only -- never executes, so this can't trigger the
    # transformers.masking_utils monkeypatch described above. Needed
    # because two fake_rollout_fn helpers below annotate their return type
    # as "art.Trajectory" (a forward-ref string, resolved only by mypy).
    import art

pytestmark = pytest.mark.art


def test_build_trajectory_from_result_carries_reward_and_metadata() -> None:
    # Imported lazily, inside the test body: importing ``rl.rollout`` (and
    # therefore ``art``) must not happen at collection time, only when this
    # ``art``-marked test actually runs -- see the module docstring above.
    from mas_deepr.agents.topology import PipelineResult
    from mas_deepr.rl.rollout import build_trajectory_from_result

    result = PipelineResult(
        question_id="q1",
        question="What is the capital of France?",
        sub_questions=["Where is Paris?"],
        findings=["Paris is the capital of France."],
        final_answer="Paris",
        memory_strategy="folding",
    )
    trajectory = build_trajectory_from_result(
        question=result.question, result=result, reward=0.85
    )

    assert trajectory.reward == 0.85
    assert trajectory.metadata["question_id"] == "q1"
    assert trajectory.metadata["memory_strategy"] == "folding"
    assert trajectory.metadata["num_sub_questions"] == 1
    assert trajectory.metadata["final_answer"] == "Paris"
    assert trajectory.metrics["num_sub_questions"] == 1.0
    assert trajectory.metrics["num_raw_findings"] == 0.0
    contents = [
        m["content"]  # type: ignore[index]
        for m in trajectory.messages_and_choices
    ]
    assert result.question in contents
    assert result.final_answer in contents


class _FakeContent:
    """Duck-typed stand-in for a MAF ``Content`` item -- deliberately not
    importing ``agent_framework`` here, so this test doesn't couple to its
    exact internals, only to the ``type``/``raw_representation`` attributes
    ``choice_from_message`` reads via ``getattr``."""

    def __init__(self, type_: str, raw_representation: object = None) -> None:
        self.type = type_
        self.raw_representation = raw_representation


class _FakeMessage:
    """Duck-typed stand-in for a MAF ``Message``."""

    def __init__(self, role: str, text: str, contents: list[_FakeContent]) -> None:
        self.role = role
        self.text = text
        self.contents = contents


def _fake_choice(content: str) -> object:
    from openai.types.chat.chat_completion import Choice
    from openai.types.chat.chat_completion_message import ChatCompletionMessage

    return Choice(
        finish_reason="stop",
        index=0,
        message=ChatCompletionMessage(role="assistant", content=content),
    )


def _all_entries(trajectory: Any) -> list[Any]:
    """Every entry across the trajectory's histories, in call order -- one
    history per agent call since #8d."""
    return [
        *trajectory.messages_and_choices,
        *(
            entry
            for history in trajectory.additional_histories
            for entry in history.messages_and_choices
        ),
    ]


def test_build_trajectory_from_result_uses_real_role_turns_when_present() -> None:
    from mas_deepr.agents.topology import AgentTurn, PipelineResult
    from mas_deepr.rl.rollout import build_trajectory_from_result

    manager_choice = _fake_choice("1. Where is Paris?")
    manager_turn = AgentTurn(
        text="1. Where is Paris?",
        messages=[
            _FakeMessage("user", "What is the capital of France?", []),
            _FakeMessage(
                "assistant",
                "1. Where is Paris?",
                [_FakeContent("text", raw_representation=manager_choice)],
            ),
        ],
    )
    # A pure tool-call turn (no text content) -- no Choice to be found,
    # per choice_from_message's documented limitation.
    browser_turn = AgentTurn(
        text="",
        messages=[
            _FakeMessage("user", "Where is Paris?", []),
            _FakeMessage(
                "assistant",
                "",
                [_FakeContent("function_call", raw_representation=object())],
            ),
            _FakeMessage("tool", "Paris is in France.", []),
        ],
    )
    synth_choice = _fake_choice("Paris")
    synth_turn = AgentTurn(
        text="Paris",
        messages=[
            _FakeMessage("user", "synthesize", []),
            _FakeMessage(
                "assistant",
                "Paris",
                [_FakeContent("text", raw_representation=synth_choice)],
            ),
        ],
    )

    result = PipelineResult(
        question_id="q1",
        question="What is the capital of France?",
        sub_questions=["Where is Paris?"],
        final_answer="Paris",
        role_turns=[
            ("manager", manager_turn),
            ("browser", browser_turn),
            ("synthesizer", synth_turn),
        ],
    )

    trajectory = build_trajectory_from_result(
        question=result.question, result=result, reward=0.85
    )

    assert trajectory.reward == 0.85
    assert trajectory.metrics["num_role_turns"] == 3.0

    from openai.types.chat.chat_completion import Choice as OpenAIChoice

    real_choices = [m for m in _all_entries(trajectory) if isinstance(m, OpenAIChoice)]
    # Manager's and Synthesizer's text turns became real, trainable Choices;
    # the Browser's pure tool-call turn did not (no text content).
    assert real_choices == [manager_choice, synth_choice]

    # The Browser's tool-call turn is still present, just as untrained
    # plain-dict context, not silently dropped.
    plain_dicts = [
        m for m in _all_entries(trajectory) if not isinstance(m, OpenAIChoice)
    ]
    assert any(d["content"] == "Paris is in France." for d in plain_dicts)


def test_build_trajectory_from_result_trains_pure_tool_call_when_choice_present() -> (
    None
):
    """With rl/trainable_client.py's TrainableOpenAIChatCompletionClient (a
    real pipeline built with trainable=True), a pure tool-call turn's
    function_call content carries a real Choice -- confirms
    choice_from_message picks it up and the turn becomes a trainable span,
    not untrained context like the sibling test above (which simulates
    MAF's stock client, no Choice on the function_call content)."""
    from mas_deepr.agents.topology import AgentTurn, PipelineResult
    from mas_deepr.rl.rollout import build_trajectory_from_result

    tool_call_choice = _fake_choice("")  # content empty -- pure tool call
    browser_turn = AgentTurn(
        text="",
        messages=[
            _FakeMessage("user", "Where is Paris?", []),
            _FakeMessage(
                "assistant",
                "",
                [_FakeContent("function_call", raw_representation=tool_call_choice)],
            ),
            _FakeMessage("tool", "Paris is in France.", []),
        ],
    )
    result = PipelineResult(
        question_id="q1",
        question="Where is Paris?",
        final_answer="Paris",
        role_turns=[("browser", browser_turn)],
    )
    trajectory = build_trajectory_from_result(
        question=result.question, result=result, reward=0.5
    )
    from openai.types.chat.chat_completion import Choice as OpenAIChoice

    real_choices = [
        m for m in trajectory.messages_and_choices if isinstance(m, OpenAIChoice)
    ]
    assert real_choices == [tool_call_choice]


class _RecordingPipeline:
    """Stands in for the real ``ResearchPipeline`` -- ``run_pipeline`` is
    monkeypatched below, so nothing ever inspects this beyond identity."""


async def _fake_run_pipeline(pipeline: object, prompt: str, **kwargs: object) -> object:
    from mas_deepr.agents.topology import PipelineResult

    return PipelineResult(
        question_id=str(kwargs.get("question_id", "")),
        question=prompt,
        final_answer="FINAL ANSWER: Paris",
    )


def _make_model(monkeypatch: pytest.MonkeyPatch) -> object:
    """A TrainableModel with get_step/get_inference_name faked out --
    both need a real registered backend on the actual class (confirmed
    live: calling either on an unregistered model raises "Model is not
    registered with the Backend"), which none of these tests set up.
    Patched at the class level since pydantic models reject arbitrary
    instance attribute assignment for non-field names.
    """
    import art

    async def _fake_get_step(self: object) -> int:
        return 0

    def _fake_get_inference_name(self: object, step: int | None = None) -> str:
        return "fake-inference-model"

    monkeypatch.setattr(art.TrainableModel, "get_step", _fake_get_step)
    monkeypatch.setattr(
        art.TrainableModel, "get_inference_name", _fake_get_inference_name
    )
    # run_name required as of openpipe-art 0.5.20 (was optional on 0.5.18
    # this was originally written against) -- same value as name, matching
    # train_grpo.py's established convention.
    return art.TrainableModel(name="m", run_name="m", project="p", base_model="b")


def _fake_judge_and_tracker() -> tuple[object, object]:
    """rollout_fn's dispatch either never touches these (verifiable path,
    or the no-op tests below) or only passes them through to a
    monkeypatched scorer -- a bare object() stands in fine either way,
    cast past the real JudgeClient/TelemetryTracker types."""
    from typing import cast

    from mas_deepr.evals.judge import JudgeClient
    from mas_deepr.telemetry import TelemetryTracker

    return cast(JudgeClient, object()), cast(TelemetryTracker, object())


@pytest.mark.asyncio
async def test_rollout_fn_spec_inherits_registry_behaviour_for_base_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Llama 3.1 8B rollout must get the same per-model fixes as its eval
    spec (single_tool_call_per_turn, supports_code_exec=False) -- otherwise
    rollouts 400 on multi-call turns and re-enable the garbled run_python."""
    import art

    from mas_deepr.config import ModelSpec
    from mas_deepr.data.schema import Question
    from mas_deepr.rl import rollout as rollout_mod

    captured: dict[str, ModelSpec] = {}

    def fake_build_pipeline(*, spec: ModelSpec, **kwargs: object) -> object:
        captured["spec"] = spec
        return _RecordingPipeline()

    monkeypatch.setattr(rollout_mod, "build_pipeline", fake_build_pipeline)
    monkeypatch.setattr(rollout_mod, "run_pipeline", _fake_run_pipeline)
    _make_model(monkeypatch)  # patches get_step/get_inference_name
    model: art.TrainableModel[Any, Any] = art.TrainableModel(
        name="m",
        run_name="m",
        project="p",
        base_model="meta-llama/Llama-3.1-8B-Instruct",
    )
    question = Question(
        question_id="q1", source="musique", split="train", prompt="p", answer="Paris"
    )
    judge, tracker = _fake_judge_and_tracker()

    await rollout_mod.rollout_fn(
        model,
        question,
        judge=judge,  # type: ignore[arg-type]
        tracker=tracker,  # type: ignore[arg-type]
    )

    spec = captured["spec"]
    assert spec.single_tool_call_per_turn is True
    assert spec.supports_code_exec is False
    assert spec.key == "m"  # serving identity still from ART
    assert spec.model_id == "fake-inference-model"
    assert spec.self_hosted is True  # -> ART's inference_base_url, not W&B Inference


@pytest.mark.asyncio
async def test_rollout_fn_sets_tool_scope_on_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test: rollout.py used to build its own Settings without
    ever calling get_tool_scope, silently falling through to the "general"
    class default and exposing GRPO rollouts to web_search/SearXNG at
    training volume."""
    from mas_deepr.config import Settings, get_tool_scope
    from mas_deepr.data.schema import Question
    from mas_deepr.rl import rollout as rollout_mod

    captured: dict[str, Settings] = {}

    def fake_build_pipeline(
        *, spec: object, settings: Settings, **kwargs: object
    ) -> object:
        captured["settings"] = settings
        return _RecordingPipeline()

    monkeypatch.setattr(rollout_mod, "build_pipeline", fake_build_pipeline)
    monkeypatch.setattr(rollout_mod, "run_pipeline", _fake_run_pipeline)

    model = _make_model(monkeypatch)
    question = Question(
        question_id="q1", source="musique", split="train", prompt="p", answer="Paris"
    )
    judge, tracker = _fake_judge_and_tracker()

    await rollout_mod.rollout_fn(
        model,  # type: ignore[arg-type]
        question,
        judge=judge,  # type: ignore[arg-type]
        tracker=tracker,  # type: ignore[arg-type]
        tool_scope="general",
    )
    assert captured["settings"].mcp_enabled_tools == get_tool_scope("general")


@pytest.mark.asyncio
async def test_rollout_fn_defaults_to_wiki_paper_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mas_deepr.config import Settings, get_tool_scope
    from mas_deepr.data.schema import Question
    from mas_deepr.rl import rollout as rollout_mod

    captured: dict[str, Settings] = {}

    def fake_build_pipeline(
        *, spec: object, settings: Settings, **kwargs: object
    ) -> object:
        captured["settings"] = settings
        return _RecordingPipeline()

    monkeypatch.setattr(rollout_mod, "build_pipeline", fake_build_pipeline)
    monkeypatch.setattr(rollout_mod, "run_pipeline", _fake_run_pipeline)

    model = _make_model(monkeypatch)
    question = Question(
        question_id="q1", source="musique", split="train", prompt="p", answer="Paris"
    )
    judge, tracker = _fake_judge_and_tracker()
    await rollout_mod.rollout_fn(
        model,  # type: ignore[arg-type]
        question,
        judge=judge,  # type: ignore[arg-type]
        tracker=tracker,  # type: ignore[arg-type]
    )
    assert captured["settings"].mcp_enabled_tools == get_tool_scope("wiki_paper")


@pytest.mark.asyncio
async def test_rollout_fn_passes_settings_limits_to_run_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#22: training rollouts used run_pipeline's hardcoded defaults (4 / 8)
    while eval read Settings -- changing them in .env made the two differ
    silently. Non-default Settings values must reach run_pipeline."""
    from mas_deepr.data.schema import Question
    from mas_deepr.rl import rollout as rollout_mod

    monkeypatch.setenv("MAS_MAX_SUB_QUERIES", "2")
    monkeypatch.setenv("MAS_MAX_TOOL_CALLS_PER_QUERY", "5")
    captured: dict[str, object] = {}

    async def recording_run_pipeline(
        pipeline: object, prompt: str, **kwargs: object
    ) -> object:
        captured.update(kwargs)
        return await _fake_run_pipeline(pipeline, prompt, **kwargs)

    monkeypatch.setattr(
        rollout_mod, "build_pipeline", lambda **kwargs: _RecordingPipeline()
    )
    monkeypatch.setattr(rollout_mod, "run_pipeline", recording_run_pipeline)
    model = _make_model(monkeypatch)
    question = Question(
        question_id="q1", source="musique", split="train", prompt="p", answer="Paris"
    )
    judge, tracker = _fake_judge_and_tracker()
    await rollout_mod.rollout_fn(
        model,  # type: ignore[arg-type]
        question,
        judge=judge,  # type: ignore[arg-type]
        tracker=tracker,  # type: ignore[arg-type]
    )
    assert captured["max_sub_queries"] == 2
    assert captured["max_tool_calls_per_query"] == 5


@pytest.mark.asyncio
async def test_rollout_fn_dispatches_rubric_question_to_judge_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mas_deepr.data.schema import Question, RubricCriterion
    from mas_deepr.rl import rollout as rollout_mod

    calls: dict[str, bool] = {"judge": False, "verifiable": False}

    async def fake_judge_path(**kwargs: object) -> list[object]:
        calls["judge"] = True
        return [type("O", (), {"score": 1.0})()]

    async def fake_verifiable_path(**kwargs: object) -> list[object]:
        calls["verifiable"] = True
        return [type("O", (), {"score": 1.0})()]

    monkeypatch.setattr(
        rollout_mod, "build_pipeline", lambda **kwargs: _RecordingPipeline()
    )
    monkeypatch.setattr(rollout_mod, "run_pipeline", _fake_run_pipeline)
    monkeypatch.setattr(rollout_mod, "score_rollout_group", fake_judge_path)
    monkeypatch.setattr(
        rollout_mod, "score_rollout_group_verifiable", fake_verifiable_path
    )

    model = _make_model(monkeypatch)
    question = Question(
        question_id="q1",
        source="research_rubrics",
        split="test",
        prompt="p",
        rubrics=[RubricCriterion(criterion="c", weight=1.0, axis="a")],
    )
    judge, tracker = _fake_judge_and_tracker()
    await rollout_mod.rollout_fn(
        model,  # type: ignore[arg-type]
        question,
        judge=judge,  # type: ignore[arg-type]
        tracker=tracker,  # type: ignore[arg-type]
    )
    assert calls == {"judge": True, "verifiable": False}


@pytest.mark.asyncio
async def test_rollout_fn_dispatches_answer_question_to_verifiable_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mas_deepr.data.schema import Question
    from mas_deepr.rl import rollout as rollout_mod

    calls: dict[str, bool] = {"judge": False, "verifiable": False}

    async def fake_judge_path(**kwargs: object) -> list[object]:
        calls["judge"] = True
        return [type("O", (), {"score": 1.0})()]

    async def fake_verifiable_path(**kwargs: object) -> list[object]:
        calls["verifiable"] = True
        return [type("O", (), {"score": 1.0})()]

    monkeypatch.setattr(
        rollout_mod, "build_pipeline", lambda **kwargs: _RecordingPipeline()
    )
    monkeypatch.setattr(rollout_mod, "run_pipeline", _fake_run_pipeline)
    monkeypatch.setattr(rollout_mod, "score_rollout_group", fake_judge_path)
    monkeypatch.setattr(
        rollout_mod, "score_rollout_group_verifiable", fake_verifiable_path
    )

    model = _make_model(monkeypatch)
    question = Question(
        question_id="q1", source="musique", split="train", prompt="p", answer="Paris"
    )
    judge, tracker = _fake_judge_and_tracker()
    await rollout_mod.rollout_fn(
        model,  # type: ignore[arg-type]
        question,
        judge=judge,  # type: ignore[arg-type]
        tracker=tracker,  # type: ignore[arg-type]
    )
    assert calls == {"judge": False, "verifiable": True}


@pytest.mark.asyncio
async def test_rollout_fn_raises_on_question_with_neither_rubrics_nor_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mas_deepr.data.schema import Question
    from mas_deepr.rl import rollout as rollout_mod

    monkeypatch.setattr(
        rollout_mod, "build_pipeline", lambda **kwargs: _RecordingPipeline()
    )
    monkeypatch.setattr(rollout_mod, "run_pipeline", _fake_run_pipeline)

    model = _make_model(monkeypatch)
    question = Question(question_id="q1", source="mystery", split="train", prompt="p")
    judge, tracker = _fake_judge_and_tracker()
    with pytest.raises(ValueError, match=r"neither \.rubrics nor \.answer"):
        await rollout_mod.rollout_fn(
            model,  # type: ignore[arg-type]
            question,
            judge=judge,  # type: ignore[arg-type]
            tracker=tracker,  # type: ignore[arg-type]
        )


@pytest.mark.asyncio
async def test_run_rollout_group_runs_rollouts_concurrently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test: run_rollout_group used to await each rollout one
    at a time in a plain loop, paying group_size x one rollout's latency
    for no reason -- each rollout in a group is independent. Confirms the
    fix actually overlaps them, not just that it doesn't crash."""
    from mas_deepr.data.schema import Question
    from mas_deepr.rl import rollout as rollout_mod

    in_flight = 0
    max_in_flight = 0

    async def fake_rollout_fn(
        model: object, question: object, **kwargs: object
    ) -> "art.Trajectory":
        import art

        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.05)
        in_flight -= 1
        # A real Trajectory, not a bare string -- openpipe-art 0.5.20's
        # TrajectoryGroup normalization validates each item strictly
        # (confirmed live 2026-09-29: a plain str raises a pydantic
        # ValidationError where the older version tolerated it). Only the
        # timing/concurrency behavior is under test here, so an
        # all-defaults Trajectory is enough.
        return art.Trajectory()

    monkeypatch.setattr(rollout_mod, "rollout_fn", fake_rollout_fn)

    model = _make_model(monkeypatch)
    question = Question(
        question_id="q1", source="musique", split="train", prompt="p", answer="Paris"
    )
    judge, tracker = _fake_judge_and_tracker()

    start = time.monotonic()
    await rollout_mod.run_rollout_group(
        model,  # type: ignore[arg-type]
        question,
        group_size=4,
        judge=judge,  # type: ignore[arg-type]
        tracker=tracker,  # type: ignore[arg-type]
    )
    elapsed = time.monotonic() - start

    assert max_in_flight == 4  # all 4 overlapped, not one at a time
    assert elapsed < 0.15  # well under 4 x 0.05s sequential


@pytest.mark.asyncio
async def test_run_rollout_group_llm_semaphore_bounds_concurrency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mas_deepr.data.schema import Question
    from mas_deepr.rl import rollout as rollout_mod

    in_flight = 0
    max_in_flight = 0

    async def fake_rollout_fn(
        model: object, question: object, **kwargs: object
    ) -> "art.Trajectory":
        import art

        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.03)
        in_flight -= 1
        # See the sibling test above for why a real Trajectory is needed.
        return art.Trajectory()

    monkeypatch.setattr(rollout_mod, "rollout_fn", fake_rollout_fn)

    model = _make_model(monkeypatch)
    question = Question(
        question_id="q1", source="musique", split="train", prompt="p", answer="Paris"
    )
    judge, tracker = _fake_judge_and_tracker()
    semaphore = asyncio.Semaphore(2)

    await rollout_mod.run_rollout_group(
        model,  # type: ignore[arg-type]
        question,
        group_size=6,
        judge=judge,  # type: ignore[arg-type]
        tracker=tracker,  # type: ignore[arg-type]
        llm_semaphore=semaphore,
    )
    assert max_in_flight == 2


def _scripted_rollout_fn(
    rewards: list[float],
    *,
    fail_on_call: int | None = None,
    base_rewards: list[float] | None = None,
) -> tuple[Any, list[int]]:
    """A fake ``rollout_fn`` handing out ``rewards`` in call order (one per
    rollout), for the never-give-up tests. ``base_rewards``, when given,
    sets ``reward/base`` the way reward shaping does; ``fail_on_call``
    raises on that (0-based) call to simulate a crashed retry round."""
    calls = [0]

    async def fake_rollout_fn(
        model: object, question: object, **kwargs: object
    ) -> "art.Trajectory":
        import art

        i = calls[0]
        calls[0] += 1
        if fail_on_call is not None and i == fail_on_call:
            raise RuntimeError("simulated rollout failure")
        metrics: dict[str, float | int | bool] = {}
        if base_rewards is not None:
            metrics["reward/base"] = base_rewards[i]
        return art.Trajectory(reward=rewards[i], metrics=metrics)

    return fake_rollout_fn, calls


async def _run_group(
    monkeypatch: pytest.MonkeyPatch, fake_rollout_fn: Any, **kwargs: Any
) -> "art.TrajectoryGroup":
    from mas_deepr.data.schema import Question
    from mas_deepr.rl import rollout as rollout_mod

    monkeypatch.setattr(rollout_mod, "rollout_fn", fake_rollout_fn)
    question = Question(
        question_id="q1", source="musique", split="train", prompt="p", answer="Paris"
    )
    judge, tracker = _fake_judge_and_tracker()
    return await rollout_mod.run_rollout_group(
        _make_model(monkeypatch),  # type: ignore[arg-type]
        question,
        group_size=4,
        judge=judge,  # type: ignore[arg-type]
        tracker=tracker,  # type: ignore[arg-type]
        **kwargs,
    )


@pytest.mark.asyncio
async def test_never_give_up_off_keeps_single_round_and_no_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default off: an all-failed group is returned as-is (one round, no
    ngu/* metrics), i.e. the other arms behave exactly as before."""
    fake, calls = _scripted_rollout_fn([0.0] * 12)
    group = await _run_group(monkeypatch, fake)
    assert calls[0] == 4
    assert len(group.trajectories) == 4
    assert all("ngu/extra_rounds" not in t.metrics for t in group.trajectories)


@pytest.mark.asyncio
async def test_never_give_up_no_retry_when_first_round_has_a_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake, calls = _scripted_rollout_fn([0.0, 1.0, 0.0, 0.0] + [0.0] * 8)
    group = await _run_group(monkeypatch, fake, never_give_up=True)
    assert calls[0] == 4
    assert len(group.trajectories) == 4
    assert all(t.metrics["ngu/extra_rounds"] == 0.0 for t in group.trajectories)
    assert all(t.metrics["ngu/solved_on_retry"] == 0.0 for t in group.trajectories)


@pytest.mark.asyncio
async def test_never_give_up_stops_after_first_successful_retry_round(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All-failed first round -> one retry round that contains a success ->
    stop there and train on all 8 rollouts as one group."""
    fake, calls = _scripted_rollout_fn([0.0] * 4 + [0.0, 0.0, 1.0, 0.0] + [0.0] * 4)
    group = await _run_group(monkeypatch, fake, never_give_up=True)
    assert calls[0] == 8
    assert len(group.trajectories) == 8
    assert sorted(t.reward for t in group.trajectories) == [0.0] * 7 + [1.0]
    assert all(t.metrics["ngu/extra_rounds"] == 1.0 for t in group.trajectories)
    assert all(t.metrics["ngu/solved_on_retry"] == 1.0 for t in group.trajectories)


@pytest.mark.asyncio
async def test_never_give_up_respects_max_extra_rounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Never solved: exactly 1 + ngu_max_extra_rounds rounds, then the
    all-zero group is returned for GRPO to drop as usual."""
    fake, calls = _scripted_rollout_fn([0.0] * 20)
    group = await _run_group(
        monkeypatch, fake, never_give_up=True, ngu_max_extra_rounds=2
    )
    assert calls[0] == 12
    assert len(group.trajectories) == 12
    assert all(t.metrics["ngu/extra_rounds"] == 2.0 for t in group.trajectories)
    assert all(t.metrics["ngu/solved_on_retry"] == 0.0 for t in group.trajectories)


@pytest.mark.asyncio
async def test_never_give_up_judges_success_before_reward_shaping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A correct answer whose penalties clip the shaped reward to 0 still
    counts as solved (``reward/base`` > 0) -- no pointless retry."""
    fake, calls = _scripted_rollout_fn(
        [0.0] * 12, base_rewards=[0.0, 1.0, 0.0, 0.0] + [0.0] * 8
    )
    group = await _run_group(monkeypatch, fake, never_give_up=True)
    assert calls[0] == 4
    assert len(group.trajectories) == 4


@pytest.mark.asyncio
async def test_never_give_up_failed_retry_round_keeps_earlier_rollouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A crash in a retry round drops only the crashed rollout and ends
    retrying; the first round and the retry round's other rollouts stay."""
    fake, calls = _scripted_rollout_fn([0.0] * 12, fail_on_call=5)
    group = await _run_group(monkeypatch, fake, never_give_up=True)
    assert calls[0] == 8  # no third round after the failure
    assert len(group.trajectories) == 7
    assert all(t.metrics["ngu/extra_rounds"] == 1.0 for t in group.trajectories)
    assert all(t.metrics["ngu/solved_on_retry"] == 0.0 for t in group.trajectories)


@pytest.mark.asyncio
async def test_never_give_up_rejects_negative_max_extra_rounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake, _calls = _scripted_rollout_fn([0.0] * 4)
    with pytest.raises(ValueError, match="ngu_max_extra_rounds"):
        await _run_group(monkeypatch, fake, never_give_up=True, ngu_max_extra_rounds=-1)


class _FakeJudgeWithHallucinationCheck:
    """Duck-typed stand-in with just enough surface for the shaping tests
    below -- grade_hallucination is the only method rollout_fn actually
    calls when penalize_hallucination=True and the question is verifiable
    (no rubric grading involved)."""

    def __init__(self, *, hallucinated: bool) -> None:
        self._hallucinated = hallucinated

    async def grade_hallucination(self, **kwargs: object) -> bool:
        return self._hallucinated


async def _fake_run_pipeline_with_turns(
    pipeline: object, prompt: str, **kwargs: object
) -> object:
    from mas_deepr.agents.topology import AgentTurn, PipelineResult

    turn = AgentTurn(text="x", messages=[])
    return PipelineResult(
        question_id=str(kwargs.get("question_id", "")),
        question=prompt,
        final_answer="FINAL ANSWER: Paris",
        findings=["Paris is the capital of France."],
        role_turns=[("manager", turn)] * 5,  # 5 > the 3-turn no-penalty floor
    )


@pytest.mark.asyncio
async def test_rollout_fn_applies_reward_shaping_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mas_deepr.data.schema import Question
    from mas_deepr.rl import rollout as rollout_mod

    monkeypatch.setattr(
        rollout_mod, "build_pipeline", lambda **kwargs: _RecordingPipeline()
    )
    monkeypatch.setattr(rollout_mod, "run_pipeline", _fake_run_pipeline_with_turns)

    model = _make_model(monkeypatch)
    question = Question(
        question_id="q1", source="musique", split="train", prompt="p", answer="Paris"
    )
    judge = _FakeJudgeWithHallucinationCheck(hallucinated=True)
    _, tracker = _fake_judge_and_tracker()

    trajectory = await rollout_mod.rollout_fn(
        model,  # type: ignore[arg-type]
        question,
        judge=judge,  # type: ignore[arg-type]
        tracker=tracker,  # type: ignore[arg-type]
        penalize_turns=True,
        turn_penalty_weight=0.03,
        penalize_hallucination=True,
        hallucination_penalty_weight=0.15,
    )

    # base score 1.0 (exact match) - turn_penalty (0.03 * (5-3)) - halluc (0.15)
    assert trajectory.reward == pytest.approx(1.0 - 0.06 - 0.15)
    assert trajectory.metrics["reward/base"] == 1.0
    assert trajectory.metrics["reward/turn_penalty"] == pytest.approx(0.06)
    assert trajectory.metrics["reward/hallucination_penalty"] == 0.15


@pytest.mark.asyncio
async def test_rollout_fn_reward_unshaped_when_flags_default_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression guard: with both shaping flags at their default (off),
    behavior must be byte-identical to before shaping existed -- raw score,
    no reward/* metrics added."""
    from mas_deepr.data.schema import Question
    from mas_deepr.rl import rollout as rollout_mod

    monkeypatch.setattr(
        rollout_mod, "build_pipeline", lambda **kwargs: _RecordingPipeline()
    )
    monkeypatch.setattr(rollout_mod, "run_pipeline", _fake_run_pipeline_with_turns)

    model = _make_model(monkeypatch)
    question = Question(
        question_id="q1", source="musique", split="train", prompt="p", answer="Paris"
    )
    # A judge with no grade_hallucination at all -- if rollout_fn ever
    # called it despite the flag being off, this would raise AttributeError.
    judge, tracker = _fake_judge_and_tracker()

    trajectory = await rollout_mod.rollout_fn(
        model,  # type: ignore[arg-type]
        question,
        judge=judge,  # type: ignore[arg-type]
        tracker=tracker,  # type: ignore[arg-type]
    )

    assert trajectory.reward == 1.0
    assert "reward/base" not in trajectory.metrics


def test_build_trajectory_keeps_leaked_tool_call_text_and_recovery_turn() -> None:
    """C1: run_pipeline cleans leaked ``<tool_call>`` text out of the findings
    it passes downstream, but the GRPO trajectory must still contain the
    policy's original leaked output (what it really generated), followed by
    the ``browser_recovery`` retry as its own turn."""
    from mas_deepr.agents.topology import AgentTurn, PipelineResult
    from mas_deepr.rl.rollout import build_trajectory_from_result

    leaked = '<tool_call>\n{"name": "fetch_page", "arguments": {}}\n</tool_call>'
    browser_turn = AgentTurn(
        text=leaked,
        messages=[
            _FakeMessage("user", "Where is Paris?", []),
            _FakeMessage("assistant", leaked, [_FakeContent("text")]),
        ],
    )
    recovery_turn = AgentTurn(
        text="Paris is in France.",
        messages=[
            _FakeMessage("user", "You have no tool calls left...", []),
            _FakeMessage("assistant", "Paris is in France.", [_FakeContent("text")]),
        ],
    )
    result = PipelineResult(
        question_id="q-leak",
        question="Where is Paris?",
        sub_questions=["Where is Paris?"],
        findings=["Paris is in France."],
        final_answer="Paris",
        role_turns=[("browser", browser_turn), ("browser_recovery", recovery_turn)],
        leaked_tool_calls=1,
        leaks_recovered=1,
    )

    trajectory = build_trajectory_from_result(
        question=result.question, result=result, reward=1.0
    )

    contents = [
        m["content"]  # type: ignore[index]
        for m in _all_entries(trajectory)
        if isinstance(m, dict)
    ]
    assert leaked in contents
    assert contents.index(leaked) < contents.index("Paris is in France.")
    assert trajectory.metrics["num_role_turns"] == 2.0


class _FakeEvolvingJudge:
    """Judge stand-in for the evolving-rubrics path: hands out fixed new
    rubrics and grades each response from a per-answer verdict table."""

    def __init__(
        self, new_rubrics: list[Any], verdicts_by_answer: dict[str, list[bool]]
    ) -> None:
        self.new_rubrics = new_rubrics
        self.verdicts_by_answer = verdicts_by_answer
        self.generate_calls: list[dict[str, Any]] = []
        self.grade_calls = 0

    async def generate_evolving_rubrics(self, **kwargs: Any) -> list[Any]:
        self.generate_calls.append(kwargs)
        return self.new_rubrics

    async def grade_research_rubrics(
        self, *, prompt: str, rubrics: list[Any], response: str, question_id: str
    ) -> tuple[float, list[dict[str, Any]]]:
        self.grade_calls += 1
        verdicts = self.verdicts_by_answer[response]
        return 0.0, [
            {"criterion": r.criterion, "satisfied": v}
            for r, v in zip(rubrics, verdicts, strict=True)
        ]


def _scripted_rubric_rollout(
    plan: list[tuple[str, float, list[bool], int]],
) -> tuple[Any, list[int]]:
    """Fake ``_rubric_rollout`` handing out ``(final_answer,
    persistent_score, persistent_verdicts, num_role_turns)`` in call order."""
    calls = [0]

    async def fake(model: object, question: object, **kwargs: object) -> Any:
        from mas_deepr.agents.topology import AgentTurn, PipelineResult
        from mas_deepr.rl.rollout import _RubricRollout

        answer, score, verdicts, turns = plan[calls[0]]
        calls[0] += 1
        turn = AgentTurn(text="x", messages=[])
        return _RubricRollout(
            result=PipelineResult(
                question_id="q1",
                question="p",
                final_answer=answer,
                findings=[f"evidence for {answer}"],
                role_turns=[("manager", turn)] * turns,
            ),
            persistent_score=score,
            persistent_verdicts=verdicts,
            is_hallucinating=False,
        )

    return fake, calls


def _rubric_question() -> Any:
    from mas_deepr.data.schema import Question, RubricCriterion

    return Question(
        question_id="q1",
        source="dr_tulu_rl_data",
        split="train",
        prompt="p",
        rubrics=[RubricCriterion(criterion="covers X", weight=1.0, axis="a")],
    )


async def _run_evolving_group(
    monkeypatch: pytest.MonkeyPatch,
    fake_rubric_rollout: Any,
    judge: _FakeEvolvingJudge,
    question: Any,
    **kwargs: Any,
) -> "art.TrajectoryGroup":
    from mas_deepr.rl import rollout as rollout_mod

    monkeypatch.setattr(rollout_mod, "_rubric_rollout", fake_rubric_rollout)
    _judge, tracker = _fake_judge_and_tracker()
    return await rollout_mod.run_rollout_group(
        _make_model(monkeypatch),  # type: ignore[arg-type]
        question,
        group_size=4,
        judge=judge,  # type: ignore[arg-type]
        tracker=tracker,  # type: ignore[arg-type]
        evolving_rubrics=True,
        **kwargs,
    )


@pytest.mark.asyncio
async def test_evolving_rubrics_rescore_group_and_log_jsonl(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    import json

    from mas_deepr.data.schema import RubricCriterion

    new = [
        RubricCriterion(criterion="cites study", weight=1.0, axis="evolving_positive"),
        RubricCriterion(criterion="everyone does", weight=1.0, axis="evolving_x"),
    ]
    judge = _FakeEvolvingJudge(
        new,
        {
            "a": [True, True],
            "b": [False, True],
            "c": [False, True],
            "d": [True, True],
        },
    )
    fake, _calls = _scripted_rubric_rollout(
        [(ans, 1.0, [True], 3) for ans in ["a", "b", "c", "d"]]
    )
    log = tmp_path / "evolving.jsonl"
    group = await _run_evolving_group(
        monkeypatch, fake, judge, _rubric_question(), evolving_rubrics_log=log
    )

    # One generation call over all 4 rollouts, one grading call per rollout.
    assert len(judge.generate_calls) == 1
    assert len(judge.generate_calls[0]["candidates"]) == 4
    assert judge.grade_calls == 4
    # "everyone does" has zero variance -> pruned; "cites study" kept:
    # persistent 1/1 plus kept 1 -> (1 + 1) / 2 or (1 + 0) / 2.
    assert [t.reward for t in group.trajectories] == [1.0, 0.5, 0.5, 1.0]
    m = group.trajectories[0].metrics
    assert m["rubrics/evolving_generated"] == 2.0
    assert m["rubrics/evolving_kept"] == 1.0
    assert m["rubrics/persistent_score"] == 1.0
    record = json.loads(log.read_text().strip())
    assert record["question_id"] == "q1"
    assert [r["criterion"] for r in record["kept"]] == ["cites study"]
    assert record["combined_scores"] == [1.0, 0.5, 0.5, 1.0]


@pytest.mark.asyncio
async def test_evolving_rubrics_no_new_rubrics_keeps_persistent_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    judge = _FakeEvolvingJudge([], {})
    fake, _calls = _scripted_rubric_rollout(
        [("a", 1.0, [True], 3), ("b", 0.0, [False], 3)] * 2
    )
    group = await _run_evolving_group(monkeypatch, fake, judge, _rubric_question())
    assert judge.grade_calls == 0
    assert [t.reward for t in group.trajectories] == [1.0, 0.0, 1.0, 0.0]


@pytest.mark.asyncio
async def test_evolving_rubrics_apply_reward_shaping_on_combined_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    judge = _FakeEvolvingJudge([], {})
    fake, _calls = _scripted_rubric_rollout([("a", 1.0, [True], 5)] * 4)
    group = await _run_evolving_group(
        monkeypatch,
        fake,
        judge,
        _rubric_question(),
        penalize_turns=True,
        turn_penalty_weight=0.03,
    )
    # 5 role turns -> 2 past the floor -> 0.06 off the combined score of 1.0
    assert all(t.reward == pytest.approx(0.94) for t in group.trajectories)
    assert group.trajectories[0].metrics["reward/base"] == 1.0


@pytest.mark.asyncio
async def test_evolving_rubrics_with_never_give_up_retries_on_persistent_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NGU decides retries on the persistent-rubric score; the evolving
    rubrics are then generated and graded over the whole enlarged group."""
    judge = _FakeEvolvingJudge([], {})
    plan = [("a", 0.0, [False], 3)] * 4 + [("b", 0.0, [False], 3)] * 3
    plan += [("c", 1.0, [True], 3)]
    fake, calls = _scripted_rubric_rollout(plan)
    group = await _run_evolving_group(
        monkeypatch, fake, judge, _rubric_question(), never_give_up=True
    )
    assert calls[0] == 8
    assert len(judge.generate_calls[0]["candidates"]) == 8
    assert len(group.trajectories) == 8
    assert all(t.metrics["ngu/solved_on_retry"] == 1.0 for t in group.trajectories)


@pytest.mark.asyncio
async def test_evolving_rubrics_flag_ignored_for_exact_match_questions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mas_deepr.data.schema import Question
    from mas_deepr.rl import rollout as rollout_mod

    async def must_not_run(*args: object, **kwargs: object) -> None:
        raise AssertionError("evolving path used for an exact-match question")

    monkeypatch.setattr(rollout_mod, "_rubric_rollout", must_not_run)
    fake, calls = _scripted_rollout_fn([1.0] * 4)
    monkeypatch.setattr(rollout_mod, "rollout_fn", fake)
    question = Question(
        question_id="q1", source="musique", split="train", prompt="p", answer="Paris"
    )
    judge, tracker = _fake_judge_and_tracker()
    group = await rollout_mod.run_rollout_group(
        _make_model(monkeypatch),  # type: ignore[arg-type]
        question,
        group_size=4,
        judge=judge,  # type: ignore[arg-type]
        tracker=tracker,  # type: ignore[arg-type]
        evolving_rubrics=True,
    )
    assert calls[0] == 4
    assert len(group.trajectories) == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("memory", ["stateless", "folding"])
async def test_rollout_fn_passes_memory_strategy_to_pipeline(
    monkeypatch: pytest.MonkeyPatch, memory: str
) -> None:
    """--memory reaches run_pipeline: no strategy at all for "stateless"
    (exactly the pre-option behaviour), the registry strategy otherwise."""
    from mas_deepr.data.schema import Question
    from mas_deepr.memory import get_memory_strategy
    from mas_deepr.rl import rollout as rollout_mod

    captured: dict[str, object] = {}

    async def capturing_run_pipeline(
        pipeline: object, prompt: str, **kwargs: object
    ) -> object:
        captured.update(kwargs)
        return await _fake_run_pipeline(pipeline, prompt, **kwargs)

    monkeypatch.setattr(
        rollout_mod, "build_pipeline", lambda **kwargs: _RecordingPipeline()
    )
    monkeypatch.setattr(rollout_mod, "run_pipeline", capturing_run_pipeline)
    question = Question(
        question_id="q1", source="musique", split="train", prompt="p", answer="Paris"
    )
    judge, tracker = _fake_judge_and_tracker()
    await rollout_mod.rollout_fn(
        _make_model(monkeypatch),  # type: ignore[arg-type]
        question,
        judge=judge,  # type: ignore[arg-type]
        tracker=tracker,  # type: ignore[arg-type]
        memory=memory,
    )
    if memory == "stateless":
        assert captured["memory"] is None
    else:
        assert type(captured["memory"]) is type(get_memory_strategy(memory))
    assert captured["capture_logprobs"] is True


def _token_choice(
    content: str, prompt_ids: list[int], completion_ids: list[int]
) -> Any:
    """A trainable Choice as vLLM + TrainableOpenAIChatCompletionClient
    return it: logprobs plus prompt_token_ids/token_ids in model_extra."""
    from openai.types.chat import ChatCompletionMessage
    from openai.types.chat.chat_completion import Choice, ChoiceLogprobs
    from openai.types.chat.chat_completion_token_logprob import (
        ChatCompletionTokenLogprob,
    )

    choice = Choice(
        finish_reason="stop",
        index=0,
        message=ChatCompletionMessage(role="assistant", content=content),
        logprobs=ChoiceLogprobs(
            content=[
                ChatCompletionTokenLogprob(
                    token=str(t), logprob=-0.5, bytes=None, top_logprobs=[]
                )
                for t in completion_ids
            ]
        ),
    )
    extra = choice.model_extra
    assert extra is not None
    extra["prompt_token_ids"] = prompt_ids
    extra["token_ids"] = completion_ids
    return choice


def _maf_assistant(choice: object) -> object:
    from agent_framework import Content, Message

    text = choice.message.content or ""  # type: ignore[attr-defined]
    content = Content.from_text(text)
    content.raw_representation = choice
    return Message(role="assistant", contents=[content])


def test_tool_messages_carry_real_maf_function_result_text() -> None:
    """#8a: with a REAL MAF Message, ``message.text`` joins only text
    contents -- tool results live in function_result contents, so the old
    code stored "" for every tool message. Several results in one message
    must each keep their own call_id."""
    from agent_framework import Content, Message

    from mas_deepr.agents.topology import AgentTurn
    from mas_deepr.rl.rollout import _entries_for_turn

    tool_message = Message(
        role="tool",
        contents=[
            Content.from_function_result(call_id="c1", result="Paris is in France."),
            Content.from_function_result(
                call_id="c2", result=[Content.from_text("Lyon too.")]
            ),
        ],
    )
    entries = _entries_for_turn(AgentTurn(text="", messages=[tool_message]))

    tool_entries = [e for e in entries if isinstance(e, dict) and e["role"] == "tool"]
    assert [(e["tool_call_id"], e["content"]) for e in tool_entries] == [
        ("c1", "Paris is in France."),
        ("c2", "Lyon too."),
    ]


def _three_call_result() -> Any:
    from mas_deepr.agents.topology import AgentTurn, PipelineResult

    browser_tools = [
        {"type": "function", "function": {"name": "web_search", "parameters": {}}}
    ]
    turns = [
        (
            "manager",
            AgentTurn(
                text="1. Where is Paris?",
                messages=[_maf_assistant(_token_choice("1.", [1, 2], [3]))],
                role="manager",
                instructions="M-SYS",
                prompt="What is the capital of France?",
            ),
        ),
        (
            "browser",
            AgentTurn(
                text="Paris.",
                messages=[
                    _maf_assistant(_token_choice("a", [10, 11], [12])),
                    _maf_assistant(_token_choice("b", [10, 11, 12, 13], [14])),
                ],
                role="browser",
                instructions="B-SYS",
                prompt="Where is Paris?",
                tool_schemas=browser_tools,
            ),
        ),
        (
            "synthesizer",
            AgentTurn(
                text="Paris",
                messages=[_maf_assistant(_token_choice("Paris", [20], [21, 22]))],
                role="synthesizer",
                instructions="S-SYS",
                prompt="synthesize",
            ),
        ),
    ]
    return PipelineResult(
        question_id="q1",
        question="What is the capital of France?",
        final_answer="Paris",
        role_turns=turns,
    ), browser_tools


def test_each_agent_call_is_its_own_history_with_system_user_and_tools() -> None:
    """#8b/c/d: one history per agent call, each opening with that call's
    real system + user messages and carrying the tools it was offered."""
    from mas_deepr.rl.rollout import build_trajectory_from_result

    result, browser_tools = _three_call_result()
    trajectory = build_trajectory_from_result(
        question=result.question, result=result, reward=1.0
    )

    histories = [
        (trajectory.messages_and_choices, trajectory.tools),
        *((h.messages_and_choices, h.tools) for h in trajectory.additional_histories),
    ]
    assert len(histories) == 3
    assert trajectory.metadata["history_roles"] == "manager,browser,synthesizer"
    expected = [
        ("M-SYS", "What is the capital of France?", None),
        ("B-SYS", "Where is Paris?", browser_tools),
        ("S-SYS", "synthesize", None),
    ]
    for (entries, tools), (system, user, want_tools) in zip(
        histories, expected, strict=True
    ):
        assert entries[0] == {"role": "system", "content": system}
        assert entries[1] == {"role": "user", "content": user}
        assert tools == want_tools


def test_history_split_does_not_change_arts_tokenization() -> None:
    """#8d is a record-only change: ART trains on each Choice's vLLM token
    ids, so splitting agent calls into histories must leave
    tokenize_trajectory_groups' output byte-identical to the old single
    concatenated history for the same Choices."""
    from typing import cast

    import art
    from art.preprocessing.tokenize import tokenize_trajectory_groups
    from openai.types.chat.chat_completion import Choice

    from mas_deepr.rl.rollout import build_trajectory_from_result

    result, _ = _three_call_result()
    new = build_trajectory_from_result(
        question=result.question, result=result, reward=1.0
    )
    choices = [
        item
        for history in (
            new.messages_and_choices,
            *(h.messages_and_choices for h in new.additional_histories),
        )
        for item in history
        if isinstance(item, Choice)
    ]
    assert len(choices) == 4
    old = art.Trajectory(messages_and_choices=list(choices), reward=1.0)

    def tokenize(trajectory: Any) -> list[tuple[Any, ...]]:
        baseline = art.Trajectory(messages_and_choices=[], reward=0.0)
        group = art.TrajectoryGroup([trajectory, baseline])
        return [
            (r.token_ids, r.assistant_mask, r.logprobs)
            for r in tokenize_trajectory_groups(
                tokenizer=cast(Any, None),
                trajectory_groups=[group],
                allow_training_without_logprobs=False,
                scale_rewards=False,
                shuffle_group_trajectories=False,
            )
        ]

    old_out, new_out = tokenize(old), tokenize(new)
    assert len(new_out) == 3  # one sequence per agent call
    assert repr(new_out) == repr(old_out)  # repr: logprobs hold NaN


def test_trainable_choice_without_token_ids_raises() -> None:
    """#8e guard: a logprob-bearing Choice with no vLLM token ids would push
    ART onto re-rendering the (lossy) stored messages -- fail loudly."""
    from mas_deepr.agents.topology import AgentTurn, PipelineResult
    from mas_deepr.rl.rollout import build_trajectory_from_result

    choice = _token_choice("x", [1], [2])
    extra = choice.model_extra
    del extra["prompt_token_ids"]
    del extra["token_ids"]
    result = PipelineResult(
        question_id="q1",
        question="q",
        role_turns=[
            ("manager", AgentTurn(text="x", messages=[_maf_assistant(choice)]))
        ],
    )
    with pytest.raises(RuntimeError, match="prompt_token_ids"):
        build_trajectory_from_result(question="q", result=result, reward=1.0)


@pytest.mark.asyncio
async def test_hallucination_parse_failure_is_not_penalized_but_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#12: grade_hallucination returns None when the judge reply can't be
    parsed -- keep the "not hallucinating" default, log the failure."""
    from mas_deepr.data.schema import Question
    from mas_deepr.rl import rollout as rollout_mod

    class _UnparseableJudge:
        async def grade_hallucination(self, **kwargs: object) -> None:
            return None

    monkeypatch.setattr(
        rollout_mod, "build_pipeline", lambda **kwargs: _RecordingPipeline()
    )
    monkeypatch.setattr(rollout_mod, "run_pipeline", _fake_run_pipeline_with_turns)
    _, tracker = _fake_judge_and_tracker()
    trajectory = await rollout_mod.rollout_fn(
        _make_model(monkeypatch),  # type: ignore[arg-type]
        Question(
            question_id="q1",
            source="musique",
            split="train",
            prompt="p",
            answer="Paris",
        ),
        judge=_UnparseableJudge(),  # type: ignore[arg-type]
        tracker=tracker,  # type: ignore[arg-type]
        penalize_hallucination=True,
        hallucination_penalty_weight=0.15,
    )
    assert trajectory.reward == 1.0
    assert trajectory.metrics["reward/hallucination_penalty"] == 0.0
    assert trajectory.metrics["reward/hallucination_parse_failed"] == 1.0


@pytest.mark.asyncio
async def test_hallucination_parse_ok_reports_zero_parse_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mas_deepr.data.schema import Question
    from mas_deepr.rl import rollout as rollout_mod

    monkeypatch.setattr(
        rollout_mod, "build_pipeline", lambda **kwargs: _RecordingPipeline()
    )
    monkeypatch.setattr(rollout_mod, "run_pipeline", _fake_run_pipeline_with_turns)
    _, tracker = _fake_judge_and_tracker()
    trajectory = await rollout_mod.rollout_fn(
        _make_model(monkeypatch),  # type: ignore[arg-type]
        Question(
            question_id="q1",
            source="musique",
            split="train",
            prompt="p",
            answer="Paris",
        ),
        judge=_FakeJudgeWithHallucinationCheck(hallucinated=True),  # type: ignore[arg-type]
        tracker=tracker,  # type: ignore[arg-type]
        penalize_hallucination=True,
    )
    assert trajectory.metrics["reward/hallucination_parse_failed"] == 0.0


@pytest.mark.asyncio
async def test_rubric_judge_parse_error_fails_the_rollout_not_reward_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#12: an unparseable rubric verdict must surface as a failed rollout
    (counted toward --max-exceptions), not as reward 0."""
    from mas_deepr.evals.judge import JudgeParseError
    from mas_deepr.rl import rollout as rollout_mod

    async def failing_scorer(**kwargs: object) -> object:
        raise JudgeParseError("no valid JSON list in judge output")

    monkeypatch.setattr(
        rollout_mod, "build_pipeline", lambda **kwargs: _RecordingPipeline()
    )
    monkeypatch.setattr(rollout_mod, "run_pipeline", _fake_run_pipeline)
    monkeypatch.setattr(rollout_mod, "score_rollout_group", failing_scorer)
    judge, tracker = _fake_judge_and_tracker()
    with pytest.raises(JudgeParseError):
        await rollout_mod.rollout_fn(
            _make_model(monkeypatch),  # type: ignore[arg-type]
            _rubric_question(),
            judge=judge,  # type: ignore[arg-type]
            tracker=tracker,  # type: ignore[arg-type]
        )


@pytest.mark.asyncio
async def test_evolving_rubrics_parse_failure_keeps_persistent_scores_and_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _UnparseableEvolvingJudge(_FakeEvolvingJudge):
        async def generate_evolving_rubrics(self, **kwargs: Any) -> None:  # type: ignore[override]
            return None

    judge = _UnparseableEvolvingJudge([], {})
    fake, _calls = _scripted_rubric_rollout(
        [("a", 1.0, [True], 3), ("b", 0.0, [False], 3)] * 2
    )
    group = await _run_evolving_group(monkeypatch, fake, judge, _rubric_question())
    assert judge.grade_calls == 0
    assert [t.reward for t in group.trajectories] == [1.0, 0.0, 1.0, 0.0]
    assert all(
        t.metrics["rubrics/evolving_parse_failed"] == 1.0 for t in group.trajectories
    )


def test_truncated_turn_stays_trainable_and_is_counted_per_role() -> None:
    """8c: a reply cut at max_tokens is kept as a trainable Choice (so the
    runaway gets the rollout's low reward) and counted in gen/truncated_*."""
    from openai.types.chat.chat_completion import Choice

    from mas_deepr.agents.topology import AgentTurn, PipelineResult
    from mas_deepr.rl.rollout import build_trajectory_from_result

    choice = _token_choice("rambling", [1, 2], [3, 4])
    choice.finish_reason = "length"
    result = PipelineResult(
        question_id="q1",
        question="q",
        role_turns=[
            ("manager", AgentTurn(text="1.", messages=[], role="manager")),
            (
                "browser",
                AgentTurn(
                    text="rambling",
                    messages=[_maf_assistant(choice)],
                    role="browser",
                    truncated=True,
                ),
            ),
        ],
    )
    trajectory = build_trajectory_from_result(question="q", result=result, reward=0.0)
    assert any(isinstance(e, Choice) for e in _all_entries(trajectory))
    assert trajectory.metrics["gen/truncated_browser"] == 1.0
    assert trajectory.metrics["gen/truncated_manager"] == 0.0


@pytest.mark.asyncio
async def test_rollout_uses_the_train_sampling_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mas_deepr.config import Settings
    from mas_deepr.data.schema import Question
    from mas_deepr.rl import rollout as rollout_mod

    monkeypatch.setenv("MAS_SAMPLING_PROFILE", "eval")  # must not leak in
    captured: dict[str, Settings] = {}

    def fake_build_pipeline(*, settings: Settings, **kwargs: object) -> object:
        captured["settings"] = settings
        return _RecordingPipeline()

    monkeypatch.setattr(rollout_mod, "build_pipeline", fake_build_pipeline)
    monkeypatch.setattr(rollout_mod, "run_pipeline", _fake_run_pipeline)
    judge, tracker = _fake_judge_and_tracker()
    await rollout_mod.rollout_fn(
        _make_model(monkeypatch),  # type: ignore[arg-type]
        Question(
            question_id="q1",
            source="musique",
            split="train",
            prompt="p",
            answer="Paris",
        ),
        judge=judge,  # type: ignore[arg-type]
        tracker=tracker,  # type: ignore[arg-type]
    )
    assert captured["settings"].sampling_profile == "train"


@pytest.mark.asyncio
async def test_evolving_rubric_grading_parse_failure_falls_back_not_group_crash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Final review: grading a rollout on the *generated* rubrics raising
    JudgeParseError must not take the whole group down -- fall back to
    persistent-only scores (as for an unparseable generation) and count it."""
    from mas_deepr.data.schema import RubricCriterion
    from mas_deepr.evals.judge import JudgeParseError

    class _GradingFailsJudge(_FakeEvolvingJudge):
        async def grade_research_rubrics(  # type: ignore[override]
            self, **kwargs: Any
        ) -> Any:
            self.grade_calls += 1
            raise JudgeParseError("no valid JSON list in judge output")

    new = [RubricCriterion(criterion="Cites X", weight=1.0, axis="evolving_positive")]
    judge = _GradingFailsJudge(new, {})
    fake, _calls = _scripted_rubric_rollout(
        [("a", 1.0, [True], 3), ("b", 0.0, [False], 3)] * 2
    )
    group = await _run_evolving_group(monkeypatch, fake, judge, _rubric_question())
    assert [t.reward for t in group.trajectories] == [1.0, 0.0, 1.0, 0.0]
    assert all(
        t.metrics["rubrics/evolving_parse_failed"] == 1.0 for t in group.trajectories
    )


@pytest.mark.asyncio
async def test_rollout_passes_answer_mode_per_question_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mas_deepr.agents.topology import PipelineResult
    from mas_deepr.data.schema import Question, RubricCriterion
    from mas_deepr.rl import rollout as rollout_mod

    seen_modes: dict[str, object] = {}

    async def recording_run_pipeline(
        pipeline: object, prompt: str, *, question_id: str, **kwargs: object
    ) -> PipelineResult:
        seen_modes[question_id] = kwargs.get("answer_mode")
        return PipelineResult(
            question_id=question_id,
            question=prompt,
            final_answer="FINAL ANSWER: Paris",
        )

    monkeypatch.setattr(
        rollout_mod, "build_pipeline", lambda **kwargs: _RecordingPipeline()
    )
    monkeypatch.setattr(rollout_mod, "run_pipeline", recording_run_pipeline)

    class _MockJudge:
        async def grade_research_rubrics(
            self, **kwargs: object
        ) -> tuple[float, list[dict[str, object]]]:
            return 1.0, [{"criterion": "c", "satisfied": True}]

    model = _make_model(monkeypatch)
    _, tracker = _fake_judge_and_tracker()

    short_q = Question(
        question_id="q_short",
        source="musique",
        split="train",
        prompt="p",
        answer="Paris",
    )
    long_q = Question(
        question_id="q_long",
        source="dr_tulu_rl_data",
        split="train",
        prompt="p",
        rubrics=[RubricCriterion(criterion="c", weight=1.0, axis="a")],
    )
    await rollout_mod.rollout_fn(
        model,  # type: ignore[arg-type]
        short_q,
        judge=_MockJudge(),  # type: ignore[arg-type]
        tracker=tracker,  # type: ignore[arg-type]
    )
    await rollout_mod.rollout_fn(
        model,  # type: ignore[arg-type]
        long_q,
        judge=_MockJudge(),  # type: ignore[arg-type]
        tracker=tracker,  # type: ignore[arg-type]
    )
    assert seen_modes == {"q_short": "short_form", "q_long": "long_form"}
