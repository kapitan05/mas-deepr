"""ART rollout function: wraps ``agents.topology.run_pipeline`` for GRPO.

Per docs/plan/plan-v2.md's Phase 4 decision: OpenPipe ART, not veRL/verl-
agent, because it needs only ``Settings.slm_base_url`` repointed at ART's
serving endpoint -- the "designed-but-unused indirection point" from Phase
0 -- rather than reimplementing Manager->Browser->Synthesizer as a
gym-style ``reset``/``step`` loop.

**Status: written against the real ``art`` API (0.5.x), but genuinely
unverified** -- running it needs a live ``art.TrainableModel`` registered
against a real backend. ``scripts/train_grpo.py`` defaults to
``ServerlessBackend`` (training + inference on W&B's servers, no local
GPU; needs W&B Training access + ``WANDB_API_KEY``).
``build_trajectory_from_result`` is pure and unit tested
(``tests/test_rollout.py``); ``rollout_fn``/``run_rollout_group`` need
that live backend before their first real run -- treat that first run,
not this code, as milestone M8's actual starting point.

``build_trajectory_from_result`` now builds the real, concatenated
Manager->Browser*->Synthesizer trajectory (logprobs captured via
``capture_logprobs=True`` on ``run_pipeline``) instead of a fabricated
single-turn stub -- see its own docstring for exactly what is and isn't
trainable in that sequence, and the two specific things (tool-call-turn
logprobs, coarse cross-role credit assignment) still unverified/simplified.
"""

import asyncio
import contextlib
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import art
from art.types import Message as ArtMessage
from openai.types.chat.chat_completion import Choice as OpenAIChoice

from mas_deepr.agents.topology import (
    AgentTurn,
    PipelineResult,
    build_pipeline,
    choice_from_message,
    run_pipeline,
)
from mas_deepr.config import ModelSpec, Settings, behaviour_for_model_id, get_tool_scope
from mas_deepr.data.schema import Question
from mas_deepr.evals.judge import JudgeClient, JudgeParseError
from mas_deepr.memory import get_memory_strategy
from mas_deepr.rl.rubric_reward import (
    apply_reward_shaping,
    combine_with_evolving_rubrics,
    score_rollout_group,
    score_rollout_group_verifiable,
)
from mas_deepr.telemetry import TelemetryTracker

logger = logging.getLogger(__name__)

# PEP 695 `type` statement, not a bare `X = A | B` -- required here
# specifically because ArtMessage comes from a module CI's mypy run
# treats as untyped (rl-art extra, see pyproject.toml's mypy override):
# a bare assignment leaves mypy unable to tell this is meant as a type
# alias vs. a plain variable holding an Any-typed value, and every
# downstream annotation using it fails with "Variable ... is not valid as
# a type". Confirmed live 2026-09-29 reproducing CI's exact env (no
# rl-art extra installed).
type _MessageOrChoice = ArtMessage | OpenAIChoice


def _as_art_message(
    role: str,
    text: str,
    *,
    tool_call_id: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
) -> ArtMessage:
    """Cast a plain dict to ART's ``Message`` union.

    ``role`` comes from a MAF message at runtime (one of user/system/
    assistant/tool), which is exactly the set ``art.types.Message``'s
    ``ChatCompletionXMessageParam`` union covers -- a real, checked cast,
    not an escape hatch to ``Any``. A tool-role message needs its
    ``tool_call_id`` for correct chat-template rendering downstream
    (``ChatCompletionToolMessageParam`` requires it); an assistant message
    that called a tool needs ``tool_calls`` for the same reason, so a
    following tool-role message isn't answering a call nobody can see.
    """
    entry: dict[str, Any] = {"role": role, "content": text}
    if tool_call_id is not None:
        entry["tool_call_id"] = tool_call_id
    if tool_calls:
        entry["tool_calls"] = tool_calls
    return cast(ArtMessage, entry)


def _function_result_text(content: object) -> str:
    """Text of one MAF ``function_result`` content: ``.result``, falling
    back to the text of its ``.items`` (same sources as
    ``agents/context_budget.py::_result_text``)."""
    result = getattr(content, "result", None)
    if result is not None and str(result):
        return str(result)
    return "\n".join(
        getattr(item, "text", None) or ""
        for item in getattr(content, "items", None) or []
        if getattr(item, "type", None) == "text"
    )


def _tool_entries(message: object) -> list[ArtMessage]:
    """One tool-role entry per ``function_result`` content, each with its
    own ``call_id`` (#8a). ``message.text`` can't be used: in
    agent-framework-core 1.11 it joins only ``type == "text"`` contents, so
    every real tool result read as "". A message with no function_result
    content (hand-built test doubles) keeps its plain text."""
    entries: list[ArtMessage] = []
    for content in getattr(message, "contents", None) or []:
        if getattr(content, "type", None) != "function_result":
            continue
        call_id = getattr(content, "call_id", None)
        entries.append(
            _as_art_message(
                "tool",
                _function_result_text(content),
                tool_call_id=str(call_id) if call_id else None,
            )
        )
    if entries:
        return entries
    text = getattr(message, "text", None) or ""
    return [_as_art_message("tool", text)]


def _tool_calls(message: object) -> list[dict[str, Any]]:
    """OpenAI-shaped ``tool_calls`` for an assistant message's function-call
    content, if any (``Content.from_function_call(call_id, name, arguments)``).

    Needed on the *fallback* (no-Choice) path specifically: when a Choice
    is captured, ``choice.message.tool_calls`` already carries this; when a
    turn is a pure tool call with no text (no Choice, per
    ``choice_from_message``'s documented limit), this is the only place
    that information survives -- without it, the fallback plain-dict
    assistant message would render as an empty turn preceding a tool-role
    message that answers a call nobody can see.
    """
    calls: list[dict[str, Any]] = []
    for content in getattr(message, "contents", None) or []:
        if getattr(content, "type", None) != "function_call":
            continue
        call_id = getattr(content, "call_id", None)
        name = getattr(content, "name", None)
        if not call_id or not name:
            continue
        arguments = getattr(content, "arguments", None)
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments or {})
        calls.append(
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        )
    return calls


def _entries_for_turn(turn: AgentTurn) -> list[_MessageOrChoice]:
    """Flatten one real ``AgentTurn`` into ``messages_and_choices`` entries.

    An assistant message becomes a trainable ``Choice`` when
    ``choice_from_message`` found one (text content, logprobs requested);
    everything else -- system/user/tool messages, and assistant turns that
    were pure tool calls with no text -- is recorded as plain-dict context,
    carrying no gradient, but with its ``tool_calls``/``tool_call_id``
    preserved so the transcript stays coherent even where it isn't
    trainable. See ``choice_from_message``'s docstring in
    ``agents/topology.py`` for exactly why tool-call turns fall in that
    second bucket.
    """
    entries: list[_MessageOrChoice] = []
    for message in turn.messages:
        role = getattr(message, "role", None) or "user"
        text = getattr(message, "text", None) or ""
        if role == "assistant":
            choice = choice_from_message(message)
            entries.append(
                choice
                if choice is not None
                else _as_art_message(role, text, tool_calls=_tool_calls(message))
            )
        elif role == "tool":
            entries.extend(_tool_entries(message))
        else:
            entries.append(_as_art_message(role, text))
    return entries


def build_trajectory_from_result(
    *,
    question: str,
    result: PipelineResult,
    reward: float,
    extra_metrics: dict[str, float] | None = None,
) -> art.Trajectory:
    """Flatten one ``PipelineResult`` into an ``art.Trajectory``.

    Records the *real* Manager -> Browser* -> Synthesizer calls
    (``result.role_turns``, populated only when ``run_pipeline`` was called
    with ``capture_logprobs=True`` -- see ``rollout_fn`` below) as one
    history per agent call: the first in ``messages_and_choices``/``tools``,
    every later one in ``additional_histories``, each opening with that
    call's system + user messages; ``metadata["history_roles"]`` names them
    in order. The single downstream ``reward`` is broadcast across every
    trainable span. This replaces the fabricated
    ``(question, final_answer)`` stub this function used to always return:
    trainable spans now carry the logprobs the policy actually produced
    under each role's real system prompt, instead of teacher-forcing text
    against a context it was never sampled under.

    One thing this does NOT fix, still coarse and a deliberate,
    simplest-correct-fix choice rather than the only possible one: credit
    assignment across roles -- one reward broadcast across the whole real
    sequence, not a role-specific reward.

    A Browser turn's tool-call decisions (which tool, which args) ARE now
    trainable, single-tool-call turns only -- ``rollout_fn`` builds the
    pipeline with ``trainable=True``, which swaps in
    ``rl.trainable_client.TrainableOpenAIChatCompletionClient`` so that
    ``Choice`` survives instead of MAF's stock client discarding it (see
    ``agents/topology.py``'s ``AgentTurn``/``choice_from_message``
    docstrings). Unverified against a live server still (check on the
    first real M8 run), same as everything else in this module.

    Falls back to the old fabricated single-turn shape when
    ``result.role_turns`` is empty (``run_pipeline`` called without
    ``capture_logprobs=True``), so this stays usable for callers/tests that
    don't need the real trace.

    ``extra_metrics``, when given, merges onto the trajectory's metrics
    dict -- used by ``rollout_fn`` to carry the ``reward/*`` shaping
    components (base score, turn penalty, hallucination penalty, shaped
    score) alongside the standard ones, so W&B shows both without a
    separate logging path.
    """
    base_metrics: dict[str, float | int | bool] = {
        "num_sub_questions": float(len(result.sub_questions)),
        "num_raw_findings": float(len(result.raw_findings)),
        **(extra_metrics or {}),
    }
    metadata: dict[str, float | int | str | bool | None] = {
        "question_id": result.question_id,
        "memory_strategy": result.memory_strategy,
        "num_sub_questions": len(result.sub_questions),
        "final_answer": result.final_answer[:2000],
    }

    if not result.role_turns:
        return art.Trajectory(
            messages_and_choices=[
                _as_art_message("user", question),
                _as_art_message("assistant", result.final_answer),
            ],
            reward=reward,
            metrics=base_metrics,
            metadata=metadata,
        )

    if result.context_stats is not None:
        # B1 guard counters -> W&B alongside the reward/* metrics.
        base_metrics.update(
            {
                f"context/{k}": float(v)
                for k, v in result.context_stats.as_dict().items()
            }
        )

    if result.tool_guard_stats is not None:
        base_metrics.update(
            {
                f"tools/{k}": float(v)
                for k, v in result.tool_guard_stats.as_dict().items()
            }
        )

    # One history per agent call (#8d): each call is a separate conversation
    # (own system prompt, own prompt, own tools), so gluing them into one
    # fake conversation misrepresented what the model saw. Training is
    # unaffected -- ART trains on each trainable Choice's own vLLM token
    # ids, iterating histories in order (tests/test_rollout.py pins this).
    # Replies cut at their max_tokens cap, per role (item 8c) -- a W&B
    # metric, so caps that are too tight show up.
    for role in _TRUNCATION_ROLES:
        base_metrics[f"gen/truncated_{role}"] = float(
            sum(turn.truncated for r, turn in result.role_turns if r == role)
        )

    histories: list[tuple[list[_MessageOrChoice], list[dict[str, Any]] | None]] = []
    for _role, turn in result.role_turns:
        entries: list[_MessageOrChoice] = []
        if turn.instructions:
            entries.append(_as_art_message("system", turn.instructions))
        if turn.prompt:
            entries.append(_as_art_message("user", turn.prompt))
        entries.extend(_entries_for_turn(turn))
        histories.append((entries, turn.tool_schemas))
    _require_vllm_token_ids(histories)
    metadata["history_roles"] = ",".join(role for role, _turn in result.role_turns)
    (messages_and_choices, tools), *later = histories

    return art.Trajectory(
        messages_and_choices=messages_and_choices,
        tools=cast(Any, tools),
        additional_histories=[
            art.trajectories.LegacyHistory(
                messages_and_choices=entries, tools=cast(Any, history_tools)
            )
            for entries, history_tools in later
        ],
        reward=reward,
        metrics={**base_metrics, "num_role_turns": float(len(result.role_turns))},
        metadata=metadata,
    )


_TRUNCATION_ROLES = (
    "manager",
    "browser",
    "browser_recovery",
    "synthesizer",
    "compressor",
)


def _require_vllm_token_ids(
    histories: list[tuple[list[_MessageOrChoice], list[dict[str, Any]] | None]],
) -> None:
    """Fail loudly if a trainable Choice (one with logprobs -- what ART
    trains on with allow_training_without_logprobs=False) lacks vLLM's
    ``prompt_token_ids``/``token_ids`` (#8e). ART 0.5.20 raises on this
    itself today; this keeps a future ART/client change from silently
    moving training onto re-rendered messages."""
    for entries, _tools in histories:
        for entry in entries:
            if not isinstance(entry, OpenAIChoice) or entry.logprobs is None:
                continue
            # Same place ART reads them (art/preprocessing/vllm_tokens.py).
            extra = entry.model_extra or {}
            if "prompt_token_ids" not in extra or "token_ids" not in extra:
                raise RuntimeError(
                    "trainable Choice is missing vLLM prompt_token_ids/token_ids "
                    "-- the endpoint must be called with return_token_ids "
                    "(see agents/topology.py::_run_agent)"
                )


async def rollout_fn(
    model: art.TrainableModel,
    question: Question,
    *,
    judge: JudgeClient,
    tracker: TelemetryTracker,
    tool_scope: str = "wiki_paper",
    prefer_compiled: bool = True,
    penalize_turns: bool = False,
    turn_penalty_weight: float = 0.03,
    penalize_hallucination: bool = False,
    hallucination_penalty_weight: float = 0.15,
    memory: str = "stateless",
) -> art.Trajectory:
    """One ART rollout: run the MAS pipeline against ``model``'s inference
    endpoint, grade it, return a scored ``Trajectory``.

    ``model.inference_base_url`` is ART's field for the OpenAI-compatible
    endpoint a ``TrainableModel`` exposes during training -- pointing
    ``Settings.slm_base_url`` there is the entire integration surface, per
    the plan's Phase 0 design. The model *name* sent with each request is
    NOT ``model.inference_model_name`` directly (see below) -- that field
    is unversioned and ART's ServerlessBackend rejects it outright.

    ``tool_scope`` defaults to ``"wiki_paper"`` -- without this, rollouts
    would fall through to ``Settings``' class default (general scope minus
    Tavily) and hit ``web_search``/SearXNG at training volume, the exact
    ban risk ``config/tool_scopes.py`` exists to prevent (confirmed no
    scope was ever set here previously). ``prefer_compiled`` defaults to
    ``True`` so a DSPy-compiled prompt (``scripts/compile_dspy.py``) is
    used once one exists; ``prompts/registry.py::load_prompt`` no-ops back
    to the hand-written prompt if it doesn't, so this is safe either way.

    Reward dispatch is on the ``Question`` itself, not a separately-passed
    rubric list: a rubric-bearing question (ResearchRubrics-shaped,
    including DR-Tulu's own rl-data) grades via the judge; a verifiable-
    answer question (MuSiQue/HotpotQA/FRAMES-shaped) grades judge-free via
    exact match -- see ``rl/rubric_reward.py``. A question with neither is
    a caller bug, not a silent zero-reward.

    ``penalize_turns``/``penalize_hallucination`` (both default off, so the
    baseline arm's reward is byte-identical unless explicitly turned on)
    apply ``rubric_reward.apply_reward_shaping`` on top of the primary
    score above -- see that function's docstring for the exact math. The
    hallucination check reuses this same ``judge`` (one extra judge call
    per rollout only when the flag is on), not a separate provider.
    """
    result = await _run_rollout_pipeline(
        model,
        question,
        tracker=tracker,
        tool_scope=tool_scope,
        prefer_compiled=prefer_compiled,
        memory=memory,
    )

    if question.rubrics is not None:
        outcomes = await score_rollout_group(
            judge=judge,
            prompt=question.prompt,
            question_id=question.question_id,
            rollouts=[result.final_answer],
            rubrics=question.rubrics,
        )
    elif question.answer is not None:
        outcomes = await score_rollout_group_verifiable(
            prompt=question.prompt,
            question_id=question.question_id,
            gold_answer=question.answer,
            aliases=question.answer_aliases,
            rollouts=[result.final_answer],
        )
    else:
        raise ValueError(
            f"question {question.question_id!r} has neither .rubrics nor "
            ".answer -- nothing to grade against"
        )
    reward = outcomes[0].score if outcomes else 0.0

    extra_metrics: dict[str, float] | None = None
    if penalize_turns or penalize_hallucination:
        is_hallucinating = False
        hallucination_parse_failed = False
        if penalize_hallucination:
            verdict = await judge.grade_hallucination(
                question=question.prompt,
                findings=result.findings,
                response=result.final_answer,
                question_id=question.question_id,
            )
            # None = judge reply unparseable even after a retry (#12): keep
            # the "not hallucinating" default, but make it visible.
            is_hallucinating = bool(verdict)
            hallucination_parse_failed = verdict is None
        reward, extra_metrics = apply_reward_shaping(
            base_score=reward,
            num_role_turns=len(result.role_turns),
            is_hallucinating=is_hallucinating,
            turn_penalty_weight=turn_penalty_weight if penalize_turns else 0.0,
            hallucination_penalty_weight=hallucination_penalty_weight,
        )
        if penalize_hallucination:
            extra_metrics["reward/hallucination_parse_failed"] = float(
                hallucination_parse_failed
            )

    return build_trajectory_from_result(
        question=question.prompt,
        result=result,
        reward=reward,
        extra_metrics=extra_metrics,
    )


async def _run_rollout_pipeline(
    model: art.TrainableModel,
    question: Question,
    *,
    tracker: TelemetryTracker,
    tool_scope: str,
    prefer_compiled: bool,
    memory: str = "stateless",
) -> PipelineResult:
    """Run the MAS pipeline once against ``model``'s current checkpoint --
    the ungraded half of a rollout, shared by ``rollout_fn`` and the
    evolving-rubrics path in ``run_rollout_group``.

    ``memory`` is a ``memory/`` registry key (e.g. ``"folding"``), the same
    strategies the eval scripts' ``--memory`` uses. ``"stateless"`` passes
    no strategy at all, exactly as before this option existed."""
    # model.inference_model_name is UNVERSIONED (no :stepN suffix) --
    # confirmed live 2026-09-28 that ART's ServerlessBackend rejects it
    # outright for inference ("LoRA inference requires an explicit
    # checkpoint... Unversioned references and aliases such as 'latest'
    # are not supported"), even for a model that has never been trained: a
    # fresh registration IS servable, but only via the explicit
    # ``:step0`` reference, which the server auto-provisions as the base
    # weights. get_inference_name(step=...) is the versioned name that
    # actually works -- matches OpenPipe's own reference training loop
    # (`start_step = await model.get_step()` immediately after
    # registration, before any rollout).
    step = await model.get_step()
    settings = Settings(
        slm_base_url=model.inference_base_url or "",
        slm_api_key=model.inference_api_key or "EMPTY",
        slm_model=model.get_inference_name(step=step),
        mcp_enabled_tools=get_tool_scope(tool_scope),
        # Always the policy's true distribution (item 8b), whatever .env says:
        # the train profile, and none of the explicit llm_* overrides (a
        # seed would also make every rollout of a GRPO group identical).
        sampling_profile="train",
        llm_temperature=None,
        llm_top_p=None,
        llm_seed=None,
    )
    # Endpoint/name come from ART; *behaviour* (tool-call quirks, code-exec
    # support, context window) from the registry entry for the same base
    # model -- e.g. Llama 3.1 8B needs single_tool_call_per_turn and
    # supports_code_exec=False here exactly as in evals, or rollouts 400 on
    # multi-call turns / garble run_python. Unknown base models keep the
    # previous defaults (family="qwen3", everything else ModelSpec's own).
    spec = ModelSpec(
        **{
            "family": "qwen3",
            **behaviour_for_model_id(str(getattr(model, "base_model", "") or "")),
            "key": model.name,
            "model_id": settings.slm_model,
        }
    )
    pipeline = build_pipeline(
        spec=spec,
        settings=settings,
        tracker=tracker,
        prefer_compiled=prefer_compiled,
        trainable=True,
    )

    return await run_pipeline(
        pipeline,
        question.prompt,
        question_id=question.question_id,
        # Same Settings values evals/runner.py passes -- without these,
        # training silently used run_pipeline's own defaults (4 / 8) while
        # eval followed .env (#22).
        max_sub_queries=settings.max_sub_queries,
        max_tool_calls_per_query=settings.max_tool_calls_per_query,
        memory=None if memory == "stateless" else get_memory_strategy(memory),
        capture_logprobs=True,
        answer_mode=question.answer_mode,
    )


@dataclass
class _RubricRollout:
    """One ungraded-by-evolving-rubrics rollout of a rubric question: the
    pipeline result, its verdicts on the question's own (persistent)
    rubrics, and the hallucination flag when that penalty is on."""

    result: PipelineResult
    persistent_score: float
    persistent_verdicts: list[bool]
    is_hallucinating: bool
    hallucination_parse_failed: bool = False


async def _rubric_rollout(
    model: art.TrainableModel,
    question: Question,
    *,
    judge: JudgeClient,
    tracker: TelemetryTracker,
    tool_scope: str,
    prefer_compiled: bool,
    penalize_hallucination: bool,
    memory: str = "stateless",
) -> _RubricRollout:
    """Run + grade one rollout against the persistent rubrics only; the
    evolving rubrics are added once the whole group is in (see
    ``_finalize_with_evolving_rubrics``)."""
    assert question.rubrics is not None
    result = await _run_rollout_pipeline(
        model,
        question,
        tracker=tracker,
        tool_scope=tool_scope,
        prefer_compiled=prefer_compiled,
        memory=memory,
    )
    score, details = await judge.grade_research_rubrics(
        prompt=question.prompt,
        rubrics=question.rubrics,
        response=result.final_answer,
        question_id=question.question_id,
    )
    verdict: bool | None = False
    if penalize_hallucination:
        verdict = await judge.grade_hallucination(
            question=question.prompt,
            findings=result.findings,
            response=result.final_answer,
            question_id=question.question_id,
        )
    return _RubricRollout(
        result=result,
        persistent_score=score,
        persistent_verdicts=[bool(d["satisfied"]) for d in details],
        is_hallucinating=bool(verdict),
        hallucination_parse_failed=verdict is None,
    )


async def _finalize_with_evolving_rubrics(
    rollouts: list[_RubricRollout],
    question: Question,
    *,
    judge: JudgeClient,
    max_new: int,
    penalize_turns: bool,
    turn_penalty_weight: float,
    penalize_hallucination: bool,
    hallucination_penalty_weight: float,
    log_path: Path | None,
) -> list[art.Trajectory]:
    """Evolving-rubrics scoring for one finished group: generate new
    rubrics from all its rollouts (one judge call), grade every rollout on
    them (one judge call each), prune the zero-variance ones, score
    persistent + kept rubrics together, then apply reward shaping on top
    exactly as ``rollout_fn`` does."""
    assert question.rubrics is not None
    persistent = question.rubrics
    generated = await judge.generate_evolving_rubrics(
        prompt=question.prompt,
        rubrics=persistent,
        candidates=[(r.result.findings, r.result.final_answer) for r in rollouts],
        question_id=question.question_id,
        max_new=max_new,
    )
    # None = judge reply unparseable even after a retry (#12): "no new
    # rubrics", counted in rubrics/evolving_parse_failed.
    evolving_parse_failed = generated is None
    evolving = generated or []
    evolving_verdicts: list[list[bool]] = [[] for _ in rollouts]
    if evolving:
        graded = await asyncio.gather(
            *(
                judge.grade_research_rubrics(
                    prompt=question.prompt,
                    rubrics=evolving,
                    response=r.result.final_answer,
                    question_id=question.question_id,
                )
                for r in rollouts
            ),
            return_exceptions=True,
        )
        failures = [g for g in graded if isinstance(g, BaseException)]
        if any(not isinstance(f, JudgeParseError) for f in failures):
            raise next(f for f in failures if not isinstance(f, JudgeParseError))
        if failures:
            # One unparseable verdict on the *generated* rubrics would leave
            # the group scored on different rubric sets -- drop the evolving
            # rubrics for this group instead (persistent-only scoring, as
            # for an unparseable generation) rather than failing every
            # rollout in it (#12).
            logger.warning(
                "evolving rubric grading unparseable for %d of %d rollouts "
                "(question %s); scoring on persistent rubrics only",
                len(failures),
                len(rollouts),
                question.question_id,
            )
            evolving_parse_failed = True
            evolving = []
        else:
            evolving_verdicts = [
                [bool(d["satisfied"]) for d in cast(tuple[float, Any], g)[1]]
                for g in graded
            ]
    kept, scores = combine_with_evolving_rubrics(
        persistent=persistent,
        persistent_verdicts=[r.persistent_verdicts for r in rollouts],
        evolving=evolving,
        evolving_verdicts=evolving_verdicts,
    )

    trajectories = []
    for r, score in zip(rollouts, scores, strict=True):
        reward = score
        metrics: dict[str, float] = {
            "rubrics/persistent_score": r.persistent_score,
            "rubrics/evolving_generated": float(len(evolving)),
            "rubrics/evolving_kept": float(len(kept)),
            "rubrics/evolving_parse_failed": float(evolving_parse_failed),
        }
        if penalize_turns or penalize_hallucination:
            reward, shaping = apply_reward_shaping(
                base_score=score,
                num_role_turns=len(r.result.role_turns),
                is_hallucinating=r.is_hallucinating,
                turn_penalty_weight=turn_penalty_weight if penalize_turns else 0.0,
                hallucination_penalty_weight=hallucination_penalty_weight,
            )
            metrics.update(shaping)
            if penalize_hallucination:
                metrics["reward/hallucination_parse_failed"] = float(
                    r.hallucination_parse_failed
                )
        trajectories.append(
            build_trajectory_from_result(
                question=question.prompt,
                result=r.result,
                reward=reward,
                extra_metrics=metrics,
            )
        )

    if log_path is not None:
        record = {
            "question_id": question.question_id,
            "generated": [r.model_dump() for r in evolving],
            "kept": [r.model_dump() for r in kept],
            "persistent_scores": [r.persistent_score for r in rollouts],
            "combined_scores": scores,
        }
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return trajectories


async def _gather_rounds[T](
    one: Callable[[], Awaitable[T]],
    *,
    group_size: int,
    succeeded: Callable[[T], bool],
    never_give_up: bool,
    max_extra_rounds: int,
    question_id: str,
) -> tuple[list[T], int, bool]:
    """One round of ``group_size`` concurrent rollouts, plus -- with
    ``never_give_up`` -- up to ``max_extra_rounds`` retry rounds while
    nothing has ``succeeded`` (see ``run_rollout_group``). Returns
    ``(rollouts, extra_rounds, solved_on_retry)``."""
    items: list[T] = list(await asyncio.gather(*(one() for _ in range(group_size))))
    extra_rounds = 0
    if never_give_up:
        while extra_rounds < max_extra_rounds and not any(succeeded(t) for t in items):
            extra_rounds += 1
            # The first round's exceptions still propagate to
            # art.gather_trajectory_groups' max_exceptions accounting, exactly
            # as without NGU. In a *retry* round, a crashed rollout is
            # dropped, the round's other rollouts are kept, and retrying
            # stops -- repeated failures are more likely a broken tool or
            # server than bad luck, so more retries would only burn compute.
            results = await asyncio.gather(
                *(one() for _ in range(group_size)), return_exceptions=True
            )
            failures = [r for r in results if isinstance(r, BaseException)]
            items.extend(r for r in results if not isinstance(r, BaseException))
            if failures:
                logger.warning(
                    "never-give-up: %d of %d rollouts failed in retry round %d "
                    "for question %s; stopping retries with %d rollouts",
                    len(failures),
                    group_size,
                    extra_rounds,
                    question_id,
                    len(items),
                    exc_info=failures[0],
                )
                break
    solved_on_retry = extra_rounds > 0 and any(succeeded(t) for t in items)
    return items, extra_rounds, solved_on_retry


async def run_rollout_group(
    model: art.TrainableModel,
    question: Question,
    *,
    group_size: int,
    judge: JudgeClient,
    tracker: TelemetryTracker,
    tool_scope: str = "wiki_paper",
    prefer_compiled: bool = True,
    llm_semaphore: asyncio.Semaphore | None = None,
    penalize_turns: bool = False,
    turn_penalty_weight: float = 0.03,
    penalize_hallucination: bool = False,
    hallucination_penalty_weight: float = 0.15,
    never_give_up: bool = False,
    ngu_max_extra_rounds: int = 2,
    evolving_rubrics: bool = False,
    evolving_rubrics_max: int = 5,
    evolving_rubrics_log: Path | None = None,
    memory: str = "stateless",
) -> art.TrajectoryGroup:
    """Run ``group_size`` rollouts of the same question concurrently --
    one GRPO group.

    Runs the rollouts via ``asyncio.gather``, not a sequential loop: each
    rollout in a group answers the same question independently, so there
    is nothing to serialize on -- matching DR-Tulu's own concurrency
    principle (docs/dr-tulu-agent-infra.md ss2), "fan out freely at the
    call site, cap hard at the resource layer" rather than rationing
    parallelism at the call site itself. Fixed 2026-09-25: this used to
    `await` each rollout one at a time, paying ``group_size``x one
    rollout's latency for no reason.

    ``llm_semaphore``, when given, bounds how many whole rollouts run
    concurrently against the served model -- construct ONE
    ``asyncio.Semaphore(settings.grpo_llm_concurrency)`` per training run
    (not per group/question) and pass the same instance to every call, so
    it actually bounds total in-flight rollouts across every question,
    not just within one group. ``None`` (tests, ad-hoc scripts) means
    unbounded -- ``scripts/train_grpo.py`` always passes a real one.

    GRPO's group-normalized advantage (``rubric_reward.group_advantages``)
    is computed by ART's own trainer from each trajectory's ``.reward``;
    this just gathers the group, it doesn't compute advantages itself.

    ``penalize_turns``/``penalize_hallucination`` and their weights pass
    straight through to every rollout in the group -- see
    ``rollout_fn``'s docstring.

    ``never_give_up`` (default off, so other arms behave exactly as before)
    is a synchronous, capped variant of Never Give Up ("Learning to Solve
    Hard Problems in RL for LLMs by Never Giving Up", arXiv:2609.13443):
    when no rollout of the first round succeeds (see
    ``_ngu_success``), up to ``ngu_max_extra_rounds`` more rounds of
    ``group_size`` rollouts run, stopping after the first round with a
    success, and every rollout gathered becomes ONE larger GRPO group --
    so the rare correct answer gets a large positive advantage instead of
    the all-zero group being dropped. Differences from the paper, which
    runs asynchronously: retries happen inside the same training step, so
    every rollout comes from the current policy (no stale-completion
    filtering or negative-advantage rescaling needed), and the retry
    budget is a hard cap rather than the paper's geometric
    continue-with-probability-p rule. A question still unsolved after the
    cap keeps its all-zero group, which GRPO drops as before. Every
    trajectory in the group carries ``ngu/extra_rounds`` and
    ``ngu/solved_on_retry`` metrics for W&B.

    ``evolving_rubrics`` (default off) applies only to rubric-graded
    questions -- exact-match questions take the normal path even with it
    on. Each rollout is first graded on the question's own (persistent)
    rubrics, which also decides never-give-up retries; once the group is
    complete, ``JudgeClient.generate_evolving_rubrics`` writes up to
    ``evolving_rubrics_max`` new criteria from all its rollouts, every
    rollout is graded on them, zero-variance ones are dropped, and the
    reward becomes the score on persistent + kept rubrics, with reward
    shaping applied on top (DR Tulu's RLER, arXiv:2511.19399, scoped down
    -- see ``rl/rubric_reward.py``). Each group's generated and kept
    rubrics are appended to ``evolving_rubrics_log`` (JSONL) when given.

    ``memory`` selects the memory/context strategy every rollout runs
    under (``memory/`` registry key; default ``"stateless"``).
    """
    if ngu_max_extra_rounds < 0:
        raise ValueError("ngu_max_extra_rounds must be >= 0")
    if evolving_rubrics_max < 1:
        raise ValueError("evolving_rubrics_max must be >= 1")

    async def _one_rollout() -> art.Trajectory:
        async with llm_semaphore or contextlib.nullcontext():
            return await rollout_fn(
                model,
                question,
                judge=judge,
                tracker=tracker,
                tool_scope=tool_scope,
                prefer_compiled=prefer_compiled,
                penalize_turns=penalize_turns,
                turn_penalty_weight=turn_penalty_weight,
                penalize_hallucination=penalize_hallucination,
                hallucination_penalty_weight=hallucination_penalty_weight,
                memory=memory,
            )

    async def _one_rubric_rollout() -> _RubricRollout:
        async with llm_semaphore or contextlib.nullcontext():
            return await _rubric_rollout(
                model,
                question,
                judge=judge,
                tracker=tracker,
                tool_scope=tool_scope,
                prefer_compiled=prefer_compiled,
                penalize_hallucination=penalize_hallucination,
                memory=memory,
            )

    trajectories: list[Any]
    if evolving_rubrics and question.rubrics is not None:
        rubric_rollouts, extra_rounds, solved_on_retry = await _gather_rounds(
            _one_rubric_rollout,
            group_size=group_size,
            succeeded=lambda r: r.persistent_score > 0.0,
            never_give_up=never_give_up,
            max_extra_rounds=ngu_max_extra_rounds,
            question_id=question.question_id,
        )
        trajectories = await _finalize_with_evolving_rubrics(
            rubric_rollouts,
            question,
            judge=judge,
            max_new=evolving_rubrics_max,
            penalize_turns=penalize_turns,
            turn_penalty_weight=turn_penalty_weight,
            penalize_hallucination=penalize_hallucination,
            hallucination_penalty_weight=hallucination_penalty_weight,
            log_path=evolving_rubrics_log,
        )
    else:
        trajectories, extra_rounds, solved_on_retry = await _gather_rounds(
            _one_rollout,
            group_size=group_size,
            succeeded=_ngu_success,
            never_give_up=never_give_up,
            max_extra_rounds=ngu_max_extra_rounds,
            question_id=question.question_id,
        )
    if never_give_up:
        for t in trajectories:
            t.metrics["ngu/extra_rounds"] = float(extra_rounds)
            t.metrics["ngu/solved_on_retry"] = float(solved_on_retry)
    return art.TrajectoryGroup(trajectories=trajectories)


def _ngu_success(trajectory: art.Trajectory) -> bool:
    """Whether a rollout counts as solved for never-give-up purposes: its
    primary score (exact match or rubric score) is above 0, judged *before*
    reward shaping -- a correct answer whose turn/hallucination penalties
    clip the shaped reward to 0 still means the question is solvable, so
    retrying it would only buy more rollouts of an already-solved question.
    ``reward/base`` is only present when shaping is on; without shaping the
    reward is the primary score itself."""
    return float(trajectory.metrics.get("reward/base", trajectory.reward)) > 0.0
