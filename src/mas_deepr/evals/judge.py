"""LLM-as-judge grading for BrowseComp and any rubric-graded source
(ResearchRubrics, ResearchQA, HealthBench, ...).

The BrowseComp grader prompt is the published OpenAI simple-evals template
(github.com/openai/simple-evals/browsecomp_eval.py) so scored accuracy is
comparable to published baselines. The rubric grader applies each
question's rubric criteria independently and reports a weighted-compliance
score, clamped to [0, 1] -- weights may be negative (HealthBench marks
undesirable behavior this way; a satisfied negative-weight criterion
subtracts from the score instead of adding to it). Per the plan (Phase 3),
calibrate this judge against hand labels before trusting it as a GRPO
reward signal.
"""

import json
import logging
import re
from collections import Counter
from collections.abc import Callable
from typing import Any, cast

from agent_framework import Agent, ChatOptions

from mas_deepr.config import ModelSpec, Settings
from mas_deepr.data.schema import RubricCriterion
from mas_deepr.llm import build_chat_client
from mas_deepr.telemetry import TelemetryTracker, Timer, usage_from_response

logger = logging.getLogger(__name__)

# Appended to the prompt for the single retry after an unparseable reply.
_JSON_ONLY_RETRY = "\n\nReturn only the JSON."

# Verbatim from openai/simple-evals browsecomp_eval.py (GRADER_TEMPLATE).
_BROWSECOMP_GRADER_TEMPLATE = """
Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.
""".strip()

_RUBRIC_JUDGE_INSTRUCTIONS = """
You are a strict, careful research-report evaluator. You will be given a
research prompt, a response to it, and a numbered list of rubric criteria.
For each criterion, decide whether the response satisfies it.

Respond with ONLY a JSON array, one object per criterion, in this exact
form: [{"index": 0, "satisfied": true}, {"index": 1, "satisfied": false}, ...]
No prose before or after the JSON.
""".strip()

_HALLUCINATION_JUDGE_INSTRUCTIONS = """
You are a strict fact-checker. You will be given a research question, the
evidence an assistant gathered while researching it (its "findings"), and
the assistant's final answer. Decide whether the final answer asserts any
concrete claim (a fact, number, name, date, or quote) that is NOT supported
by the findings -- i.e. the assistant made something up rather than basing
its answer on what it actually found.

Respond with ONLY a JSON object in this exact form:
{"hallucinated": true} or {"hallucinated": false}
No prose before or after the JSON. If the findings are too sparse to judge
either way, answer {"hallucinated": false} -- absence of evidence for a
claim is not the same as evidence the claim is fabricated, and this check
should only catch clear, checkable fabrication.
""".strip()


_EVOLVING_RUBRIC_INSTRUCTIONS = """
You are writing additional grading criteria for a research question, in the
style of DR Tulu's evolving rubrics. You will be given the question, its
existing rubric criteria, and several candidate responses written by the same
research assistant, each with the evidence it gathered and its final answer.

Write between 1 and {max_new} NEW criteria that separate the better candidates
from the worse ones:
- "positive" criteria: specific strengths, or relevant facts and insights that
  some candidates found and others missed, not already covered by the existing
  criteria.
- "negative" criteria: undesirable behaviours seen in some candidates, such as
  claims not supported by the gathered evidence, copying evidence verbatim
  instead of answering, padding, or ignoring part of the question.
Each criterion must be one checkable statement about a response, must not
repeat an existing criterion, and should be met by some candidates but not all.

Respond with ONLY a JSON array in this exact form:
[{{"type": "positive", "criterion": "..."}}, {{"type": "negative", "criterion": "..."}}]
No prose before or after the JSON.
""".strip()

# Per-candidate truncation for the rubric-generation prompt: enough of the
# evidence and answer to compare candidates, bounded so a 12-rollout
# never-give-up group still fits comfortably in the judge's context.
_EVOLVING_FINDINGS_CHARS = 1500
_EVOLVING_ANSWER_CHARS = 2500


def judge_sampling_options(settings: Settings) -> dict[str, float | int]:
    """Only judge sampling options that are explicitly set (never sends None)."""
    options: dict[str, float | int | None] = {
        "temperature": settings.judge_temperature,
        "seed": settings.judge_seed,
    }
    return {k: v for k, v in options.items() if v is not None}


class JudgeParseError(ValueError):
    """The judge's reply held no JSON of the expected shape (#12). Raised
    instead of silently scoring 0; ``raw`` keeps the reply for logging."""

    def __init__(self, message: str, *, raw: str = "") -> None:
        super().__init__(message)
        self.raw = raw


class JudgeClient:
    """Wraps a frontier judge model behind the same Agent/telemetry pattern
    used by the research pipeline, so judge calls are logged identically."""

    def __init__(
        self,
        *,
        spec: ModelSpec,
        settings: Settings,
        tracker: TelemetryTracker,
        raise_on_parse_error: bool = False,
    ) -> None:
        client = build_chat_client(spec, settings)
        self._agent = Agent(
            client,
            instructions="You are a precise, literal grading assistant.",
            name="judge",
        )
        self._spec = spec
        self._tracker = tracker
        self._sampling = judge_sampling_options(settings)
        self._raise_on_parse_error = raise_on_parse_error
        self.parse_failures: Counter[str] = Counter()

    async def _run(self, prompt: str, *, question_id: str) -> str:
        options: ChatOptions | None = (
            cast(ChatOptions, dict(self._sampling)) if self._sampling else None
        )
        failure: Exception | None = None
        with Timer() as t:
            try:
                resp = await self._agent.run(prompt, options=options)
            except Exception as e:
                failure = e
        if failure is not None:
            # Recorded like _run_agent's failures (#12) -- after the Timer
            # block, so latency_s is the real time spent (item 8e).
            self._tracker.record(
                role="judge",
                spec=self._spec,
                input_tokens=0,
                output_tokens=0,
                latency_s=t.elapsed_s,
                question_id=question_id,
                error=f"{type(failure).__name__}: {failure}",
            )
            raise failure
        input_tokens, output_tokens = usage_from_response(resp)
        self._tracker.record(
            role="judge",
            spec=self._spec,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_s=t.elapsed_s,
            question_id=question_id,
        )
        return resp.text or ""

    async def _run_parsed[T](
        self,
        prompt: str,
        *,
        question_id: str,
        kind: str,
        parse: Callable[[str], T],
    ) -> T:
        """Run the judge and parse its JSON; on a parse failure retry once
        with "Return only the JSON". A second failure is counted in
        ``parse_failures[kind]``, logs the first 500 chars of the reply and
        raises ``JudgeParseError`` (#12) -- callers decide whether that
        becomes an error or a conservative default."""
        out = await self._run(prompt, question_id=question_id)
        try:
            return parse(out)
        except JudgeParseError:
            logger.info("judge reply unparseable, retrying question_id=%s", question_id)
        out = await self._run(prompt + _JSON_ONLY_RETRY, question_id=question_id)
        try:
            return parse(out)
        except JudgeParseError as e:
            self.parse_failures[kind] += 1
            logger.warning(
                "judge parse failure kind=%s question_id=%s (after retry): %r",
                kind,
                question_id,
                out[:500],
            )
            raise JudgeParseError(str(e), raw=out) from e

    def _record_parse_failure(self, kind: str, *, question_id: str) -> None:
        self.parse_failures[kind] += 1
        logger.warning("judge parse failure kind=%s question_id=%s", kind, question_id)
        if self._raise_on_parse_error:
            raise JudgeParseError(f"Unparseable {kind} judge response")

    async def grade_browsecomp(
        self, *, question: str, correct_answer: str, response: str, question_id: str
    ) -> bool:
        prompt = _BROWSECOMP_GRADER_TEMPLATE.format(
            question=question, correct_answer=correct_answer, response=response
        )
        out = await self._run(prompt, question_id=question_id)
        # Last match, not first: the grader template's verdict line comes
        # after ``reasoning``, which could itself echo the word "correct:".
        matches = re.findall(r"correct:\s*(yes|no)", out.lower())
        if not matches:
            self._record_parse_failure("browsecomp", question_id=question_id)
            return False
        return matches[-1] == "yes"

    async def grade_research_rubrics(
        self,
        *,
        prompt: str,
        rubrics: list[RubricCriterion],
        response: str,
        question_id: str,
    ) -> tuple[float, list[dict[str, Any]]]:
        rubric_lines = "\n".join(
            f"{i}. [{r.axis}, weight={r.weight}] {r.criterion}"
            for i, r in enumerate(rubrics)
        )
        judge_prompt = (
            f"{_RUBRIC_JUDGE_INSTRUCTIONS}\n\n"
            f"Research prompt: {prompt}\n\n"
            f"Response:\n{response}\n\n"
            f"Rubric criteria:\n{rubric_lines}"
        )
        # Raises JudgeParseError when unparseable even after one retry: an
        # eval error record / a failed training rollout, never a silent 0.
        verdicts = await self._run_parsed(
            judge_prompt,
            question_id=question_id,
            kind="rubrics",
            parse=lambda out: _parse_rubric_verdicts(out, num_criteria=len(rubrics)),
        )
        score = _weighted_rubric_score(rubrics, verdicts)
        return score, [
            {"criterion": r.criterion, "satisfied": v}
            for r, v in zip(rubrics, verdicts, strict=True)
        ]

    async def grade_hallucination(
        self,
        *,
        question: str,
        findings: list[str],
        response: str,
        question_id: str,
    ) -> bool | None:
        """Cheap, reusable fabrication check for GRPO reward shaping
        (``rl/rubric_reward.py::apply_reward_shaping``) -- same judge client
        already configured for the rollout (no new provider, billed the
        same way as every other judge call).

        Returns None when the reply can't be parsed even after one retry:
        callers treat that as "not hallucinating" (a judge hiccup must not
        tank a rollout's reward via the shaping penalty) but count it --
        ``reward/hallucination_parse_failed`` (#12).
        """
        findings_block = (
            "\n".join(f"- {f}" for f in findings) if findings else "(no findings)"
        )
        judge_prompt = (
            f"{_HALLUCINATION_JUDGE_INSTRUCTIONS}\n\n"
            f"Question: {question}\n\n"
            f"Findings:\n{findings_block}\n\n"
            f"Final answer: {response}"
        )
        try:
            return await self._run_parsed(
                judge_prompt,
                question_id=question_id,
                kind="hallucination",
                parse=_parse_hallucination_verdict,
            )
        except JudgeParseError:
            if self._raise_on_parse_error:
                raise
            return None

    async def generate_evolving_rubrics(
        self,
        *,
        prompt: str,
        rubrics: list[RubricCriterion],
        candidates: list[tuple[list[str], str]],
        question_id: str,
        max_new: int = 5,
    ) -> list[RubricCriterion] | None:
        """DR Tulu's RLER rubric generator (arXiv:2511.19399, Sec. 3.1),
        scoped down: given the question, its existing ("persistent")
        rubrics and one GRPO group's rollouts -- each as ``(findings,
        final_answer)``, the findings being the privileged evidence the
        policy gathered -- write up to ``max_new`` new criteria that
        discriminate within the group. Positive criteria get weight +1,
        negative ones -1 (the paper doesn't publish its weights).

        Same judge client as every other judge call. Returns None when the
        judge's output doesn't parse even after one retry -- callers treat
        it as "no new rubrics" (persistent-rubric-only scoring rather than
        failing the rollout) and count it (#12).
        """
        blocks = []
        for i, (findings, answer) in enumerate(candidates):
            evidence = "\n".join(f"- {f}" for f in findings) or "(no findings)"
            blocks.append(
                f"Candidate {i}:\nEvidence:\n{evidence[:_EVOLVING_FINDINGS_CHARS]}\n"
                f"Final answer:\n{answer[:_EVOLVING_ANSWER_CHARS]}"
            )
        existing = (
            "\n".join(f"- {r.criterion}" for r in rubrics) if rubrics else "(none)"
        )
        judge_prompt = (
            f"{_EVOLVING_RUBRIC_INSTRUCTIONS.format(max_new=max_new)}\n\n"
            f"Research question: {prompt}\n\n"
            f"Existing criteria:\n{existing}\n\n" + "\n\n".join(blocks)
        )
        try:
            return await self._run_parsed(
                judge_prompt,
                question_id=question_id,
                kind="evolving_rubrics",
                parse=lambda out: _parse_evolving_rubrics(out, max_new=max_new),
            )
        except JudgeParseError:
            if self._raise_on_parse_error:
                raise
            return None


def _weighted_rubric_score(
    rubrics: list[RubricCriterion],
    verdicts: list[bool],
    *,
    clamp_negative: bool = True,
) -> float:
    """Weighted-compliance score in [0, 1] (or signed when ``clamp_negative=False``).

    Denominator is the sum of *positive-weight* criteria only, not all
    criteria -- matching OpenAI's own HealthBench reference implementation
    (``calculate_score()`` in openai/simple-evals/healthbench_eval.py:
    ``total_possible_points = sum(points for points > 0)``). Some sources
    (HealthBench) mark undesirable criteria with a *negative* weight
    ("advises against seeing a doctor") -- these only ever subtract when
    satisfied, they don't enlarge the denominator (a response isn't
    penalized in the denominator for merely having temptations to avoid).
    For an all-positive rubric set (ResearchRubrics, ResearchQA) every
    weight is already positive, so this is identical to
    ``sum(r.weight for r in rubrics)`` -- unchanged output for those
    sources.

    By default clamps at 0 per example so ``EvalRecord.score`` stays in
    [0, 1] for plots/GRPO; pass ``clamp_negative=False`` to retain signed
    scores for aggregate-level HealthBench clipping.
    """
    total_weight = sum(r.weight for r in rubrics if r.weight > 0) or 1.0
    achieved_weight = sum(r.weight for r, v in zip(rubrics, verdicts, strict=True) if v)
    raw = achieved_weight / total_weight
    return max(0.0, raw) if clamp_negative else raw


def _extract_json(raw: str, *, expect: type, validate: Callable[[Any], bool]) -> Any:
    """First JSON value in ``raw`` of type ``expect`` that passes
    ``validate`` (#12).

    Decodes with ``json.JSONDecoder().raw_decode`` at every ``[`` / ``{``
    instead of a greedy ``[.*]`` regex -- which spanned from the first
    bracket in any prose ("[Reasoning] ...") to the last one, failed
    ``json.loads`` and silently scored 0. Raises ``JudgeParseError`` when
    nothing fits."""
    opener = "[" if expect is list else "{"
    decoder = json.JSONDecoder()
    idx = raw.find(opener)
    while idx != -1:
        try:
            value, _end = decoder.raw_decode(raw, idx)
        except json.JSONDecodeError:
            value = None
        if isinstance(value, expect) and validate(value):
            return value
        idx = raw.find(opener, idx + 1)
    raise JudgeParseError(f"no valid JSON {expect.__name__} in judge output", raw=raw)


def _is_rubric_verdict(item: Any) -> bool:
    # bool is an int subclass: "index": true must not become index 1.
    index = item.get("index") if isinstance(item, dict) else None
    return (
        isinstance(index, int)
        and not isinstance(index, bool)
        and isinstance(item.get("satisfied"), bool)
    )


def _parse_rubric_verdicts(raw: str, *, num_criteria: int) -> list[bool]:
    """Parse the judge's ``[{"index": int, "satisfied": bool}, ...]``.

    Indices the judge left out (or out of range) default to False; a reply
    with no valid array raises ``JudgeParseError`` instead of scoring 0."""
    parsed = _extract_json(
        raw, expect=list, validate=lambda v: all(_is_rubric_verdict(i) for i in v)
    )
    verdicts = [False] * num_criteria
    for item in parsed:
        idx = item["index"]
        if 0 <= idx < num_criteria:
            verdicts[idx] = item["satisfied"]
    return verdicts


def _parse_evolving_rubrics(raw: str, *, max_new: int) -> list[RubricCriterion]:
    """Parse ``[{"type": "positive"|"negative", "criterion": str}, ...]``
    into weighted criteria (+1 / -1). Malformed entries, unknown types,
    empty or duplicate criteria are skipped; at most ``max_new`` are kept;
    a reply with no array of objects at all (an empty array is a valid "no
    new criteria") raises ``JudgeParseError``."""
    parsed = _extract_json(
        raw,
        expect=list,
        validate=lambda v: not v or any(isinstance(i, dict) for i in v),
    )
    out: list[RubricCriterion] = []
    seen: set[str] = set()
    for item in parsed:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("type", "")).strip().lower()
        text = str(item.get("criterion", "")).strip()
        if kind not in ("positive", "negative") or not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(
            RubricCriterion(
                criterion=text,
                weight=1.0 if kind == "positive" else -1.0,
                axis=f"evolving_{kind}",
            )
        )
        if len(out) >= max_new:
            break
    return out


def _parse_hallucination_verdict(raw: str) -> bool:
    """Parse ``{"hallucinated": bool}``; raises ``JudgeParseError`` when no
    such object is present (``grade_hallucination`` turns that into the
    conservative "not hallucinating" default, after one retry)."""
    parsed = _extract_json(
        raw,
        expect=dict,
        validate=lambda v: isinstance(v.get("hallucinated"), bool),
    )
    return bool(parsed["hallucinated"])
