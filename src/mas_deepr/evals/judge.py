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
from typing import Any, cast

from agent_framework import Agent, ChatOptions

from mas_deepr.config import ModelSpec, Settings
from mas_deepr.data.schema import RubricCriterion
from mas_deepr.llm import build_chat_client
from mas_deepr.telemetry import TelemetryTracker, Timer, usage_from_response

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
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)

logger = logging.getLogger(__name__)


class JudgeParseError(ValueError):
    """Raised when a judge response cannot be parsed and strict mode is on."""


def judge_sampling_options(settings: Settings) -> dict[str, float | int]:
    """Only judge sampling options that are explicitly set (never sends None)."""
    options: dict[str, float | int | None] = {
        "temperature": settings.judge_temperature,
        "seed": settings.judge_seed,
    }
    return {k: v for k, v in options.items() if v is not None}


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
        with Timer() as t:
            resp = await self._agent.run(prompt, options=options)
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
        out = await self._run(judge_prompt, question_id=question_id)
        verdicts, ok = _parse_rubric_verdicts_status(out, num_criteria=len(rubrics))
        if not ok:
            self._record_parse_failure("rubrics", question_id=question_id)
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
    ) -> bool:
        """Cheap, reusable fabrication check for GRPO reward shaping
        (``rl/rubric_reward.py::apply_reward_shaping``) -- same judge client
        already configured for the rollout (no new provider, billed the
        same way as every other judge call). Deliberately conservative:
        defaults to "not hallucinating" both when the judge says so AND
        when its response fails to parse -- a judge hiccup must not
        silently zero out a rollout's reward via the shaping penalty (see
        ``_parse_hallucination_verdict``).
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
        out = await self._run(judge_prompt, question_id=question_id)
        verdict, ok = _parse_hallucination_verdict_status(out)
        if not ok:
            self._record_parse_failure("hallucination", question_id=question_id)
        return verdict

    async def generate_evolving_rubrics(
        self,
        *,
        prompt: str,
        rubrics: list[RubricCriterion],
        candidates: list[tuple[list[str], str]],
        question_id: str,
        max_new: int = 5,
    ) -> list[RubricCriterion]:
        """DR Tulu's RLER rubric generator (arXiv:2511.19399, Sec. 3.1),
        scoped down: given the question, its existing ("persistent")
        rubrics and one GRPO group's rollouts -- each as ``(findings,
        final_answer)``, the findings being the privileged evidence the
        policy gathered -- write up to ``max_new`` new criteria that
        discriminate within the group. Positive criteria get weight +1,
        negative ones -1 (the paper doesn't publish its weights).

        Same judge client as every other judge call. Returns ``[]`` when
        the judge's output doesn't parse, so a judge hiccup degrades to
        persistent-rubric-only scoring rather than failing the rollout.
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
        out = await self._run(judge_prompt, question_id=question_id)
        parsed, ok = _parse_evolving_rubrics_status(out, max_new=max_new)
        if not ok:
            self._record_parse_failure("evolving_rubrics", question_id=question_id)
        return parsed


def _weighted_rubric_score(
    rubrics: list[RubricCriterion], verdicts: list[bool]
) -> float:
    """Weighted-compliance score in [0, 1], signed-weight aware.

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

    Clamped at 0 (OpenAI's own pipeline clips at the aggregate-mean level
    instead of per-example, but mas-deepr's ``EvalRecord.score`` is
    consumed per-question by bootstrap_ci/accuracy-percentage plots/W&B
    metrics that all assume each individual score is already in [0, 1]):
    a response that triggers mostly undesirable criteria scores 0 (as bad
    as it gets), not a confusing negative "accuracy."
    """
    total_weight = sum(r.weight for r in rubrics if r.weight > 0) or 1.0
    achieved_weight = sum(r.weight for r, v in zip(rubrics, verdicts, strict=True) if v)
    return max(0.0, achieved_weight / total_weight)


def _extract_json_value(
    raw: str,
    expected: type[list[Any]] | type[dict[str, Any]],
    *,
    required_key: str | None = None,
) -> Any | None:
    """Decode the first matching JSON list or dict from ``raw`` safely.

    Checks fenced blocks first, then raw text using ``JSONDecoder.raw_decode``
    at each opening delimiter instead of greedy ``re.search(r"\\[.*\\]")`` so
    bracketed prose (e.g. ``Criterion [0] ...``) cannot corrupt parsing.
    """
    decoder = json.JSONDecoder()
    open_char = "[" if expected is list else "{"
    segments = [*_CODE_FENCE_RE.findall(raw), raw]
    fallback: Any | None = None
    for text in segments:
        idx = 0
        while (pos := text.find(open_char, idx)) != -1:
            try:
                obj, _ = decoder.raw_decode(text, pos)
            except json.JSONDecodeError:
                idx = pos + 1
                continue
            if isinstance(obj, expected):
                if expected is list:
                    if obj and all(isinstance(x, dict) for x in obj):
                        return obj
                    if fallback is None or (obj == [] and bool(fallback)):
                        fallback = obj
                else:
                    if required_key is None or required_key in obj:
                        return obj
                    if fallback is None:
                        fallback = obj
            idx = pos + 1
    return fallback


def _parse_rubric_verdicts_status(
    raw: str, *, num_criteria: int
) -> tuple[list[bool], bool]:
    verdicts = [False] * num_criteria
    parsed = _extract_json_value(raw, list)
    if not isinstance(parsed, list):
        return verdicts, False
    for item in parsed:
        if not isinstance(item, dict):
            continue
        idx = item.get("index")
        if isinstance(idx, int) and 0 <= idx < num_criteria:
            verdicts[idx] = bool(item.get("satisfied", False))
    return verdicts, True


def _parse_rubric_verdicts(raw: str, *, num_criteria: int) -> list[bool]:
    """Parse the judge's JSON array; default unparseable/missing entries to False."""
    verdicts, _ = _parse_rubric_verdicts_status(raw, num_criteria=num_criteria)
    return verdicts


def _parse_evolving_rubrics_status(
    raw: str, *, max_new: int
) -> tuple[list[RubricCriterion], bool]:
    parsed = _extract_json_value(raw, list)
    if not isinstance(parsed, list):
        return [], False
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
    return out, True


def _parse_evolving_rubrics(raw: str, *, max_new: int) -> list[RubricCriterion]:
    """Parse ``[{"type": "positive"|"negative", "criterion": str}, ...]``
    into weighted criteria (+1 / -1). Malformed entries, unknown types,
    empty or duplicate criteria are skipped; at most ``max_new`` are kept;
    anything unparseable yields ``[]`` (default-safe: no new rubrics)."""
    rubrics, _ = _parse_evolving_rubrics_status(raw, max_new=max_new)
    return rubrics


def _parse_hallucination_verdict_status(raw: str) -> tuple[bool, bool]:
    parsed = _extract_json_value(raw, dict, required_key="hallucinated")
    if not isinstance(parsed, dict) or "hallucinated" not in parsed:
        return False, False
    return bool(parsed["hallucinated"]), True


def _parse_hallucination_verdict(raw: str) -> bool:
    """Parse ``{"hallucinated": bool}``; default to False (not hallucinating)
    on any parse failure -- same "default-safe" shape as
    ``_parse_rubric_verdicts``, but the safe default here is specifically
    "don't penalize" rather than "don't credit": a garbled judge response
    must not silently tank a rollout's reward through the shaping penalty.
    """
    verdict, _ = _parse_hallucination_verdict_status(raw)
    return verdict
