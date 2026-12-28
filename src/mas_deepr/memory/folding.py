"""Context-Folding: sibling sub-questions see each other's findings.

Today's Manager->Browser* loop is already accidentally isomorphic to
Context-Folding's branch()/return() tools (each sub-question is a branch) --
just blind, since siblings never see each other. The only behavioral delta
this strategy adds is ``prepare_branch``, which renders prior sub-question ->
finding pairs as extra Browser context. v1 ``fold_branch`` is identity (no
new LLM call) -- cheapest strategy to build and run.

Later Browsers also get the list of tool calls already made: without it, two
Browsers made the same call in 15 of 28 questions of a generation probe.
"""

import json

from mas_deepr.memory.base import (
    BranchTrajectory,
    CompressFn,
    MainThreadState,
    PassRecord,
)


def _calls_made(branches: list[BranchTrajectory]) -> list[str]:
    """``tool: query`` of every tool call so far, in order, without repeats."""
    made: dict[str, None] = {}
    for branch in branches:
        for message in branch.messages:
            for content in getattr(message, "contents", None) or []:
                if getattr(content, "type", None) != "function_call":
                    continue
                arguments = getattr(content, "arguments", None)
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        continue
                if isinstance(arguments, dict) and arguments:
                    values = ", ".join(str(v) for v in arguments.values())
                    made[f"{getattr(content, 'name', '')}: {values}"] = None
    return list(made)


class ContextFoldingStrategy:
    name = "folding"
    max_passes = 1

    async def prepare_pass(
        self, *, question: str, prior_passes: list[PassRecord], pass_index: int
    ) -> str:
        return ""

    async def prepare_branch(
        self, *, sub_question: str, main_thread: MainThreadState
    ) -> str:
        if not main_thread.folded:
            return ""
        lines = ["Findings from sibling sub-questions already answered:"]
        lines += [f"- Q: {sq}\n  A: {finding}" for sq, finding in main_thread.folded]
        calls = _calls_made(main_thread.branches)
        if calls:
            lines.append(
                "\nTool calls already made for this question (repeat one only if "
                "you need a different fact from the same result):"
            )
            lines += [f"- {call}" for call in calls]
        return "\n".join(lines)

    async def fold_branch(
        self, *, sub_question: str, raw_finding: str, main_thread: MainThreadState
    ) -> str:
        main_thread.folded.append((sub_question, raw_finding))
        return raw_finding

    async def finalize_pass(
        self,
        *,
        final_answer: str,
        sub_questions: list[str],
        findings: list[str],
        main_thread: MainThreadState,
        pass_index: int,
        compress: CompressFn,
    ) -> PassRecord:
        return PassRecord(
            pass_index=pass_index,
            sub_questions=sub_questions,
            findings=findings,
            final_answer=final_answer,
        )
