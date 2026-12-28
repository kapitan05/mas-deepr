"""YAML-backed prompt registry, separated from execution logic.

Hand-written baselines live in ``templates/<role>.yaml``. Phase 2's DSPy
compile job writes optimized variants to ``templates/<role>.compiled.yaml``;
``load_prompt`` prefers the compiled file when ``prefer_compiled=True`` so
switching a role between hand-written and DSPy-optimized prompts is a flag,
not a code change.

``MAS_DEEPR_COMPILED_PROMPTS_DIR`` moves the compiled files (writing *and*
reading) to another folder, e.g. ``runs/dspy/<model>``: there is otherwise
one compiled slot per role, so compiling for a second model would overwrite
the first model's prompts. Relative paths are taken from the working
directory (the project root for every script). Hand-written prompts always
stay in ``templates/``.
"""

import os
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
COMPILED_PROMPTS_DIR_ENV = "MAS_DEEPR_COMPILED_PROMPTS_DIR"

AnswerMode = Literal["short_form", "long_form"]

# Fixed output contracts, appended by ``load_prompt`` to a role's prompt
# whatever its source (hand-written or DSPy-compiled), so no prompt
# optimization can drop them.
#
# Short-form tasks (FRAMES, MuSiQue, HotpotQA, BrowseComp) need a terse
# ``FINAL ANSWER:`` line that ``evals/graders.py::extract_final_answer`` can
# match against a short gold string. Long-form rubric tasks (ResearchQA,
# HealthBench, ResearchRubrics, DR-Tulu paper rubrics) are graded on the full
# response and should produce a thorough cited report without forcing a terse
# final line. DSPy never sees either contract: MIPROv2 only optimizes
# ``optimize/signatures.py::SynthesizerSignature``, and ``optimize/render.py``
# builds ``synthesizer.compiled.yaml`` from that alone.
SYNTHESIZER_OUTPUT_CONTRACTS: dict[AnswerMode, str] = {
    "short_form": (
        "After your explanation, end the response with exactly one final "
        "line, with\n"
        "nothing else on that line, giving the terse answer alone (a name, "
        "number,\n"
        "date, or short phrase -- not a restated sentence):\n"
        "FINAL ANSWER: <terse answer>\n"
    ),
    "long_form": (
        "Write a thorough, well-structured, evidence-backed report that "
        "directly addresses every part of the question and cites source URLs "
        "inline. Do not append a terse FINAL ANSWER line.\n"
    ),
}

OUTPUT_CONTRACTS: dict[str, str] = {
    "synthesizer": SYNTHESIZER_OUTPUT_CONTRACTS["short_form"],
}


# The Synthesizer's run_python hint. Removed by ``load_prompt(code_exec=
# False)`` when the tool isn't offered (ModelSpec.supports_code_exec=False,
# GRPO rollouts): a prompt naming a tool the agent doesn't have invites calls
# to a non-existent function. Whitespace-insensitive so it also matches the
# YAML-folded compiled variant.
_CODE_EXEC_HINT = re.compile(
    r"Use\s+the\s+run_python\s+tool\s+if\s+a\s+calculation,.*?eyeballed\.\s*",
    re.DOTALL,
)


def without_code_exec_hint(instructions: str) -> str:
    return _CODE_EXEC_HINT.sub("", instructions, count=1)


def with_date(instructions: str, today: str) -> str:
    """Put the date in front of a role's instructions, so "now" and "current"
    are not guessed (a Browser once reported a made-up current date)."""
    return f"Today's date is {today}.\n\n{instructions}"


class PromptTemplate(BaseModel):
    role: str
    version: str
    source: str  # hand_written | dspy_compiled
    instructions: str


def _path_for(role: str, *, compiled: bool) -> Path:
    if not compiled:
        return _TEMPLATES_DIR / f"{role}.yaml"
    override = os.environ.get(COMPILED_PROMPTS_DIR_ENV)
    folder = Path(override).expanduser() if override else _TEMPLATES_DIR
    return folder / f"{role}.compiled.yaml"


def has_compiled_prompt(role: str) -> bool:
    """Whether a DSPy-compiled variant exists for ``role``."""
    return _path_for(role, compiled=True).exists()


def load_prompt(
    role: str,
    *,
    prefer_compiled: bool = False,
    answer_mode: AnswerMode = "short_form",
    code_exec: bool = True,
) -> PromptTemplate:
    """Load a role's prompt, optionally preferring a DSPy-compiled variant.

    For ``role == "synthesizer"``, appends the output contract matching
    ``answer_mode`` (``"short_form"`` -> ``FINAL ANSWER: <terse answer>``;
    ``"long_form"`` -> thorough cited report with no terse line). Other roles
    append any ``OUTPUT_CONTRACTS`` entry unchanged. ``code_exec=False``
    drops the run_python hint (tool not offered); ``True`` leaves the prompt
    byte-identical.
    """
    if role == "synthesizer" and answer_mode not in SYNTHESIZER_OUTPUT_CONTRACTS:
        raise ValueError(
            f"Unknown answer_mode={answer_mode!r}; expected one of "
            f"{sorted(SYNTHESIZER_OUTPUT_CONTRACTS)}"
        )
    if prefer_compiled and _path_for(role, compiled=True).exists():
        path = _path_for(role, compiled=True)
    else:
        path = _path_for(role, compiled=False)
    if not path.exists():
        raise FileNotFoundError(f"No prompt template for role={role!r} at {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    template = PromptTemplate.model_validate(data)
    if not code_exec:
        template = template.model_copy(
            update={"instructions": without_code_exec_hint(template.instructions)}
        )
    contract = (
        SYNTHESIZER_OUTPUT_CONTRACTS[answer_mode]
        if role == "synthesizer"
        else OUTPUT_CONTRACTS.get(role)
    )
    if contract is None:
        return template
    instructions = template.instructions.rstrip("\n") + "\n\n" + contract
    return template.model_copy(update={"instructions": instructions})


def save_compiled_prompt(role: str, instructions: str, *, version: str) -> Path:
    """Write a DSPy-compiled prompt back to the registry (used by Phase 2)."""
    path = _path_for(role, compiled=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    template = PromptTemplate(
        role=role, version=version, source="dspy_compiled", instructions=instructions
    )
    path.write_text(
        yaml.safe_dump(template.model_dump(), sort_keys=False), encoding="utf-8"
    )
    return path
