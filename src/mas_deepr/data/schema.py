"""Unified question record shared by every benchmark loader and train-pool builder."""

from typing import Any

from pydantic import BaseModel, Field

from mas_deepr.prompts.registry import AnswerMode


class RubricCriterion(BaseModel):
    criterion: str
    weight: float
    axis: str


class Question(BaseModel):
    """One evaluation or training item, normalized across sources.

    ``answer`` is set for sources with a single verifiable ground truth
    (FRAMES, BrowseComp, MuSiQue, HotpotQA). ``rubrics`` is set instead for
    ResearchRubrics' open-ended, rubric-graded prompts.
    """

    question_id: str
    source: str  # frames | browsecomp | research_rubrics | musique | hotpotqa
    split: str  # train | val | test
    prompt: str
    answer: str | None = None
    answer_aliases: list[str] = Field(default_factory=list)
    rubrics: list[RubricCriterion] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def answer_mode(self) -> AnswerMode:
        """``"long_form"`` for rubric-graded questions (ResearchQA,
        HealthBench, ResearchRubrics, DR-Tulu paper rubrics); ``"short_form"``
        for single-answer questions (FRAMES, BrowseComp, MuSiQue, HotpotQA)."""
        return "long_form" if self.rubrics is not None else "short_form"
