"""Shared data models for evaluation workflows."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class EvaluationSample:
    """Single evaluation question-answer pair."""

    question: str
    expected_answer: str


@dataclass(frozen=True)
class EvaluationDataset:
    """Collection of evaluation samples."""

    name: str
    samples: list[EvaluationSample]


@dataclass
class EvaluationResult:
    """Evaluation output for one question."""

    question: str
    expected_answer: str
    generated_answer: str

    retrieved_context: list[dict[str, Any]]
    sources: list[dict[str, Any]]

    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_precision: float | None = None
    context_recall: float | None = None
    cosine_similarity: float | None = None
    rouge_l: float | None = None
    recall_at_k: float | None = None
    precision_at_k: float | None = None
    mrr: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
