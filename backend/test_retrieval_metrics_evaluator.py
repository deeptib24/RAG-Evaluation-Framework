import numpy as np
import pytest

from evaluations.evaluation_models import EvaluationResult
from evaluations.retrieval_metrics_evaluator import RetrievalMetricsEvaluator
from experiments.experiment_runner import ExperimentConfig, ExperimentRunner


class FakeEmbeddingModel:
	def __init__(self, embeddings: list[list[float]]) -> None:
		self._embeddings = embeddings

	def encode(
		self,
		texts: list[str],
		normalize_embeddings: bool,
	) -> np.ndarray:
		assert normalize_embeddings is True
		assert len(texts) == len(self._embeddings)
		return np.asarray(self._embeddings, dtype=float)


def test_retrieval_metrics_use_relevant_ranks() -> None:
	evaluator = RetrievalMetricsEvaluator(
		similarity_threshold=0.8,
		embedding_model=FakeEmbeddingModel(
			[
				[1.0, 0.0],
				[0.0, 1.0],
				[0.9, 0.1],
				[1.0, 0.0],
			]
		),
	)

	metrics = evaluator.evaluate(
		retrieved_chunks=[
			{"chunk": "irrelevant"},
			{"chunk": "expected relevant second"},
			{"chunk": "expected relevant third"},
		],
		expected_answer="expected",
		question="question",
		k=3,
	)

	assert metrics["recall_at_k"] == 1.0
	assert metrics["precision_at_k"] == pytest.approx(2 / 3)
	assert metrics["mrr"] == 0.5


def test_retrieval_metrics_return_zero_without_relevant_chunks() -> None:
	evaluator = RetrievalMetricsEvaluator(
		similarity_threshold=0.8,
		embedding_model=FakeEmbeddingModel(
			[[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
		),
	)

	assert evaluator.evaluate(
		retrieved_chunks=["first", "second"],
		expected_answer="expected",
		question="question",
	) == {
		"recall_at_k": 0.0,
		"precision_at_k": 0.0,
		"mrr": 0.0,
	}


def test_retrieval_metrics_respect_k() -> None:
	evaluator = RetrievalMetricsEvaluator(
		similarity_threshold=0.8,
		embedding_model=FakeEmbeddingModel(
			[[1.0, 0.0], [0.0, 1.0]]
		),
	)

	metrics = evaluator.evaluate(
		retrieved_chunks=["first", "relevant outside k"],
		expected_answer="expected",
		question="question",
		k=1,
	)

	assert metrics["recall_at_k"] == 0.0


def test_retrieval_metrics_detect_clear_lexical_evidence() -> None:
	evaluator = RetrievalMetricsEvaluator(
		similarity_threshold=0.8,
		lexical_overlap_threshold=0.4,
		embedding_model=FakeEmbeddingModel(
			[[1.0, 0.0], [0.0, 1.0]]
		),
	)

	metrics = evaluator.evaluate(
		retrieved_chunks=[
			"Monsoon months have low solar energy production because of "
			"cloud cover, rainfall and reduced daylight hours."
		],
		expected_answer=(
			"Cloud cover reduces incoming solar radiation and decreases "
			"solar power output."
		),
		question="How does cloud cover impact solar output?",
	)

	assert metrics == {
		"recall_at_k": pytest.approx(4 / 9),
		"precision_at_k": 1.0,
		"mrr": 1.0,
	}


def test_question_keyword_alone_does_not_make_chunk_relevant() -> None:
	evaluator = RetrievalMetricsEvaluator(
		similarity_threshold=0.8,
		lexical_overlap_threshold=0.4,
		embedding_model=FakeEmbeddingModel(
			[[1.0, 0.0], [0.0, 1.0]]
		),
	)

	metrics = evaluator.evaluate(
		retrieved_chunks=["The research was conducted in Jaipur."],
		expected_answer=(
			"Jaipur has strong solar potential and varying weather conditions "
			"suitable for analysis."
		),
		question="Why is Jaipur used in this study?",
	)

	assert metrics == {
		"recall_at_k": 0.1,
		"precision_at_k": 0.0,
		"mrr": 0.0,
	}


def test_recall_at_k_measures_answer_evidence_coverage() -> None:
	evaluator = RetrievalMetricsEvaluator(
		similarity_threshold=0.8,
		embedding_model=FakeEmbeddingModel(
			[[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
		),
	)

	metrics = evaluator.evaluate(
		retrieved_chunks=[
			"Cloud cover reduces solar output.",
			"Incoming radiation changes.",
		],
		expected_answer=(
			"Cloud cover reduces incoming solar radiation and decreases "
			"solar power output."
		),
		question="How does cloud cover impact solar output?",
	)

	assert metrics["recall_at_k"] == pytest.approx(7 / 9)


def test_experiment_summary_aggregates_retrieval_metrics() -> None:
	runner = ExperimentRunner.__new__(ExperimentRunner)
	config = ExperimentConfig(
		experiment_name="metrics",
		chunk_size=500,
		chunk_overlap=100,
		top_k=5,
		embedding_model="all-MiniLM-L6-v2",
		retriever_type="similarity",
	)
	results = [
		EvaluationResult(
			question="q1",
			expected_answer="a1",
			generated_answer="g1",
			retrieved_context=[],
			sources=[],
			recall_at_k=1.0,
			precision_at_k=0.4,
			mrr=1.0,
			metadata={"retrieval_time": 1.0, "generation_time": 2.0},
		),
		EvaluationResult(
			question="q2",
			expected_answer="a2",
			generated_answer="g2",
			retrieved_context=[],
			sources=[],
			recall_at_k=0.0,
			precision_at_k=0.2,
			mrr=0.5,
			metadata={"retrieval_time": 3.0, "generation_time": 4.0},
		),
	]

	summary = runner._build_summary(config, results)

	assert summary["average_recall_at_k"] == 0.5
	assert summary["average_precision_at_k"] == pytest.approx(0.3)
	assert summary["mean_reciprocal_rank"] == 0.75
