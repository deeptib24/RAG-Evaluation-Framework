"""Experiment runner for evaluating the RAG pipeline.

This module coordinates document processing, vector storage, and question-
answer evaluation while capturing retrieval and generation timings.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Literal, Sequence
from uuid import uuid4

from services.chunking_strategies import create_chunking_strategy
from services.document_processor import DocumentProcessor
from services.rag_service import RAGService
from services.vector_store import VectorStore, VectorStoreConfig
from evaluations.evaluation_models import (
    EvaluationDataset,
    EvaluationResult,
	EvaluationSample,
)
from evaluations.retrieval_metrics_evaluator import RetrievalMetricsEvaluator
logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

ChunkingStrategyName = Literal["fixed", "recursive", "semantic"]
SUPPORTED_CHUNKING_STRATEGIES = frozenset({"fixed", "recursive", "semantic"})


@dataclass
class ExperimentResult:
    """Internal experiment result with timing information."""

    question: str
    answer: str

    sources: list[dict[str, Any]]
    retrieved_context: list[dict[str, Any]]

    retrieval_time: float
    generation_time: float
    total_time: float

@dataclass(frozen=True)
class ExperimentConfig:
	"""Configuration for a single experiment run."""

	experiment_name: str
	chunk_size: int
	chunk_overlap: int
	top_k: int
	embedding_model: str
	retriever_type: str
	chunking_strategy: ChunkingStrategyName = "recursive"

	def __post_init__(self) -> None:
		if self.chunking_strategy not in SUPPORTED_CHUNKING_STRATEGIES:
			raise ValueError(
				"chunking_strategy must be one of: fixed, recursive, semantic"
			)


def build_chunking_strategy_matrix(
	chunk_sizes: Sequence[int],
	chunk_overlap: int,
	top_k: int,
	embedding_model: str,
	retriever_type: str,
	strategies: Sequence[ChunkingStrategyName] = (
		"fixed",
		"recursive",
		"semantic",
	),
) -> list[ExperimentConfig]:
	"""Build comparable configurations across chunking strategies."""
	return [
		ExperimentConfig(
			experiment_name=f"{strategy}_{chunk_size}",
			chunk_size=chunk_size,
			chunk_overlap=chunk_overlap,
			top_k=top_k,
			embedding_model=embedding_model,
			retriever_type=retriever_type,
			chunking_strategy=strategy,
		)
		for chunk_size in chunk_sizes
		for strategy in strategies
	]


@dataclass(frozen=True)
class ExperimentRunnerConfig:
	"""Configuration for experiment execution."""

	default_top_k: int = 5


class ExperimentRunner:
	"""Run RAG experiments over a PDF and an evaluation dataset."""

	def __init__(
		self,
		document_processor: DocumentProcessor | None = None,
		vector_store: VectorStore | None = None,
		rag_service: RAGService | None = None,
		config: ExperimentRunnerConfig | None = None,
	) -> None:
		self._document_processor = document_processor or DocumentProcessor()
		self._vector_store = vector_store or VectorStore()
		self._rag_service = rag_service or RAGService(vector_store=self._vector_store)
		self._retrieval_metrics_evaluator = RetrievalMetricsEvaluator()
		self._config = config or ExperimentRunnerConfig()
	def _validate_evaluation_dataset(
		self,
		evaluation_dataset,
		allow_empty_expected_answer: bool = False,
	) -> None:
		if evaluation_dataset is None:
			raise ValueError("evaluation_dataset cannot be None")

		if not evaluation_dataset.samples:
			raise ValueError("evaluation_dataset must contain at least one sample")

		for sample in evaluation_dataset.samples:
			if not sample.question.strip():
				raise ValueError("Question cannot be empty")

			if (
				not allow_empty_expected_answer
				and not sample.expected_answer.strip()
			):
				raise ValueError("Expected answer cannot be empty")
	def run_experiment(
		self,
		pdf_path: str,
		evaluation_dataset: EvaluationDataset | Sequence[str],
		chunk_size: int,
		chunk_overlap: int,
		top_k: int | None = None,
		chunking_strategy: str = "recursive",
	) -> list[EvaluationResult]:
		"""Run the full evaluation workflow for a document.

		Args:
			pdf_path: Path to the PDF document.
			evaluation_dataset: Evaluation dataset or legacy sequence of questions.
			chunk_size: Chunk size to use for document processing.
			chunk_overlap: Chunk overlap to use for document processing.
			top_k: Number of chunks to retrieve per question.

		Returns:
			A list of result dictionaries with question, answer, sources,
			chunk_size, retrieval_time, and generation_time.

		Raises:
			ValueError: If inputs are invalid.
			RuntimeError: If document processing, indexing, or evaluation fails.
		"""
		legacy_input = not isinstance(evaluation_dataset, EvaluationDataset)
		normalized_dataset = evaluation_dataset
		resolved_top_k = top_k if top_k is not None else self._config.default_top_k
		self._validate_inputs(pdf_path, normalized_dataset, chunk_size, chunk_overlap, resolved_top_k)
		experiment_config = ExperimentConfig(
			experiment_name="default",
			chunk_size=chunk_size,
			chunk_overlap=chunk_overlap,
			top_k=resolved_top_k,
			embedding_model=getattr(getattr(self._vector_store, "_config", None), "embedding_model_name", "unknown"),
			retriever_type="vector_store",
			chunking_strategy=chunking_strategy,
		)
		return self._run_single_experiment(pdf_path, normalized_dataset, experiment_config)
		resolved_top_k = top_k if top_k is not None else self._config.default_top_k
		self._validate_inputs(pdf_path, evaluation_dataset, chunk_size, chunk_overlap, resolved_top_k)
		experiment_config = ExperimentConfig(
			experiment_name="default",
			chunk_size=chunk_size,
			chunk_overlap=chunk_overlap,
			top_k=resolved_top_k,
			embedding_model=getattr(getattr(self._vector_store, "_config", None), "embedding_model_name", "unknown"),
			retriever_type="vector_store",
		)
		return self._run_single_experiment(pdf_path, evaluation_dataset, experiment_config)

	def run_experiments(
		self,
		pdf_path: str,
		evaluation_dataset: EvaluationDataset | Sequence[str],
		experiment_configs: Sequence[ExperimentConfig],
	) -> dict[str, Any]:
		"""Run multiple experiment configurations against the same document.

		Args:
			pdf_path: Path to the PDF document.
			evaluation_dataset: Evaluation dataset or legacy sequence of questions.
			experiment_configs: One or more experiment configurations.

		Returns:
			A dictionary containing per-experiment results and summaries.
		"""
		legacy_input = not isinstance(evaluation_dataset, EvaluationDataset)
		normalized_dataset = evaluation_dataset

		if not experiment_configs:
			raise ValueError("experiment_configs must contain at least one configuration")

		self._validate_evaluation_dataset(normalized_dataset, allow_empty_expected_answer=legacy_input)
		if not pdf_path or not pdf_path.strip():
			raise ValueError("pdf_path must be a non-empty string")
		if not Path(pdf_path).exists():
			raise FileNotFoundError(f"PDF file not found: {pdf_path}")

		all_results: list[dict[str, Any]] = []
		summaries: list[dict[str, Any]] = []
		experiment_runs: list[dict[str, Any]] = []

		for experiment_config in experiment_configs:
			self._validate_experiment_config(experiment_config)
			logger.info("Running experiment '%s'", experiment_config.experiment_name)
			experiment_id, timestamp = self._create_experiment_metadata()
			experiment_results = self._run_single_experiment(
				pdf_path,
				normalized_dataset,
				experiment_config,
				experiment_id=experiment_id,
				timestamp=timestamp,
			)
			all_results.extend(
				self._build_experiment_run_record(
					experiment_config=experiment_config,
					experiment_id=experiment_id,
					timestamp=timestamp,
					experiment_results=experiment_results,
				)
			)
			summary = self._build_summary(experiment_config, experiment_results)
			summaries.append(summary)
			experiment_runs.append(
				self._build_experiment_run_record(
					experiment_config=experiment_config,
					experiment_id=experiment_id,
					timestamp=timestamp,
					evaluation_dataset=normalized_dataset,
					experiment_results=experiment_results,
					summary=summary,
				)
			)

		saved_file_path = self.save_results(
			{
				"experiment_runs": experiment_runs,
				"experiments": all_results,
				"summaries": summaries,
			}
		)

		return {
			"saved_file_path": saved_file_path,
			"experiment_runs": experiment_runs,
			"experiments": all_results,
			"summaries": summaries,
		}
		if not experiment_configs:
			raise ValueError("experiment_configs must contain at least one configuration")

		self._validate_evaluation_dataset(evaluation_dataset)
		if not pdf_path or not pdf_path.strip():
			raise ValueError("pdf_path must be a non-empty string")
		if not Path(pdf_path).exists():
			raise FileNotFoundError(f"PDF file not found: {pdf_path}")

		all_results: list[dict[str, Any]] = []
		summaries: list[dict[str, Any]] = []
		experiment_runs: list[dict[str, Any]] = []

		for experiment_config in experiment_configs:
			self._validate_experiment_config(experiment_config)
			logger.info("Running experiment '%s'", experiment_config.experiment_name)
			experiment_id, timestamp = self._create_experiment_metadata()
			experiment_results = self._run_single_experiment(
				pdf_path,
					evaluation_dataset,
				experiment_config,
				experiment_id=experiment_id,
				timestamp=timestamp,
			)
			all_results.extend(
					self._build_experiment_run_record(
						experiment_config=experiment_config,
						experiment_id=experiment_id,
						timestamp=timestamp,
						experiment_results=experiment_results,
					)
				)
			summary = self._build_summary(experiment_config, experiment_results)
			summaries.append(summary)
			experiment_runs.append(
				self._build_experiment_run_record(
					experiment_config=experiment_config,
					experiment_id=experiment_id,
					timestamp=timestamp,
					evaluation_dataset=evaluation_dataset,
					experiment_results=experiment_results,
					summary=summary,
				)
			)

		saved_file_path = self.save_results({
			"experiment_runs": experiment_runs,
			"experiments": all_results,
			"summaries": summaries,
		})

		return {
			"saved_file_path": saved_file_path,
			"experiment_runs": experiment_runs,
			"experiments": all_results,
			"summaries": summaries,
		}

	def save_results(self, results: dict[str, Any]) -> str:
		"""Persist experiment results to a timestamped JSON file."""
		results_dir = Path(__file__).resolve().parents[1] / "results"
		timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
		file_path = results_dir / f"experiment_{timestamp}.json"

		try:
			results_dir.mkdir(parents=True, exist_ok=True)
			with file_path.open("w", encoding="utf-8") as handle:
				json.dump(
					results,
					handle,
					indent=4,
					ensure_ascii=False,
					default=_serialize_result_value,
				)
		except (OSError, TypeError, ValueError) as exc:
			logger.exception("Failed to save experiment results to '%s'", file_path)
			raise RuntimeError(f"Failed to save experiment results to '{file_path}'") from exc

		return str(file_path)

	def _run_single_experiment(
		self,
		pdf_path: str,
		evaluation_dataset: EvaluationDataset,
		experiment_config: ExperimentConfig,
		experiment_id: str,
		timestamp: str,
	) -> list[dict[str, Any]]:
		"""Run one experiment configuration and return serializable question results."""
		experiment_id = experiment_id or str(uuid4())
		timestamp = timestamp or datetime.now(timezone.utc).isoformat()

		try:
			logger.info(
				"Starting experiment '%s' for PDF '%s' with %d questions",
				experiment_config.experiment_name,
				pdf_path,
				len(evaluation_dataset.samples),
			)

			text_chunks = self._process_document(
				pdf_path,
				experiment_config.chunk_size,
				experiment_config.chunk_overlap,
				experiment_config.embedding_model,
				experiment_config.chunking_strategy,
			)
			vector_store = self._build_vector_store(experiment_config.embedding_model)
			self._reset_and_store_chunks(vector_store, text_chunks, pdf_path)
			rag_service = RAGService(vector_store=vector_store)

			results: list[dict[str, Any]] = []
			for sample in evaluation_dataset.samples:

				result = self._evaluate_question(
					sample.question,
					experiment_config,
					vector_store,
					rag_service,
				)

				evaluation_result = EvaluationResult(
						question=sample.question,
						expected_answer=sample.expected_answer,
						generated_answer=result.answer,
						retrieved_context=result.retrieved_context,
						sources=result.sources,
						metadata={
							"retrieval_time": result.retrieval_time,
							"generation_time": result.generation_time,
							"total_time": result.total_time,
							"experiment_name": experiment_config.experiment_name,
							"chunk_size": experiment_config.chunk_size,
							"top_k": experiment_config.top_k,
							"embedding_model": experiment_config.embedding_model,
							"retriever_type": experiment_config.retriever_type,
							"chunking_strategy": experiment_config.chunking_strategy,
							"experiment_id": experiment_id,
							"timestamp": timestamp,
						},
					)
				retrieval_metrics = self._retrieval_metrics_evaluator.evaluate(
					retrieved_chunks=result.retrieved_context,
					expected_answer=sample.expected_answer,
					question=sample.question,
					k=experiment_config.top_k,
				)
				evaluation_result.recall_at_k = retrieval_metrics["recall_at_k"]
				evaluation_result.precision_at_k = retrieval_metrics["precision_at_k"]
				evaluation_result.mrr = retrieval_metrics["mrr"]
				results.append(evaluation_result)

			logger.info("Experiment '%s' completed with %d results", experiment_config.experiment_name, len(results))
			return results
		except ValueError:
			raise
		except Exception as exc:
			logger.exception("Experiment runner failed for '%s'", experiment_config.experiment_name)
			raise RuntimeError(f"Failed to run experiment '{experiment_config.experiment_name}'") from exc

	def _validate_questions(self, evaluation_dataset: EvaluationDataset) -> None:
		if not evaluation_dataset.samples:
			raise ValueError("evaluation_dataset.samples must contain at least one question")
		if any(not question or not question.strip() for question in evaluation_dataset.samples):
			raise ValueError("evaluation_dataset.samples must not contain empty questions")

	def _validate_experiment_config(self, experiment_config: ExperimentConfig) -> None:
		if not experiment_config.experiment_name or not experiment_config.experiment_name.strip():
			raise ValueError("experiment_name must be a non-empty string")
		if experiment_config.chunk_size <= 0:
			raise ValueError("chunk_size must be greater than 0")
		if experiment_config.chunk_overlap < 0:
			raise ValueError("chunk_overlap must be greater than or equal to 0")
		if experiment_config.chunk_overlap >= experiment_config.chunk_size:
			raise ValueError("chunk_overlap must be smaller than chunk_size")
		if experiment_config.top_k <= 0:
			raise ValueError("top_k must be greater than 0")
		if not experiment_config.embedding_model or not experiment_config.embedding_model.strip():
			raise ValueError("embedding_model must be a non-empty string")
		if not experiment_config.retriever_type or not experiment_config.retriever_type.strip():
			raise ValueError("retriever_type must be a non-empty string")
		create_chunking_strategy(
			experiment_config.chunking_strategy,
			experiment_config.chunk_size,
			experiment_config.chunk_overlap,
		)

	def _build_vector_store(self, embedding_model: str) -> VectorStore:
		"""Create a vector store configured for the requested embedding model."""
		current_config = getattr(self._vector_store, "_config", None)
		persist_directory = getattr(current_config, "persist_directory", None)
		collection_name = getattr(current_config, "collection_name", "raglab")
		vector_store_config = VectorStoreConfig(
			persist_directory=persist_directory,
			collection_name=collection_name,
			embedding_model_name=embedding_model,
		)
		return VectorStore(config=vector_store_config)

	def _validate_inputs(
		self,
		pdf_path: str,
		evaluation_dataset: EvaluationDataset,
		chunk_size: int,
		chunk_overlap: int,
		top_k: int,
	) -> None:
		if not pdf_path or not pdf_path.strip():
			raise ValueError("pdf_path must be a non-empty string")
		if not Path(pdf_path).exists():
			raise FileNotFoundError(f"PDF file not found: {pdf_path}")
		if not evaluation_dataset.samples:
			raise ValueError("evaluation_dataset.samples must contain at least one question")
		if any(not question or not question.strip() for question in evaluation_dataset.samples):
			raise ValueError("evaluation_dataset.samples must not contain empty questions")
		if chunk_size <= 0:
			raise ValueError("chunk_size must be greater than 0")
		if chunk_overlap < 0:
			raise ValueError("chunk_overlap must be greater than or equal to 0")
		if chunk_overlap >= chunk_size:
			raise ValueError("chunk_overlap must be smaller than chunk_size")
		if top_k <= 0:
			raise ValueError("top_k must be greater than 0")

	def _process_document(
		self,
		pdf_path: str,
		chunk_size: int,
		chunk_overlap: int,
		embedding_model: str,
		chunking_strategy: str = "recursive",
	) -> list[str]:
		"""Extract text and split it into chunks."""
		logger.info("Processing PDF '%s'", pdf_path)
		text = self._document_processor.extract_text(pdf_path)
		chunks = self._document_processor.create_chunks(
			text,
			chunk_size=chunk_size,
			chunk_overlap=chunk_overlap,
			chunking_strategy=chunking_strategy,
		)
		if not chunks:
			raise RuntimeError("No chunks were created from the PDF")
		logger.info("Created %d chunks from '%s'", len(chunks), pdf_path)
		return chunks

	def _reset_and_store_chunks(self, vector_store: VectorStore, chunks: list[str], pdf_path: str) -> None:
		"""Reset the vector store and index the new document chunks."""
		logger.info("Resetting vector store before indexing document chunks")
		vector_store.reset_collection()
		vector_store.add_chunks(chunks, source=pdf_path)
		logger.info("Stored %d chunks for '%s'", len(chunks), pdf_path)

	def _evaluate_question(
		self,
		question: str,
		experiment_config: ExperimentConfig,
		vector_store: VectorStore,
		rag_service: RAGService,
	) -> ExperimentResult:
		"""Run retrieval and answer generation for a single question."""
		clean_question = question.strip()
		logger.info("Evaluating question: %s", clean_question)

		total_start = perf_counter()
		try:
			retrieval_start = perf_counter()
			retrieved_context = vector_store.search(clean_question, top_k=experiment_config.top_k)
			retrieval_time = perf_counter() - retrieval_start

			# Log retrieval completion with number of items and time taken
			try:
				num_retrieved = len(retrieved_context) if retrieved_context is not None else 0
			except Exception:
				num_retrieved = -1
			logger.info(
				"Retrieval completed for question '%s' in experiment '%s' — retrieved %s chunks in %.4f sec",
				clean_question,
				experiment_config.experiment_name,
				num_retrieved,
				retrieval_time,
			)

			generation_start = perf_counter()
			answer_result = rag_service.generate_answer(
				clean_question,
				retrieved_context=retrieved_context,
				top_k=experiment_config.top_k,
			)
			generation_time = perf_counter() - generation_start
			# Log generation completion
			logger.info(
				"Generation completed for question '%s' in experiment '%s' in %.4f sec",
				clean_question,
				experiment_config.experiment_name,
				generation_time,
			)
		except Exception:
			# Ensure exception is logged with context and stack trace, then re-raise
			logger.exception(
				"Exception during evaluation of question '%s' in experiment '%s'",
				clean_question,
				experiment_config.experiment_name,
			)
			raise

		total_time = perf_counter() - total_start

		return ExperimentResult(
			question=clean_question,
			answer=answer_result.get("answer", ""),
			sources=answer_result.get("sources", []),
			retrieved_context=retrieved_context,
			retrieval_time=retrieval_time,
			generation_time=generation_time,
			total_time=total_time,
		)

	def _build_summary(
		self,
		experiment_config: ExperimentConfig,
		experiment_results: list[dict[str, Any]],
	) -> dict[str, Any]:
		"""Build aggregate statistics for an experiment."""
		total_questions = len(experiment_results)
		average_retrieval_time = (
				sum(
					result.metadata.get("retrieval_time", 0.0)
					for result in experiment_results
				)
				/ total_questions
				if total_questions
				else 0.0
			)
		average_generation_time = (
				sum(
					result.metadata.get("generation_time", 0.0)
					for result in experiment_results
				)
				/ total_questions
				if total_questions
				else 0.0
			)
		average_recall_at_k = (
			sum(result.recall_at_k or 0.0 for result in experiment_results)
			/ total_questions
			if total_questions
			else 0.0
		)
		average_precision_at_k = (
			sum(result.precision_at_k or 0.0 for result in experiment_results)
			/ total_questions
			if total_questions
			else 0.0
		)
		mean_reciprocal_rank = (
			sum(result.mrr or 0.0 for result in experiment_results)
			/ total_questions
			if total_questions
			else 0.0
		)
		return {
			"experiment_name": experiment_config.experiment_name,
			"chunk_size": experiment_config.chunk_size,
			"chunk_overlap": experiment_config.chunk_overlap,
			"top_k": experiment_config.top_k,
			"embedding_model": experiment_config.embedding_model,
			"retriever_type": experiment_config.retriever_type,
			"chunking_strategy": experiment_config.chunking_strategy,
			"average_retrieval_time": average_retrieval_time,
			"average_generation_time": average_generation_time,
			"average_recall_at_k": average_recall_at_k,
			"average_precision_at_k": average_precision_at_k,
			"mean_reciprocal_rank": mean_reciprocal_rank,
			"total_questions_processed": total_questions,
		}

	def _build_experiment_run_record(
		self,
		experiment_config: ExperimentConfig,
		experiment_id: str,
		timestamp: str,
		questions: Sequence[str],
		experiment_results: list[dict[str, Any]],
		summary: dict[str, Any],
	) -> dict[str, Any]:
		"""Build a JSON-serializable record for one experiment configuration."""
		return {
			"experiment_id": experiment_id,
			"timestamp": timestamp,
			"experiment_configuration": asdict(experiment_config),
			"questions": list(questions),
			"generated_answers": [result["answer"] for result in experiment_results],
			"retrieved_context": [result["retrieved_context"] for result in experiment_results],
			"sources": [result["sources"] for result in experiment_results],
			"timings": [
				{
					"question": result["question"],
					"retrieval_time": result["retrieval_time"],
					"generation_time": result["generation_time"],
					"total_time": result["total_time"],
				}
				for result in experiment_results
			],
			"summary": summary,
		}

	def _create_experiment_metadata(self) -> tuple[str, str]:
		"""Create identifiers shared by one experiment run and its results."""
		experiment_id = str(uuid4())
		timestamp = datetime.now(timezone.utc).isoformat()
		return experiment_id, timestamp


def _serialize_result_value(value: Any) -> Any:
	"""Convert dataclass result objects into JSON-compatible dictionaries."""
	if is_dataclass(value) and not isinstance(value, type):
		return asdict(value)
	raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
