from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from evaluations.evaluation_models import (
    EvaluationDataset,
    EvaluationResult,
)
from evaluations.quality_evaluator import QualityEvaluator
from evaluations.retrieval_metrics_evaluator import RetrievalMetricsEvaluator
from evaluations.evaluation_models import EvaluationResult
from services.document_processor import DocumentProcessor
from services.vector_store import VectorStore
from services.rag_service import RAGService

from experiments.experiment_runner import ExperimentConfig


class ExperimentRunner:
    """
    Clean experiment runner for evaluating RAG configurations.
    """

    def __init__(self) -> None:
        self.document_processor = DocumentProcessor()
        self._quality_evaluator = QualityEvaluator()
        self._retrieval_metrics_evaluator = RetrievalMetricsEvaluator()
    def _evaluate_experiment_results(
        self,
        experiment_results: list[EvaluationResult],
    ) -> dict:

    

        return self._quality_evaluator.evaluate_results(
            experiment_results
        )
    def run_experiments(
        self,
        pdf_path: str,
        evaluation_dataset: EvaluationDataset,
        experiment_configs: list[ExperimentConfig],
    ) -> dict:
        """
        Run multiple experiment configurations.
        """

        all_results = []
        summaries = []

        for config in experiment_configs:

            experiment_results = self._run_single_experiment(
                pdf_path=pdf_path,
                evaluation_dataset=evaluation_dataset,
                config=config,
            )
            evaluation_metrics = self._evaluate_experiment_results(
                experiment_results
            )
            summary = self._build_summary(
                config=config,
                results=experiment_results,
            )
            summary.update(
                evaluation_metrics
            )
            summary["overall_score"] = (
                0.35 * summary.get("average_cosine_similarity", 0)
                + 0.35 * summary.get("average_context_recall", 0)
                + 0.20 * summary.get("average_context_precision", 0)
                + 0.10 * (
                    1 / max(summary.get("average_generation_time", 1), 0.001)
                )
            )
            summaries.append(summary)
            
            all_results.append(
                {
                    "config": asdict(config),
                    "results": [asdict(r) for r in experiment_results],
                    "summary": summary,
                }
            )

        output = {
            "experiments": all_results,
            "summaries": summaries,
        }

        self._save_results(output)

        return output

    def _run_single_experiment(
        self,
        pdf_path: str,
        evaluation_dataset: EvaluationDataset,
        config: ExperimentConfig,
    ) -> list[EvaluationResult]:

        chunks = self.document_processor.process_document(
            pdf_path=pdf_path,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            chunking_strategy=config.chunking_strategy,
        )

        vector_store = VectorStore()

        vector_store.reset_collection()

        vector_store.add_chunks(
            chunks,
            source=pdf_path,
        )

        rag = RAGService(vector_store=vector_store)

        results: list[EvaluationResult] = []

        for sample in evaluation_dataset.samples:

            retrieval_start = time.perf_counter()

            retrieved_context = vector_store.search(
                sample.question,
                top_k=config.top_k,
            )

            retrieval_time = (
                time.perf_counter() - retrieval_start
            )

            generation_start = time.perf_counter()

            response = rag.generate_answer(
                sample.question,
                retrieved_context=retrieved_context,
                top_k=config.top_k,
            )

            generation_time = (
                time.perf_counter() - generation_start
            )

            total_time = (
                retrieval_time + generation_time
            )

            evaluation_result = EvaluationResult(
                    question=sample.question,
                    expected_answer=sample.expected_answer,
                    generated_answer=response["answer"],
                    retrieved_context=retrieved_context,
                    sources=response["sources"],
                    metadata={
                        "retrieval_time": retrieval_time,
                        "generation_time": generation_time,
                        "total_time": total_time,
                        "chunk_size": config.chunk_size,
                        "chunk_overlap": config.chunk_overlap,
                        "top_k": config.top_k,
                        "embedding_model": config.embedding_model,
                        "retriever_type": config.retriever_type,
                        "chunking_strategy": config.chunking_strategy,
                    },
                )
            retrieval_metrics = self._retrieval_metrics_evaluator.evaluate(
                retrieved_chunks=retrieved_context,
                expected_answer=sample.expected_answer,
                question=sample.question,
                k=config.top_k,
            )
            evaluation_result.recall_at_k = retrieval_metrics["recall_at_k"]
            evaluation_result.precision_at_k = retrieval_metrics["precision_at_k"]
            evaluation_result.mrr = retrieval_metrics["mrr"]
            results.append(evaluation_result)

        return results

    def _build_summary(
        self,
        config: ExperimentConfig,
        results: list[EvaluationResult],
    ) -> dict:

        count = len(results)

        avg_retrieval = (
            sum(
                r.metadata["retrieval_time"]
                for r in results
            )
            / count
            if count
            else 0
        )

        avg_generation = (
            sum(
                r.metadata["generation_time"]
                for r in results
            )
            / count
            if count
            else 0
        )
        average_recall_at_k = (
            sum(result.recall_at_k or 0.0 for result in results) / count
            if count
            else 0.0
        )
        average_precision_at_k = (
            sum(result.precision_at_k or 0.0 for result in results) / count
            if count
            else 0.0
        )
        mean_reciprocal_rank = (
            sum(result.mrr or 0.0 for result in results) / count
            if count
            else 0.0
        )
    
        return {
            "experiment_name": config.experiment_name,
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "chunking_strategy": config.chunking_strategy,
            "average_retrieval_time": avg_retrieval,
            "average_generation_time": avg_generation,
            "average_recall_at_k": average_recall_at_k,
            "average_precision_at_k": average_precision_at_k,
            "mean_reciprocal_rank": mean_reciprocal_rank,
            "total_questions_processed": count,
        }

    def _save_results(
        self,
        results: dict,
    ) -> None:

        results_dir = Path("results")

        results_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_file = (
            results_dir
            / f"experiment_{int(time.time())}.json"
        )

        with open(
            output_file,
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                results,
                f,
                indent=4,
                ensure_ascii=False,
            )

        print(
            f"\nResults saved to: {output_file}"
        )
