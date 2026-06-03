from __future__ import annotations

import logging
from typing import Any

from evaluations.evaluation_models import (
    EvaluationDataset,
    EvaluationSample,
)
from experiments.experiment_runner_v2 import (
    ExperimentRunner,
)
from experiments.experiment_runner import (
    ExperimentConfig,
)
from evaluations.dataset_solar import SOLAR_DATASET

dataset = SOLAR_DATASET
logger = logging.getLogger(__name__)


def _print_summary(summary: dict[str, Any]) -> None:
	"""Print a single experiment summary in a readable format."""
	print(f"Experiment Name: {summary.get('experiment_name', '')}")
	print(f"Chunk Size: {summary.get('chunk_size', '')}")
	print(f"Chunk Overlap: {summary.get('chunk_overlap', '')}")
	print(f"Average Retrieval Time: {summary.get('average_retrieval_time', 0.0):.4f}s")
	print(f"Average Generation Time: {summary.get('average_generation_time', 0.0):.4f}s")
	print(f"Total Questions Processed: {summary.get('total_questions_processed', 0)}")
	print(
		f"Average Cosine Similarity: "
		f"{summary.get('average_cosine_similarity', 0):.4f}"
	)

	print(
		f"Average ROUGE-L: "
		f"{summary.get('average_rouge_l', 0):.4f}"
	)

	print(
		f"Average Context Precision: "
		f"{summary.get('average_context_precision', 0):.4f}"
	)

	print(
		f"Average Context Recall: "
		f"{summary.get('average_context_recall', 0):.4f}"
	)
	print()


def select_best_experiment(
    summaries: list[dict],
):

    if not summaries:
        return None

    return max(
        summaries,
        key=lambda summary: summary.get(
            "overall_score",
            0,
        ),
    )

def main() -> None:
	"""Run experiment configurations against the sample PDF and print summaries."""
	logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")

	questions: list[str] = [
		"What factors affect solar power generation?",
	]

	configs: list[ExperimentConfig] = [
		ExperimentConfig(
			experiment_name="chunk_200",
			chunk_size=200,
			chunk_overlap=50,
			top_k=5,
			embedding_model="all-MiniLM-L6-v2",
			retriever_type="similarity",
		),
		ExperimentConfig(
			experiment_name="chunk_500",
			chunk_size=500,
			chunk_overlap=100,
			top_k=5,
			embedding_model="all-MiniLM-L6-v2",
			retriever_type="similarity",
		),
		# ExperimentConfig(
		# 	experiment_name="chunk_1000",
		# 	chunk_size=1000,
		# 	chunk_overlap=200,
		# 	top_k=5,
		# 	embedding_model="all-MiniLM-L6-v2",
		# 	retriever_type="similarity",
		# ),
		# ExperimentConfig(
		# 	experiment_name="topk_3",
		# 	chunk_size=500,
		# 	chunk_overlap=100,
		# 	top_k=3,
		# 	embedding_model="all-MiniLM-L6-v2",
		# 	retriever_type="similarity",
		# ),

		# ExperimentConfig(
		# 	experiment_name="topk_5",
		# 	chunk_size=500,
		# 	chunk_overlap=100,
		# 	top_k=5,
		# 	embedding_model="all-MiniLM-L6-v2",
		# 	retriever_type="similarity",
		# ),

		# ExperimentConfig(
		# 	experiment_name="topk_10",
		# 	chunk_size=500,
		# 	chunk_overlap=100,
		# 	top_k=10,
		# 	embedding_model="all-MiniLM-L6-v2",
		# 	retriever_type="similarity",
		# ),
	]

	try:
		runner = ExperimentRunner()
		results = runner.run_experiments(
			pdf_path="uploads/sample.pdf",
			evaluation_dataset=dataset,
			experiment_configs=configs,
		)

		summaries = results.get("summaries", [])
		print("Experiment Summaries")
		print("====================")
		for summary in summaries:
			_print_summary(summary)

		best_experiment = select_best_experiment(summaries)
		if best_experiment:
			print("Best Performing Experiment")
			print("==========================")
			print(f"Experiment Name: {best_experiment.get('experiment_name', '')}")
			print(
				f"Overall Score: "
				f"{best_experiment.get('overall_score', 0):.4f}"
			)

			print(
				f"Cosine Similarity: "
				f"{best_experiment.get('average_cosine_similarity', 0):.4f}"
			)

			print(
				f"Context Recall: "
				f"{best_experiment.get('average_context_recall', 0):.4f}"
			)
		else:
			print("No experiment summaries were produced.")
	except Exception as exc:
		logger.exception("Experiment test failed")
		print(f"Error running experiments: {exc}")


if __name__ == "__main__":
	main()
