from __future__ import annotations

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)


class RagasEvaluator:
    """Evaluate RAG outputs using RAGAS."""

    def evaluate_results(
        self,
        experiment_results: list[dict],
    ) -> dict:
        """
        Evaluate experiment results with RAGAS.
        """

        dataset_dict = {
            "question": [],
            "answer": [],
            "contexts": [],
            "ground_truth": [],
        }

        for result in experiment_results:

            contexts = []

            for chunk in result["retrieved_context"]:

                if isinstance(chunk, dict):

                    text = (
                        chunk.get("document")
                        or chunk.get("text")
                        or chunk.get("content")
                        or str(chunk)
                    )

                    contexts.append(text)

                else:
                    contexts.append(str(chunk))

            dataset_dict["question"].append(
                result["question"]
            )

            dataset_dict["answer"].append(
                result["generated_answer"]
            )

            dataset_dict["contexts"].append(
                contexts
            )

            dataset_dict["ground_truth"].append(
                result["expected_answer"]
            )

        ragas_dataset = Dataset.from_dict(
            dataset_dict
        )

        scores = evaluate(
            ragas_dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
            ],
        )

        return scores.to_pandas().mean().to_dict()