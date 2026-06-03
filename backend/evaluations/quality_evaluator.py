from __future__ import annotations

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from rouge_score import rouge_scorer

from evaluations.evaluation_models import EvaluationResult


class QualityEvaluator:
    """
    Evaluate answer quality and retrieval quality
    without using external LLM APIs.
    """

    def __init__(self) -> None:

        self._embedding_model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

        self._rouge_scorer = rouge_scorer.RougeScorer(
            ["rougeL"],
            use_stemmer=True,
        )

    def compute_cosine_similarity(
        self,
        expected_answer: str,
        generated_answer: str,
    ) -> float:
        """
        Semantic similarity between expected and generated answer.
        """

        expected_embedding = self._embedding_model.encode(
            expected_answer,
            normalize_embeddings=True,
        )

        generated_embedding = self._embedding_model.encode(
            generated_answer,
            normalize_embeddings=True,
        )

        similarity = cosine_similarity(
            [expected_embedding],
            [generated_embedding],
        )[0][0]

        return float(similarity)

    def compute_rouge_l(
        self,
        expected_answer: str,
        generated_answer: str,
    ) -> float:
        """
        Lexical overlap between expected and generated answer.
        """

        score = self._rouge_scorer.score(
            expected_answer,
            generated_answer,
        )

        return float(score["rougeL"].fmeasure)

    def compute_context_precision(
        self,
        expected_answer: str,
        retrieved_context: list[dict],
    ) -> float:

        if not retrieved_context:
            return 0.0

        expected_embedding = self._embedding_model.encode(
            expected_answer,
            normalize_embeddings=True,
        )

        relevant_chunks = 0
        print("\nFIRST CHUNK STRUCTURE:")
        print(retrieved_context[0])
        for chunk in retrieved_context:

            chunk_text = chunk.get("chunk", "")

            chunk_embedding = self._embedding_model.encode(
                chunk_text,
                normalize_embeddings=True,
            )

            similarity = cosine_similarity(
                [expected_embedding],
                [chunk_embedding],
            )[0][0]

            print("\nSIMILARITY:", similarity)
            print("CHUNK:", chunk_text[:200])

            if similarity >= 0.60:
                relevant_chunks += 1

        return relevant_chunks / len(retrieved_context)

    def compute_context_recall(
        self,
        expected_answer: str,
        retrieved_context: list[dict],
    ) -> float:

        if not retrieved_context:
            return 0.0

        context_text = " ".join(
            str(chunk)
            for chunk in retrieved_context
        )

        expected_embedding = self._embedding_model.encode(
            expected_answer,
            normalize_embeddings=True,
        )

        context_embedding = self._embedding_model.encode(
            context_text,
            normalize_embeddings=True,
        )

        similarity = cosine_similarity(
            [expected_embedding],
            [context_embedding],
        )[0][0]

        return float(similarity)
    def evaluate_result(
        self,
        result: EvaluationResult,
    ) -> dict:
        """
        Evaluate a single result.
        """

        cosine_score = self.compute_cosine_similarity(
            result.expected_answer,
            result.generated_answer,
        )

        rouge_score = self.compute_rouge_l(
            result.expected_answer,
            result.generated_answer,
        )

        context_precision = (
            self.compute_context_precision(
                result.expected_answer,
                result.retrieved_context,
            )
        )

        context_recall = (
            self.compute_context_recall(
                result.expected_answer,
                result.retrieved_context,
            )
        )

        return {
            "cosine_similarity": cosine_score,
            "rouge_l": rouge_score,
            "context_precision": context_precision,
            "context_recall": context_recall,
        }

    def evaluate_results(
        self,
        results: list[EvaluationResult],
    ) -> dict:

        if not results:
            return {}

        scores = []

        for result in results:

            score = self.evaluate_result(result)

            result.cosine_similarity = score["cosine_similarity"]
            result.rouge_l = score["rouge_l"]
            result.context_precision = score["context_precision"]
            result.context_recall = score["context_recall"]

            scores.append(score)

        return {
            "average_cosine_similarity":
                sum(
                    score["cosine_similarity"]
                    for score in scores
                ) / len(scores),

            "average_rouge_l":
                sum(
                    score["rouge_l"]
                    for score in scores
                ) / len(scores),

            "average_context_precision":
                sum(
                    score["context_precision"]
                    for score in scores
                ) / len(scores),

            "average_context_recall":
                sum(
                    score["context_recall"]
                    for score in scores
                ) / len(scores),
        }