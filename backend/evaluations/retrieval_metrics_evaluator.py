"""Reusable retrieval ranking metrics for RAG experiments."""

from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


class RetrievalMetricsEvaluator:
	"""Compute answer-evidence Recall@K, Precision@K, and MRR."""

	def __init__(
		self,
		similarity_threshold: float = 0.6,
		lexical_overlap_threshold: float = 0.4,
		model_name: str = "all-MiniLM-L6-v2",
		embedding_model: Any | None = None,
	) -> None:
		if not -1.0 <= similarity_threshold <= 1.0:
			raise ValueError("similarity_threshold must be between -1 and 1")
		if not 0.0 <= lexical_overlap_threshold <= 1.0:
			raise ValueError("lexical_overlap_threshold must be between 0 and 1")
		if not model_name or not model_name.strip():
			raise ValueError("model_name must be a non-empty string")

		self._similarity_threshold = similarity_threshold
		self._lexical_overlap_threshold = lexical_overlap_threshold
		self._model_name = model_name
		self._embedding_model = embedding_model

	def evaluate(
		self,
		retrieved_chunks: list[Any],
		expected_answer: str,
		question: str,
		k: int | None = None,
	) -> dict[str, float]:
		"""Evaluate the first K retrieved chunks against the answer target."""
		if not expected_answer or not expected_answer.strip():
			raise ValueError("expected_answer must be a non-empty string")
		if not question or not question.strip():
			raise ValueError("question must be a non-empty string")
		if k is not None and k <= 0:
			raise ValueError("k must be greater than 0")

		chunk_texts = [
			self._chunk_text(chunk)
			for chunk in retrieved_chunks[:k]
		]
		chunk_texts = [text for text in chunk_texts if text]
		if not chunk_texts:
			return {"recall_at_k": 0.0, "precision_at_k": 0.0, "mrr": 0.0}

		embeddings = np.asarray(
			self._get_embedding_model().encode(
				[expected_answer.strip(), *chunk_texts],
				normalize_embeddings=True,
			),
			dtype=float,
		)
		if embeddings.ndim != 2 or embeddings.shape[0] != len(chunk_texts) + 1:
			raise ValueError("Embedding model returned an unexpected shape")

		answer_embedding = embeddings[0]
		semantic_scores = [
			self._cosine_similarity(answer_embedding, chunk_embedding)
			for chunk_embedding in embeddings[1:]
		]
		lexical_scores = [
			self._lexical_overlap(expected_answer, chunk_text)
			for chunk_text in chunk_texts
		]
		relevant_ranks = [
			rank
			for rank, (semantic_score, lexical_score) in enumerate(
				zip(semantic_scores, lexical_scores),
				start=1,
			)
			if (
				semantic_score >= self._similarity_threshold
				or lexical_score >= self._lexical_overlap_threshold
			)
		]
		relevant_count = len(relevant_ranks)
		answer_tokens = self._content_tokens(expected_answer)
		retrieved_tokens = set().union(
			*(self._content_tokens(chunk_text) for chunk_text in chunk_texts)
		)
		answer_coverage = (
			len(answer_tokens & retrieved_tokens) / len(answer_tokens)
			if answer_tokens
			else 0.0
		)
		metrics = {
			"recall_at_k": answer_coverage,
			"precision_at_k": relevant_count / len(chunk_texts),
			"mrr": 1.0 / relevant_ranks[0] if relevant_ranks else 0.0,
		}
		logger.info(
			"Retrieval metrics at K=%d: recall=%.3f precision=%.3f mrr=%.3f",
			len(chunk_texts),
			metrics["recall_at_k"],
			metrics["precision_at_k"],
			metrics["mrr"],
		)
		return metrics

	@classmethod
	def _lexical_overlap(
		cls,
		expected_answer: str,
		chunk_text: str,
	) -> float:
		chunk_tokens = cls._content_tokens(chunk_text)
		answer_tokens = cls._content_tokens(expected_answer)
		return (
			len(answer_tokens & chunk_tokens) / len(answer_tokens)
			if answer_tokens
			else 0.0
		)

	@staticmethod
	def _content_tokens(text: str) -> set[str]:
		stop_words = {
			"a", "an", "and", "are", "as", "at", "be", "by", "does", "for",
			"from", "how", "in", "is", "it", "of", "on", "or", "that", "the",
			"this", "to", "was", "what", "why", "with",
		}
		return {
			RetrievalMetricsEvaluator._normalize_token(token)
			for token in re.findall(r"[a-z0-9]+", text.lower())
			if len(token) > 2 and token not in stop_words
		}

	@staticmethod
	def _normalize_token(token: str) -> str:
		"""Normalize simple English inflections without an NLP dependency."""
		for suffix in ("ing", "ed", "es", "s"):
			if token.endswith(suffix) and len(token) - len(suffix) >= 4:
				return token[: -len(suffix)]
		return token

	def _get_embedding_model(self) -> Any:
		if self._embedding_model is None:
			logger.info("Loading retrieval metric model '%s'", self._model_name)
			self._embedding_model = SentenceTransformer(self._model_name)
		return self._embedding_model

	@staticmethod
	def _chunk_text(chunk: Any) -> str:
		if isinstance(chunk, dict):
			return str(
				chunk.get("chunk")
				or chunk.get("document")
				or chunk.get("text")
				or chunk.get("content")
				or ""
			).strip()
		return str(chunk).strip()

	@staticmethod
	def _cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
		denominator = np.linalg.norm(left) * np.linalg.norm(right)
		return float(np.dot(left, right) / denominator) if denominator else 0.0
