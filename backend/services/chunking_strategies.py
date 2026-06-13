
"""Chunking strategies used by the document processing pipeline."""

from __future__ import annotations

from abc import ABC, abstractmethod
import logging
import re
from typing import Any

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


class ChunkingStrategy(ABC):
	"""Common interface for text chunking implementations."""

	@abstractmethod
	def split_text(self, text: str) -> list[str]:
		"""Split text into chunks."""


class FixedChunkingStrategy(ChunkingStrategy):
	"""Split text into fixed-size character windows."""

	def __init__(
		self,
		chunk_size: int = 1000,
		overlap: int | None = None,
		*,
		chunk_overlap: int | None = None,
	) -> None:
		if overlap is not None and chunk_overlap is not None:
			raise ValueError("Specify either overlap or chunk_overlap, not both")

		resolved_overlap = (
			chunk_overlap
			if chunk_overlap is not None
			else overlap if overlap is not None else 200
		)
		_validate_chunk_settings(chunk_size, resolved_overlap)
		self._chunk_size = chunk_size
		self._overlap = resolved_overlap

	def split_text(self, text: str) -> list[str]:
		if not text:
			return []

		step = self._chunk_size - self._overlap
		chunks: list[str] = []
		start = 0
		while start < len(text):
			chunk = text[start : start + self._chunk_size]
			chunks.append(chunk)
			if start + self._chunk_size >= len(text):
				break
			start += step
		return chunks


class RecursiveChunkingStrategy(ChunkingStrategy):
	"""Split text recursively using progressively smaller separators."""

	def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
		_validate_chunk_settings(chunk_size, chunk_overlap)
		self._splitter = RecursiveCharacterTextSplitter(
			chunk_size=chunk_size,
			chunk_overlap=chunk_overlap,
		)

	def split_text(self, text: str) -> list[str]:
		if not text or not text.strip():
			return []
		return self._splitter.split_text(text)


class SemanticChunkingStrategy(ChunkingStrategy):
	"""Group adjacent sentences using embedding similarity."""

	def __init__(
		self,
		similarity_threshold: float = 0.6,
		max_chunk_size: int = 1000,
		chunk_overlap: int = 0,
		min_chunk_size: int = 120,
		model_name: str = "all-MiniLM-L6-v2",
		embedding_model: Any | None = None,
	) -> None:
		if not -1.0 <= similarity_threshold <= 1.0:
			raise ValueError("similarity_threshold must be between -1 and 1")
		if max_chunk_size <= 0:
			raise ValueError("max_chunk_size must be greater than 0")
		if chunk_overlap < 0:
			raise ValueError("chunk_overlap must be greater than or equal to 0")
		if chunk_overlap >= max_chunk_size:
			raise ValueError("chunk_overlap must be smaller than max_chunk_size")
		if min_chunk_size < 0:
			raise ValueError("min_chunk_size must be greater than or equal to 0")
		if not model_name or not model_name.strip():
			raise ValueError("model_name must be a non-empty string")

		self._similarity_threshold = similarity_threshold
		self._max_chunk_size = max_chunk_size
		self._chunk_overlap = chunk_overlap
		self._min_chunk_size = min(min_chunk_size, max_chunk_size)
		self._model_name = model_name
		self._embedding_model = embedding_model

	def split_text(self, text: str) -> list[str]:
		if not text or not text.strip():
			return []

		sentences = self._split_sentences(text)
		if not sentences:
			return []
		if len(sentences) == 1:
			return sentences

		logger.info(
			"Semantic chunking %d sentences with threshold %.3f and max size %d",
			len(sentences),
			self._similarity_threshold,
			self._max_chunk_size,
		)
		embeddings = np.asarray(
			self._get_embedding_model().encode(
				sentences,
				normalize_embeddings=True,
			),
			dtype=float,
		)
		if embeddings.ndim != 2 or embeddings.shape[0] != len(sentences):
			raise ValueError("Embedding model returned an unexpected shape")

		chunks = [sentences[0]]
		current_chunk_embeddings = [embeddings[0]]
		for index, (sentence, sentence_embedding) in enumerate(
			zip(sentences[1:], embeddings[1:]),
			start=1,
		):
			combined = f"{chunks[-1]} {sentence}"
			chunk_centroid = np.mean(current_chunk_embeddings, axis=0)
			similarity = self._cosine_similarity(chunk_centroid, sentence_embedding)
			is_related = similarity >= self._similarity_threshold
			is_too_small = len(chunks[-1]) < self._min_chunk_size
			fits_size_limit = len(combined) <= self._max_chunk_size
			if (is_related or is_too_small) and fits_size_limit:
				chunks[-1] = combined
				current_chunk_embeddings.append(sentence_embedding)
			else:
				logger.debug(
					"Semantic boundary after sentence %d: similarity=%.4f, size=%d",
					index,
					similarity,
					len(combined),
				)
				chunks.append(sentence)
				current_chunk_embeddings = [sentence_embedding]

		chunks = self._add_overlap(chunks)
		logger.info("Semantic chunking produced %d chunks", len(chunks))
		return chunks

	def _get_embedding_model(self) -> Any:
		if self._embedding_model is None:
			logger.info("Loading SentenceTransformer model '%s'", self._model_name)
			self._embedding_model = SentenceTransformer(self._model_name)
		return self._embedding_model

	def _split_sentences(self, text: str) -> list[str]:
		normalized_text = text.replace("\r\n", "\n").replace("\r", "\n")
		normalized_text = re.sub(
			r"(?<=\w)-\s*\n\s*(?=\w)",
			"",
			normalized_text,
		)
		normalized_text = re.sub(r"\n{2,}", " <PARAGRAPH_BREAK> ", normalized_text)
		normalized_text = re.sub(r"\s*\n\s*", " ", normalized_text)
		normalized_text = re.sub(r"[ \t]+", " ", normalized_text).strip()

		raw_sentences = re.split(
			r"(?<=[.!?])\s+|\s*<PARAGRAPH_BREAK>\s*",
			normalized_text,
		)
		sentences: list[str] = []
		for sentence in raw_sentences:
			clean_sentence = sentence.strip()
			if not clean_sentence:
				continue
			sentences.extend(self._split_oversized_sentence(clean_sentence))
		return sentences

	def _split_oversized_sentence(self, sentence: str) -> list[str]:
		if len(sentence) <= self._max_chunk_size:
			return [sentence]

		segments: list[str] = []
		remaining = sentence
		while len(remaining) > self._max_chunk_size:
			split_at = remaining.rfind(" ", 0, self._max_chunk_size + 1)
			if split_at <= 0:
				split_at = self._max_chunk_size
			segments.append(remaining[:split_at].strip())
			remaining = remaining[split_at:].strip()
		if remaining:
			segments.append(remaining)
		return segments

	def _add_overlap(self, chunks: list[str]) -> list[str]:
		if self._chunk_overlap <= 0 or len(chunks) <= 1:
			return chunks

		overlapped_chunks = [chunks[0]]
		for previous_chunk, chunk in zip(chunks, chunks[1:]):
			overlap = self._tail_overlap(previous_chunk)
			combined = f"{overlap} {chunk}".strip()
			overlapped_chunks.append(
				combined if len(combined) <= self._max_chunk_size else chunk
			)
		return overlapped_chunks

	def _tail_overlap(self, text: str) -> str:
		if len(text) <= self._chunk_overlap:
			return text
		overlap = text[-self._chunk_overlap :]
		word_boundary = overlap.find(" ")
		if word_boundary > 0:
			return overlap[word_boundary + 1 :].strip()
		return overlap.strip()

	@staticmethod
	def _cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
		denominator = np.linalg.norm(left) * np.linalg.norm(right)
		return float(np.dot(left, right) / denominator) if denominator else 0.0


def create_chunking_strategy(
	chunking_strategy: str,
	chunk_size: int,
	chunk_overlap: int,
) -> ChunkingStrategy:
	"""Create a chunking strategy from its public string identifier."""
	_validate_chunk_settings(chunk_size, chunk_overlap)
	normalized_strategy = chunking_strategy.strip().lower()
	if normalized_strategy == "fixed":
		return FixedChunkingStrategy(chunk_size, chunk_overlap)
	if normalized_strategy == "recursive":
		return RecursiveChunkingStrategy(chunk_size, chunk_overlap)
	if normalized_strategy == "semantic":
		return SemanticChunkingStrategy(
			max_chunk_size=chunk_size,
			chunk_overlap=chunk_overlap,
		)
	raise ValueError(
		"chunking_strategy must be one of: fixed, recursive, semantic"
	)


def _validate_chunk_settings(chunk_size: int, chunk_overlap: int) -> None:
	if chunk_size <= 0:
		raise ValueError("chunk_size must be greater than 0")
	if chunk_overlap < 0:
		raise ValueError("chunk_overlap must be greater than or equal to 0")
	if chunk_overlap >= chunk_size:
		raise ValueError("chunk_overlap must be smaller than chunk_size")
