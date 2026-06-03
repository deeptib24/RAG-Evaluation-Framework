"""RAG service for retrieving context and generating answers with Gemini.

This module exposes a production-ready ``RAGService`` class that:
1. Retrieves relevant chunks from ``VectorStore``.
2. Builds a prompt-constrained context.
3. Generates a final answer using Google Gemini.
"""

from __future__ import annotations

import time
import logging
import os
from dataclasses import dataclass
from typing import Any, Protocol

from dotenv import load_dotenv

from services.vector_store import VectorStore

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


class LLMClient(Protocol):
	"""Protocol for LLM providers used by ``RAGService``."""

	def generate_content(self, prompt: str) -> str:
		"""Generate a text response for the provided prompt."""


@dataclass(frozen=True)
class GeminiConfig:
	"""Configuration for the Gemini API client."""

	model_name: str = "gemini-2.5-flash"
	api_key_env_var: str = "GEMINI_API_KEY"
	temperature: float = 0.2
	retry_delay: float = 5.0


class GeminiClient:
	"""Google Gemini client wrapper that returns normalized text output."""

	def __init__(self, config: GeminiConfig | None = None, api_key: str | None = None) -> None:
		# Load variables from .env before trying to resolve credentials.
		load_dotenv()

		self._config = config or GeminiConfig()
		resolved_key = api_key or os.getenv(self._config.api_key_env_var)
		if not resolved_key:
			raise ValueError(
				"Missing Gemini API key. "
				f"Set '{self._config.api_key_env_var}' in your .env file or environment, "
				"or pass api_key explicitly."
			)

		try:
			from google import genai

			self._client = genai.Client(api_key=resolved_key)
			logger.info("GeminiClient initialized with model '%s'", self._config.model_name)
		except ImportError as exc:  # pragma: no cover - dependency issue
			raise RuntimeError(
				"Missing dependency 'google-genai'. Install it with: pip install google-genai"
			) from exc
		except Exception as exc:  # pragma: no cover - defensive initialization
			logger.exception("Failed to initialize GeminiClient")
			raise RuntimeError("Failed to initialize Gemini client") from exc

	def generate_content(self, prompt: str) -> str:
		"""Generate model output and return normalized plain text."""
		max_attempts = 3
		base_delay = self._config.retry_delay if self._config.retry_delay > 0 else 1.0
		last_exception: Exception | None = None

		for attempt in range(1, max_attempts + 1):
			try:
				response = self._client.models.generate_content(
					model=self._config.model_name,
					contents=prompt,
					config={"temperature": self._config.temperature},
				)
				text = getattr(response, "text", None)
				if isinstance(text, str) and text.strip():
					return text.strip()

				# Some Gemini responses do not populate response.text directly.
				candidates = getattr(response, "candidates", None) or []
				for candidate in candidates:
					content = getattr(candidate, "content", None)
					parts = getattr(content, "parts", None) or []
					for part in parts:
						part_text = getattr(part, "text", None)
						if isinstance(part_text, str) and part_text.strip():
							return part_text.strip()

				raise RuntimeError("Gemini returned an empty response")
			except Exception as exc:
				last_exception = exc
				if self._is_rate_limit_error(exc):
					if attempt < max_attempts:
						delay_seconds = base_delay * (2 ** (attempt - 1))
						logger.warning(
							"Gemini rate limit/quota error on attempt %d/%d. Retrying in %.2f seconds.",
							attempt,
							max_attempts,
							delay_seconds,
						)
						time.sleep(delay_seconds)
						continue

					logger.exception("Gemini rate limit/quota error exhausted retries")
					raise

				logger.exception("Gemini content generation failed")
				raise RuntimeError("Gemini content generation failed") from exc

		if last_exception is not None:
			logger.exception("Gemini retries exhausted")
			raise last_exception

		raise RuntimeError("Gemini content generation failed")

	def _is_rate_limit_error(self, exc: Exception) -> bool:
		"""Return True when the Gemini error looks like a quota or rate-limit failure."""
		message = f"{type(exc).__name__}: {exc}".lower()
		rate_limit_markers = (
			"quota",
			"rate limit",
			"ratelimit",
			"too many requests",
			"resource exhausted",
			"429",
			"exceeded",
		)
		return any(marker in message for marker in rate_limit_markers)


@dataclass(frozen=True)
class RAGServiceConfig:
	"""Configuration for prompt construction and answer behavior."""

	fallback_answer: str = "I could not find the answer in the provided context."


class RAGService:
	"""Retrieval-augmented generation service using ``VectorStore`` and Gemini."""

	def __init__(
		self,
		vector_store: VectorStore,
		llm_client: LLMClient | None = None,
		config: RAGServiceConfig | None = None,
	) -> None:
		if vector_store is None:
			raise ValueError("vector_store is required")

		self._vector_store = vector_store
		self._llm_client = llm_client or GeminiClient()
		self._config = config or RAGServiceConfig()

	def generate_answer(
		self,
		query: str,
		retrieved_context: list[dict[str, Any]] | None = None,
		top_k: int = 5,
	) -> dict[str, Any]:
		"""Generate an answer from retrieved context.

		Args:
			query: End-user question.
			retrieved_context: Optional pre-retrieved matches from the vector store.
			top_k: Number of chunks to retrieve from the vector store.

		Returns:
			A dictionary with generated answer and source metadata:
			``{"answer": str, "sources": list[dict[str, Any]]}``.

		Raises:
			ValueError: If inputs are invalid.
			RuntimeError: If retrieval or generation fails.
		"""
		if not query or not query.strip():
			raise ValueError("query must be a non-empty string")
		if isinstance(retrieved_context, int):
			top_k = retrieved_context
			retrieved_context = None
		if top_k <= 0:
			raise ValueError("top_k must be greater than 0")

		cleaned_query = query.strip()
		logger.info("Generating answer for query with top_k=%d", top_k)

		try:
			matches = retrieved_context if retrieved_context is not None else self._vector_store.search(cleaned_query, top_k=top_k)
			context = self._build_context(matches)
			sources = self._build_sources(matches)

			prompt = self._build_prompt(cleaned_query, context)
			answer = self._llm_client.generate_content(prompt)
			final_answer = answer.strip() if answer and answer.strip() else self._config.fallback_answer

			logger.info("Answer generated successfully with %d source chunks", len(sources))
			return {
				"answer": final_answer,
				"sources": sources,
			}
		except ValueError:
			raise
		except Exception as exc:
			print(f"REAL ERROR: {exc}")
			logger.exception("Failed to generate answer")
			raise RuntimeError("Failed to generate answer") from exc

	def _build_context(self, matches: list[dict[str, Any]]) -> str:
		"""Build a deterministic context block from retrieved chunks."""
		if not matches:
			return "No relevant context was retrieved."

		context_lines: list[str] = []
		for index, match in enumerate(matches, start=1):
			chunk_text = str(match.get("chunk", "")).strip()
			if not chunk_text:
				continue
			context_lines.append(f"[Chunk {index}]\n{chunk_text}")

		if not context_lines:
			return "No relevant context was retrieved."
		return "\n\n".join(context_lines)

	def _build_sources(self, matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
		"""Extract source metadata from retrieved chunks."""
		sources: list[dict[str, Any]] = []
		for index, match in enumerate(matches, start=1):
			metadata = match.get("metadata") if isinstance(match.get("metadata"), dict) else {}
			sources.append(
				{
					"rank": index,
					"id": match.get("id"),
					"source": metadata.get("source"),
					"chunk_index": metadata.get("chunk_index"),
					"distance": match.get("distance"),
				}
			)
		return sources

	def _build_prompt(self, query: str, retrieved_context: str) -> str:
		"""Create a prompt that constrains answers to retrieved context only."""
		return (
			"Answer the user's question using only the provided context.\n"
			"If the answer cannot be found in the context, say so.\n\n"
			f"Context:\n{retrieved_context}\n\n"
			f"Question:\n{query}"
		)

