"""Utilities for extracting and chunking PDF documents.

This module provides a production-ready service for loading PDF files,
extracting page text with LangChain's ``PyPDFLoader``, and splitting the
result into configurable text chunks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

from services.chunking_strategies import create_chunking_strategy


@dataclass(frozen=True)
class DocumentProcessorConfig:
	"""Configuration for document processing.

	Attributes:
		chunk_size: Maximum number of characters in each chunk.
		chunk_overlap: Number of overlapping characters between chunks.
		chunking_strategy: Strategy used to split extracted text.
	"""

	chunk_size: int = 1000
	chunk_overlap: int = 200
	chunking_strategy: str = "recursive"


class DocumentProcessor:
	"""Process PDF documents into text chunks."""

	def __init__(
		self,
		chunk_size: int = 1000,
		chunk_overlap: int = 200,
		chunking_strategy: str = "recursive",
	) -> None:
		"""Initialize the document processor.

		Args:
			chunk_size: Maximum size of each chunk.
			chunk_overlap: Overlap between consecutive chunks.
			chunking_strategy: Chunking strategy identifier.
		"""
		create_chunking_strategy(chunking_strategy, chunk_size, chunk_overlap)

		self._config = DocumentProcessorConfig(
			chunk_size=chunk_size,
			chunk_overlap=chunk_overlap,
			chunking_strategy=chunking_strategy,
		)

	def extract_text(self, pdf_path: str) -> str:
		"""Extract text from all pages of a PDF file.

		Args:
			pdf_path: Path to the PDF file.

		Returns:
			The concatenated text extracted from all pages.

		Raises:
			FileNotFoundError: If the PDF file does not exist.
			ValueError: If the file path is invalid.
			RuntimeError: If extraction fails.
		"""
		try:
			path = Path(pdf_path)
			if not path.exists():
				raise FileNotFoundError(f"PDF file not found: {pdf_path}")
			if not path.is_file():
				raise ValueError(f"Invalid PDF path: {pdf_path}")

			loader = PyPDFLoader(str(path))
			pages = loader.load()
			return "\n".join(page.page_content for page in pages if page.page_content)
		except (FileNotFoundError, ValueError):
			raise
		except Exception as exc:  # pragma: no cover - defensive error handling
			raise RuntimeError(f"Failed to extract text from PDF: {pdf_path}") from exc

	def create_chunks(
		self,
		text: str,
		chunk_size: int | None = None,
		chunk_overlap: int | None = None,
		chunking_strategy: str | None = None,
	) -> list[str]:
		"""Split text into configurable chunks.

		Args:
			text: The text to split.
			chunk_size: Optional chunk size override.
			chunk_overlap: Optional chunk overlap override.
			chunking_strategy: Optional strategy override.

		Returns:
			A list of text chunks.

		Raises:
			RuntimeError: If chunking fails.
		"""
		if not text or not text.strip():
			return []

		try:
			resolved_chunk_size = chunk_size if chunk_size is not None else self._config.chunk_size
			resolved_chunk_overlap = (
				chunk_overlap if chunk_overlap is not None else self._config.chunk_overlap
			)
			resolved_strategy = (
				chunking_strategy
				if chunking_strategy is not None
				else self._config.chunking_strategy
			)
			strategy = create_chunking_strategy(
				resolved_strategy,
				resolved_chunk_size,
				resolved_chunk_overlap,
			)
			return strategy.split_text(text)
		except (ValueError, NotImplementedError):
			raise
		except Exception as exc:
			raise RuntimeError("Failed to create text chunks") from exc

	def process_document(
		self,
		pdf_path: str,
		chunk_size: int | None = None,
		chunk_overlap: int | None = None,
		chunking_strategy: str | None = None,
	) -> list[str]:
		"""Extract text from a PDF and return its chunks.

		Args:
			pdf_path: Path to the PDF file.
			chunk_size: Optional chunk size override.
			chunk_overlap: Optional chunk overlap override.
			chunking_strategy: Optional strategy override.

		Returns:
			A list of processed text chunks.
		"""
		text = self.extract_text(pdf_path)
		return self.create_chunks(
			text,
			chunk_size=chunk_size,
			chunk_overlap=chunk_overlap,
			chunking_strategy=chunking_strategy,
		)

