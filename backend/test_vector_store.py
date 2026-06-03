from __future__ import annotations

import logging
from pathlib import Path

from services.document_processor import DocumentProcessor
from services.vector_store import VectorStore


logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")


def main() -> None:
	"""Run a simple end-to-end RAGLab vector store smoke test."""
	processor = DocumentProcessor()
	vector_store = VectorStore()
	pdf_path = Path("uploads") / "sample.pdf"
	query = "What factors affect solar power generation?"

	try:
		vector_store.reset_collection()
		chunks = processor.process_document(str(pdf_path))
		stored_ids = vector_store.add_chunks(chunks, source=str(pdf_path))
		results = vector_store.search(query, top_k=3)

		print(f"Number of chunks stored: {len(stored_ids)}")
		print("Top 3 retrieved chunks:")
		for index, result in enumerate(results[:3], start=1):
			print(f"Chunk {index}: {result.get('chunk', '')}")
			print(f"Similarity distance: {result.get('distance')}")
			print()
	except Exception as exc:
		print(f"Error running vector store test: {exc}")


if __name__ == "__main__":
	main()