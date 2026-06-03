from __future__ import annotations

from services.rag_service import RAGService
from services.vector_store import VectorStore


def main() -> None:
	"""Run a simple RAG smoke test and print answer with sources."""
	question = "What factors affect solar power generation?"

	try:
		vector_store = VectorStore()
		rag_service = RAGService(vector_store=vector_store)

		result = rag_service.generate_answer(query=question, top_k=5)
		print("Generated answer:")
		print(result.get("answer", ""))
		print()
		print("Sources used:")
		sources = result.get("sources", [])
		if not sources:
			print("No sources returned.")
		else:
			for index, source in enumerate(sources, start=1):
				print(f"{index}. {source}")
	except Exception as exc:
		print(f"Error running RAG test: {exc}")


if __name__ == "__main__":
	main()
