from services.vector_store import VectorStore
from services.rag_service import RAGService

vector_store = VectorStore()

rag = RAGService(
    vector_store=vector_store
)

response = rag.generate_answer(
    "What factors affect solar power generation?"
)

print(response)