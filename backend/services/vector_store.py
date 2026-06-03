"""Vector storage utilities for RAGLab.

This module provides a production-ready wrapper around ChromaDB for storing
and retrieving text chunks using SentenceTransformer embeddings.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import chromadb
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


@dataclass(frozen=True)
class VectorStoreConfig:
    """Configuration for the vector store."""

    persist_directory: Path = Path("chroma_db")
    collection_name: str = "raglab"
    embedding_model_name: str = "all-MiniLM-L6-v2"


class VectorStore:
    """Store and retrieve document chunks using ChromaDB embeddings."""

    def __init__(self, config: VectorStoreConfig | None = None) -> None:
        """Initialize the vector store.

        Args:
            config: Optional configuration override.

        Raises:
            RuntimeError: If the vector store cannot be initialized.
        """
        self._config = config or VectorStoreConfig()
        self._persist_directory = self._config.persist_directory
        self._persist_directory.mkdir(parents=True, exist_ok=True)

        try:
            self._client = chromadb.PersistentClient(
                path=str(self._persist_directory),
            )
            self._embedding_model = SentenceTransformer(
                self._config.embedding_model_name,
            )
            self._collection = self._client.get_or_create_collection(
                name=self._config.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(
                "VectorStore initialized with collection '%s' in '%s'",
                self._config.collection_name,
                self._persist_directory,
            )
        except Exception as exc:  # pragma: no cover - defensive initialization
            logger.exception("Failed to initialize VectorStore")
            raise RuntimeError("Failed to initialize vector store") from exc

    def add_chunks(self, chunks: list[str], source: str | None = None) -> list[str]:
        """Generate embeddings and store chunks in ChromaDB.

        Args:
            chunks: List of text chunks to store.
            source: Optional source identifier for the chunks.

        Returns:
            The generated IDs for the stored chunks.

        Raises:
            ValueError: If chunks is empty or contains only blank entries.
            RuntimeError: If persistence fails.
        """
        cleaned_chunks = [chunk.strip() for chunk in chunks if chunk and chunk.strip()]
        if not cleaned_chunks:
            raise ValueError("chunks must contain at least one non-empty string")

        try:
            embeddings = self._embedding_model.encode(
                cleaned_chunks,
                normalize_embeddings=True,
            ).tolist()
            ids = [str(uuid4()) for _ in cleaned_chunks]
            metadatas = [
                {
                    "chunk_index": index,
                    "length": len(chunk),
                    "source": source,
                }
                for index, chunk in enumerate(cleaned_chunks)
            ]

            self._collection.add(
                ids=ids,
                documents=cleaned_chunks,
                embeddings=embeddings,
                metadatas=metadatas,
            )
            logger.info("Stored %d chunks in collection '%s'", len(ids), self._config.collection_name)
            return ids
        except Exception as exc:
            logger.exception("Failed to add chunks to vector store")
            raise RuntimeError("Failed to add chunks to vector store") from exc

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Search for the most relevant stored chunks.

        Args:
            query: User query.
            top_k: Maximum number of matches to return.

        Returns:
            A list of dictionaries containing chunk text, metadata, IDs, and distances.

        Raises:
            ValueError: If query is empty or top_k is invalid.
            RuntimeError: If retrieval fails.
        """
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")

        try:
            query_embedding = self._embedding_model.encode(
                query.strip(),
                normalize_embeddings=True,
            ).tolist()
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )

            ids = results.get("ids", [[]])[0]
            documents = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]

            matches: list[dict[str, Any]] = []
            for index, document in enumerate(documents):
                matches.append(
                    {
                        "id": ids[index] if index < len(ids) else None,
                        "chunk": document,
                        "metadata": metadatas[index] if index < len(metadatas) else None,
                        "distance": distances[index] if index < len(distances) else None,
                    }
                )

            logger.info("Retrieved %d matches for query", len(matches))
            return matches
        except Exception as exc:
            logger.exception("Failed to search vector store")
            raise RuntimeError("Failed to search vector store") from exc

    def reset_collection(self) -> None:
        """Delete and recreate the collection, removing all stored chunks.

        Raises:
            RuntimeError: If the collection cannot be reset.
        """
        try:
            if self._collection_exists():
                self._client.delete_collection(name=self._config.collection_name)
            self._collection = self._client.get_or_create_collection(
                name=self._config.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info("Reset collection '%s'", self._config.collection_name)
        except Exception as exc:
            logger.exception("Failed to reset vector store collection")
            raise RuntimeError("Failed to reset vector store collection") from exc

    def _collection_exists(self) -> bool:
        """Check whether the target collection already exists."""
        try:
            collections = self._client.list_collections()
            return any(
                getattr(collection, "name", None) == self._config.collection_name
                for collection in collections
            )
        except Exception as exc:
            logger.exception("Failed to inspect existing collections")
            raise RuntimeError("Failed to inspect vector store collections") from exc
