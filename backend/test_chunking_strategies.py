import pytest
import numpy as np

from services.chunking_strategies import (
	ChunkingStrategy,
	FixedChunkingStrategy,
	RecursiveChunkingStrategy,
	SemanticChunkingStrategy,
)
from services.document_processor import DocumentProcessor
from experiments.experiment_runner import ExperimentConfig


class FakeEmbeddingModel:
	def __init__(self, embeddings: list[list[float]]) -> None:
		self._embeddings = embeddings
		self.encoded_sentences: list[str] = []

	def encode(
		self,
		sentences: list[str],
		normalize_embeddings: bool,
	) -> np.ndarray:
		self.encoded_sentences = sentences
		assert normalize_embeddings is True
		return np.asarray(self._embeddings, dtype=float)


def test_strategies_share_common_interface() -> None:
	assert issubclass(FixedChunkingStrategy, ChunkingStrategy)
	assert issubclass(RecursiveChunkingStrategy, ChunkingStrategy)
	assert issubclass(SemanticChunkingStrategy, ChunkingStrategy)


def test_fixed_chunking_uses_character_windows() -> None:
	strategy = FixedChunkingStrategy(chunk_size=5, overlap=2)

	assert strategy.split_text("abcdefghij") == ["abcde", "defgh", "ghij"]


def test_fixed_chunking_uses_configured_size_and_overlap() -> None:
	text = "".join(str(index % 10) for index in range(1000))
	strategy = FixedChunkingStrategy(chunk_size=500, overlap=100)

	chunks = strategy.split_text(text)

	assert chunks == [text[0:500], text[400:900], text[800:1000]]


def test_fixed_chunking_supports_zero_overlap() -> None:
	strategy = FixedChunkingStrategy(chunk_size=4, overlap=0)

	assert strategy.split_text("abcdefghij") == ["abcd", "efgh", "ij"]


def test_fixed_chunking_returns_empty_list_for_empty_text() -> None:
	strategy = FixedChunkingStrategy(chunk_size=5, overlap=1)

	assert strategy.split_text("") == []


@pytest.mark.parametrize(
	("chunk_size", "overlap", "message"),
	[
		(0, 0, "chunk_size must be greater than 0"),
		(5, -1, "overlap must be greater than or equal to 0"),
		(5, 5, "overlap must be smaller than chunk_size"),
	],
)
def test_fixed_chunking_rejects_invalid_settings(
	chunk_size: int,
	overlap: int,
	message: str,
) -> None:
	with pytest.raises(ValueError, match=message):
		FixedChunkingStrategy(chunk_size=chunk_size, overlap=overlap)


def test_fixed_chunking_keeps_chunk_overlap_compatibility() -> None:
	strategy = FixedChunkingStrategy(chunk_size=5, chunk_overlap=2)

	assert strategy.split_text("abcdefghij") == ["abcde", "defgh", "ghij"]


def test_recursive_chunking_returns_list_of_strings() -> None:
	strategy = RecursiveChunkingStrategy(chunk_size=30, chunk_overlap=5)

	chunks = strategy.split_text("alpha beta gamma delta " * 10)

	assert isinstance(chunks, list)
	assert chunks
	assert all(isinstance(chunk, str) for chunk in chunks)


def test_recursive_chunking_smaller_size_generates_more_chunks() -> None:
	text = "\n\n".join(
		f"Paragraph {index} contains enough text for recursive splitting."
		for index in range(10)
	)
	small_chunks = RecursiveChunkingStrategy(
		chunk_size=50,
		chunk_overlap=10,
	).split_text(text)
	large_chunks = RecursiveChunkingStrategy(
		chunk_size=150,
		chunk_overlap=10,
	).split_text(text)

	assert len(small_chunks) > len(large_chunks)


def test_recursive_chunking_overlap_generates_more_chunks() -> None:
	text = "x" * 120
	without_overlap = RecursiveChunkingStrategy(
		chunk_size=30,
		chunk_overlap=0,
	).split_text(text)
	with_overlap = RecursiveChunkingStrategy(
		chunk_size=30,
		chunk_overlap=10,
	).split_text(text)

	assert len(without_overlap) == 4
	assert len(with_overlap) == 6


@pytest.mark.parametrize(
	("chunk_size", "chunk_overlap"),
	[
		(0, 0),
		(10, -1),
		(10, 10),
	],
)
def test_recursive_chunking_rejects_invalid_settings(
	chunk_size: int,
	chunk_overlap: int,
) -> None:
	with pytest.raises(ValueError):
		RecursiveChunkingStrategy(
			chunk_size=chunk_size,
			chunk_overlap=chunk_overlap,
		)


def test_document_processor_defaults_to_recursive_chunking() -> None:
	processor = DocumentProcessor(chunk_size=10, chunk_overlap=2)
	text = "first paragraph\n\nsecond paragraph"

	assert processor.create_chunks(text) == RecursiveChunkingStrategy(10, 2).split_text(text)


def test_document_processor_selects_fixed_chunking() -> None:
	processor = DocumentProcessor()

	assert processor.create_chunks(
		"abcdefghij",
		chunk_size=5,
		chunk_overlap=2,
		chunking_strategy="fixed",
	) == ["abcde", "defgh", "ghij"]


def test_semantic_chunking_merges_related_sentences() -> None:
	model = FakeEmbeddingModel(
		[
			[1.0, 0.0],
			[0.9, 0.1],
			[0.0, 1.0],
			[0.1, 0.9],
		]
	)
	strategy = SemanticChunkingStrategy(
		similarity_threshold=0.8,
		max_chunk_size=200,
		min_chunk_size=0,
		embedding_model=model,
	)

	chunks = strategy.split_text(
		"Cats enjoy sunny windows. Kittens like warm places. "
		"Databases store records. Tables organize stored data."
	)

	assert chunks == [
		"Cats enjoy sunny windows. Kittens like warm places.",
		"Databases store records. Tables organize stored data.",
	]
	assert len(model.encoded_sentences) == 4


def test_semantic_chunking_respects_max_chunk_size() -> None:
	model = FakeEmbeddingModel(
		[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
	)
	strategy = SemanticChunkingStrategy(
		similarity_threshold=0.5,
		max_chunk_size=20,
		min_chunk_size=0,
		embedding_model=model,
	)

	chunks = strategy.split_text("First short sentence. Second short one. Third sentence.")

	assert len(chunks) == 4
	assert all(len(chunk) <= 20 for chunk in chunks)
	assert all(chunk.strip() for chunk in chunks)


def test_semantic_chunking_splits_oversized_sentence() -> None:
	model = FakeEmbeddingModel([[1.0, 0.0], [0.0, 1.0]])
	strategy = SemanticChunkingStrategy(
		max_chunk_size=10,
		min_chunk_size=0,
		embedding_model=model,
	)

	assert strategy.split_text("abcdefghijklmnopqrst") == [
		"abcdefghij",
		"klmnopqrst",
	]


def test_semantic_chunking_reconstructs_pdf_line_wrapped_sentences() -> None:
	model = FakeEmbeddingModel([[1.0, 0.0], [0.0, 1.0]])
	strategy = SemanticChunkingStrategy(
		similarity_threshold=0.8,
		max_chunk_size=200,
		min_chunk_size=0,
		embedding_model=model,
	)

	chunks = strategy.split_text(
		"Solar power output is depen-\n"
		"dent on weather conditions.\n"
		"Cloud cover reduces solar production."
	)

	assert model.encoded_sentences == [
		"Solar power output is dependent on weather conditions.",
		"Cloud cover reduces solar production.",
	]
	assert chunks == [
		"Solar power output is dependent on weather conditions.",
		"Cloud cover reduces solar production.",
	]


def test_semantic_chunking_splits_large_sentences_at_word_boundaries() -> None:
	model = FakeEmbeddingModel([[1.0, 0.0], [0.0, 1.0]])
	strategy = SemanticChunkingStrategy(
		max_chunk_size=12,
		min_chunk_size=0,
		embedding_model=model,
	)

	chunks = strategy.split_text("alpha beta gamma delta")

	assert chunks == ["alpha beta", "gamma delta"]


def test_semantic_chunking_logs_chunk_counts(caplog: pytest.LogCaptureFixture) -> None:
	model = FakeEmbeddingModel([[1.0, 0.0], [0.0, 1.0]])
	strategy = SemanticChunkingStrategy(
		similarity_threshold=0.5,
		max_chunk_size=100,
		min_chunk_size=0,
		embedding_model=model,
	)

	with caplog.at_level("INFO", logger="services.chunking_strategies"):
		strategy.split_text("First topic. Different subject.")

	assert "Semantic chunking 2 sentences" in caplog.text
	assert "Semantic chunking produced 2 chunks" in caplog.text


def test_semantic_chunking_min_size_reduces_tiny_fragments() -> None:
	model = FakeEmbeddingModel([[1.0, 0.0], [0.0, 1.0]])
	strategy = SemanticChunkingStrategy(
		similarity_threshold=0.95,
		max_chunk_size=100,
		min_chunk_size=80,
		embedding_model=model,
	)

	assert strategy.split_text("Short heading. Detailed follow-up sentence.") == [
		"Short heading. Detailed follow-up sentence."
	]


def test_semantic_chunking_uses_chunk_centroid_for_boundaries() -> None:
	model = FakeEmbeddingModel(
		[
			[1.0, 0.0],
			[0.9, 0.1],
			[0.0, 1.0],
		]
	)
	strategy = SemanticChunkingStrategy(
		similarity_threshold=0.75,
		max_chunk_size=200,
		min_chunk_size=0,
		embedding_model=model,
	)

	assert strategy.split_text("Alpha topic. Nearby alpha detail. Beta topic.") == [
		"Alpha topic. Nearby alpha detail.",
		"Beta topic.",
	]


def test_semantic_chunking_applies_overlap_when_it_fits() -> None:
	model = FakeEmbeddingModel([[1.0, 0.0], [0.0, 1.0]])
	strategy = SemanticChunkingStrategy(
		similarity_threshold=0.95,
		max_chunk_size=80,
		chunk_overlap=12,
		min_chunk_size=0,
		embedding_model=model,
	)

	assert strategy.split_text("First topic ends. Second topic starts.") == [
		"First topic ends.",
		"topic ends. Second topic starts.",
	]


@pytest.mark.parametrize(
	("similarity_threshold", "max_chunk_size"),
	[
		(-1.1, 100),
		(1.1, 100),
		(0.5, 0),
	],
)
def test_semantic_chunking_rejects_invalid_settings(
	similarity_threshold: float,
	max_chunk_size: int,
) -> None:
	with pytest.raises(ValueError):
		SemanticChunkingStrategy(
			similarity_threshold=similarity_threshold,
			max_chunk_size=max_chunk_size,
			embedding_model=FakeEmbeddingModel([]),
		)


def test_unknown_chunking_strategy_is_rejected() -> None:
	with pytest.raises(ValueError, match="fixed, recursive, semantic"):
		DocumentProcessor(chunking_strategy="unknown")


def test_legacy_experiment_config_defaults_to_recursive() -> None:
	config = ExperimentConfig(
		experiment_name="legacy",
		chunk_size=500,
		chunk_overlap=100,
		top_k=5,
		embedding_model="all-MiniLM-L6-v2",
		retriever_type="similarity",
	)

	assert config.chunking_strategy == "recursive"
