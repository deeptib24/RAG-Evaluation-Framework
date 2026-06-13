import json
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import pytest

import experiments.experiment_runner as experiment_runner_module
from experiments.experiment_runner import (
	ExperimentConfig,
	ExperimentRunner,
	build_chunking_strategy_matrix,
)


def _config(chunking_strategy: str = "recursive") -> ExperimentConfig:
	return ExperimentConfig(
		experiment_name="serialization",
		chunk_size=500,
		chunk_overlap=100,
		top_k=5,
		embedding_model="all-MiniLM-L6-v2",
		retriever_type="similarity",
		chunking_strategy=chunking_strategy,
	)


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "semantic"])
def test_experiment_config_accepts_supported_strategies(strategy: str) -> None:
	assert _config(strategy).chunking_strategy == strategy


def test_experiment_config_rejects_unknown_strategy() -> None:
	with pytest.raises(ValueError, match="fixed, recursive, semantic"):
		_config("unknown")


def test_existing_experiment_config_defaults_to_recursive() -> None:
	assert _config().chunking_strategy == "recursive"


def test_experiment_config_serialization_includes_strategy() -> None:
	assert asdict(_config("semantic"))["chunking_strategy"] == "semantic"


def test_chunking_strategy_matrix_builds_comparable_configs() -> None:
	configs = build_chunking_strategy_matrix(
		chunk_sizes=[500],
		chunk_overlap=100,
		top_k=5,
		embedding_model="all-MiniLM-L6-v2",
		retriever_type="similarity",
	)

	assert [config.experiment_name for config in configs] == [
		"fixed_500",
		"recursive_500",
		"semantic_500",
	]
	assert [config.chunking_strategy for config in configs] == [
		"fixed",
		"recursive",
		"semantic",
	]


def test_primary_runner_saves_chunking_strategy(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	test_root = Path.cwd() / f".experiment-config-test-{uuid4().hex}"
	fake_module_file = test_root / "experiments" / "experiment_runner.py"
	monkeypatch.setattr(experiment_runner_module, "__file__", str(fake_module_file))
	runner = ExperimentRunner.__new__(ExperimentRunner)
	results = {
		"experiments": [{"config": _config("fixed")}],
		"summaries": [{"chunking_strategy": "fixed"}],
	}

	try:
		saved_path = Path(runner.save_results(results))
		saved_data = json.loads(saved_path.read_text(encoding="utf-8"))

		assert saved_data["experiments"][0]["config"]["chunking_strategy"] == "fixed"
		assert saved_data["summaries"][0]["chunking_strategy"] == "fixed"
	finally:
		if "saved_path" in locals() and saved_path.exists():
			saved_path.unlink()
		results_dir = test_root / "results"
		if results_dir.exists():
			results_dir.rmdir()
		if test_root.exists():
			test_root.rmdir()
