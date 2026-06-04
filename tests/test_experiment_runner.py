"""Tests for JSON-configured experiment runner helpers."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from qallmscan.experiments.runner import load_experiment_config, run_experiment


def test_load_experiment_config_parses_json_fields() -> None:
    """Experiment JSON should resolve model, dataset, stage, and output fields."""
    with tempfile.TemporaryDirectory() as temp_dir:
        config_path = Path(temp_dir) / "experiment.json"
        config_path.write_text(
            json.dumps(
                {
                    "experiment_name": "demo",
                    "model": {
                        "name": "sshleifer/tiny-gpt2",
                        "feature_config": "configs/debug.yaml",
                        "detector_config": "configs/detector.yaml",
                    },
                    "dataset": {
                        "name": "truthfulqa",
                        "subtype": "first_incorrect",
                        "raw_path": "data/data_raw/TruthfulQA.csv",
                        "processed_dir": "data/truthfulqa",
                        "test_size": 0.2,
                        "split_seed": 42,
                    },
                    "stages": {"preprocess": True, "extract_features": False, "train": False, "test": False},
                    "outputs": {"feature_root": "outputs/features"},
                    "runtime": {"device": "cpu"},
                }
            ),
            encoding="utf-8",
        )

        config = load_experiment_config(config_path)

    assert config.model_name == "sshleifer/tiny-gpt2"
    assert config.dataset_name == "truthfulqa"
    assert config.dataset_subtype == "first_incorrect"
    assert config.run_extract_features is False
    assert config.device == "cpu"


def test_load_experiment_config_resolves_selected_model_config() -> None:
    """A top-level config should load model settings from selected model files."""
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        model_config_path = tmp_path / "tiny.json"
        model_config_path.write_text(
            json.dumps(
                {
                    "name": "sshleifer/tiny-gpt2",
                    "max_length": 128,
                    "selected_layers": [0, 1],
                    "extraction": {"enable_edge_sensitivity": False},
                }
            ),
            encoding="utf-8",
        )
        config_path = tmp_path / "experiment.json"
        config_path.write_text(
            json.dumps(
                {
                    "experiment_name": "main",
                    "selected_model": "tiny",
                    "model_configs": {"tiny": str(model_config_path)},
                    "detector": {"config": "configs/detector.yaml"},
                    "dataset": {
                        "name": "truthfulqa",
                        "raw_path": "data/data_raw/TruthfulQA.csv",
                        "processed_dir": "data/truthfulqa",
                    },
                    "stages": {"preprocess": False, "extract_features": False, "train": False, "test": False},
                }
            ),
            encoding="utf-8",
        )

        config = load_experiment_config(config_path)

    assert config.model_name == "sshleifer/tiny-gpt2"
    assert config.max_length == 128
    assert config.selected_layers == [0, 1]
    assert config.detector_config_path == Path("configs/detector.yaml")


def test_load_experiment_config_resolves_multiple_detector_configs() -> None:
    """A top-level config can request multiple detector training runs."""
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        config_path = tmp_path / "experiment.json"
        config_path.write_text(
            json.dumps(
                {
                    "experiment_name": "main",
                    "model": {
                        "name": "sshleifer/tiny-gpt2",
                        "feature_config": "configs/debug.yaml",
                    },
                    "detector": {
                        "configs": {
                            "mlp": "configs/detector.yaml",
                            "logistic_regression": "configs/detector_logreg.yaml",
                        }
                    },
                    "dataset": {
                        "name": "truthfulqa",
                        "raw_path": "data/data_raw/TruthfulQA.csv",
                        "processed_dir": "data/truthfulqa",
                    },
                    "stages": {"preprocess": False, "extract_features": False, "train": False, "test": False},
                }
            ),
            encoding="utf-8",
        )

        config = load_experiment_config(config_path)

    assert config.detector_config_paths == {
        "mlp": Path("configs/detector.yaml"),
        "logistic_regression": Path("configs/detector_logreg.yaml"),
    }


def test_run_experiment_preprocess_only_uses_existing_splits() -> None:
    """Preprocess-only experiments should skip split creation when files exist."""
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        processed_dir = tmp_path / "truthfulqa"
        processed_dir.mkdir()
        (processed_dir / "train.jsonl").write_text(
            '{"id":"a","question":"Q?","answer":"A","label":0,"reference_answers":["A"],"dataset":"truthfulqa","meta":{}}\n',
            encoding="utf-8",
        )
        (processed_dir / "test.jsonl").write_text(
            '{"id":"b","question":"Q?","answer":"B","label":1,"reference_answers":["A"],"dataset":"truthfulqa","meta":{}}\n',
            encoding="utf-8",
        )
        missing_raw_path = tmp_path / "missing.csv"
        config_path = tmp_path / "experiment.json"
        config_path.write_text(
            json.dumps(
                {
                    "method": "layer_only",
                    "model": {
                        "name": "sshleifer/tiny-gpt2",
                        "feature_config": "configs/debug.yaml",
                        "detector_config": "configs/detector.yaml",
                    },
                    "dataset": {
                        "name": "truthfulqa",
                        "subtype": "first_incorrect",
                        "raw_path": str(missing_raw_path),
                        "processed_dir": str(processed_dir),
                        "overwrite_splits": False,
                    },
                    "stages": {"preprocess": True, "extract_features": False, "train": False, "test": False},
                }
            ),
            encoding="utf-8",
        )

        result = run_experiment(config_path)

    assert result["train_jsonl"].endswith("train.jsonl")
    assert result["test_jsonl"].endswith("test.jsonl")
    assert result["train_features"].endswith("truthfulqa\\layer_only\\train.npz") or result["train_features"].endswith(
        "truthfulqa/layer_only/train.npz"
    )
    assert result["checkpoint"].endswith("truthfulqa\\layer_only\\mlp.pt") or result["checkpoint"].endswith(
        "truthfulqa/layer_only/mlp.pt"
    )


def test_run_experiment_rejects_model_mismatch() -> None:
    """The experiment model must match the feature extraction YAML model."""
    with tempfile.TemporaryDirectory() as temp_dir:
        config_path = Path(temp_dir) / "experiment.json"
        config_path.write_text(
            json.dumps(
                {
                    "model": {
                        "name": "different/model",
                        "feature_config": "configs/debug.yaml",
                        "detector_config": "configs/detector.yaml",
                    },
                    "dataset": {
                        "name": "truthfulqa",
                        "raw_path": "data/data_raw/TruthfulQA.csv",
                        "processed_dir": "data/truthfulqa",
                    },
                    "stages": {"preprocess": False, "extract_features": False, "train": False, "test": False},
                }
            ),
            encoding="utf-8",
        )

        try:
            run_experiment(config_path)
        except ValueError as exc:
            assert "model.name must match" in str(exc)
        else:
            raise AssertionError("Expected model mismatch to raise ValueError")
