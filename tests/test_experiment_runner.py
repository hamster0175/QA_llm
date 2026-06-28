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


def test_load_experiment_config_resolves_collection_and_training_configs() -> None:
    """Collection config controls extraction; training config controls selected detector features."""
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        all_layers = list(range(4))
        (model_dir / "llama2_7b.json").write_text(
            json.dumps(
                {
                    "name": "meta-llama/Llama-2-7b-hf",
                    "max_length": 1024,
                    "selected_layers": all_layers,
                    "local_files_only": True,
                }
            ),
            encoding="utf-8",
        )
        collection_path = tmp_path / "collection.json"
        collection_path.write_text(
            json.dumps(
                {
                    "extraction": {
                        "enable_edge_sensitivity": True,
                        "feature_groups": {
                            "include_scoring": True,
                            "include_layer": True,
                            "include_token": True,
                            "include_edge": True,
                            "include_margin": True,
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        training_path = tmp_path / "training.json"
        training_path.write_text(
            json.dumps(
                {
                    "feature_selection": {
                        "use_scoring": False,
                        "use_layer": True,
                        "use_token": False,
                        "use_edge": False,
                        "use_margin": True,
                        "layer_indices": [1, 3],
                    }
                }
            ),
            encoding="utf-8",
        )
        config_path = tmp_path / "experiment.json"
        config_path.write_text(
            json.dumps(
                {
                    "experiment_name": "main",
                    "selected_model": "llama2_7b",
                    "model_config_dir": str(model_dir),
                    "collection_config": str(collection_path),
                    "training_config": str(training_path),
                    "detector": {"config": "configs/detector.yaml"},
                    "method": "layer_margin_selected",
                    "dataset": {
                        "name": "truthfulqa",
                        "raw_path": "data/data_raw/TruthfulQA.csv",
                        "processed_dir": "data/truthfulqa",
                    },
                    "stages": {"preprocess": False, "extract_features": False, "train": False, "test": False},
                    "runtime": {"device": "cuda", "dtype": "float16"},
                }
            ),
            encoding="utf-8",
        )

        config = load_experiment_config(config_path)

    assert config.model_name == "meta-llama/Llama-2-7b-hf"
    assert config.max_length == 1024
    assert config.selected_layers == all_layers
    assert config.device == "cuda"
    assert config.dtype == "float16"
    assert config.extraction_detector_config["local_files_only"] is True
    assert config.extraction_detector_config["enable_edge_sensitivity"] is True
    assert config.extraction_detector_config["feature_groups"] == {
        "include_scoring": True,
        "include_layer": True,
        "include_token": True,
        "include_edge": True,
        "include_margin": True,
    }
    assert config.feature_selection == {
        "use_scoring": False,
        "use_layer": True,
        "use_token": False,
        "use_edge": False,
        "use_margin": True,
        "layer_indices": [1, 3],
    }


def test_load_experiment_config_accepts_explicit_train_and_test_paths() -> None:
    """Experiments can train and test on different prebuilt JSONL files."""
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        train_path = tmp_path / "synthetic_train.jsonl"
        test_path = tmp_path / "natural_test.jsonl"
        config_path = tmp_path / "experiment.json"
        config_path.write_text(
            json.dumps(
                {
                    "experiment_name": "cross",
                    "model": {
                        "name": "sshleifer/tiny-gpt2",
                        "feature_config": "configs/debug.yaml",
                    },
                    "detector": {"config": "configs/detector.yaml"},
                    "dataset": {
                        "name": "truthfulqa_synthetic_train_real_test",
                        "raw_path": "data/truthfulqa",
                        "processed_dir": "data/unused",
                        "train_path": str(train_path),
                        "test_path": str(test_path),
                    },
                    "stages": {"preprocess": False, "extract_features": False, "train": False, "test": False},
                }
            ),
            encoding="utf-8",
        )

        config = load_experiment_config(config_path)

    assert config.train_path == train_path
    assert config.test_path == test_path
    assert config.processed_dir == Path("data/unused")


def test_load_experiment_config_resolves_internal_feature_selection() -> None:
    """Internal feature configs should expose hidden, uncertainty, and direction flags."""
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        training_path = tmp_path / "internal_training.json"
        training_path.write_text(
            json.dumps(
                {
                    "feature_selection": {
                        "use_scoring": True,
                        "use_layer": True,
                        "use_token": False,
                        "use_edge": False,
                        "use_margin": True,
                        "use_hidden": True,
                        "use_uncertainty": True,
                        "use_direction": True,
                        "hidden_layer_indices": [0, 1],
                        "direction_source_prefixes": ["hidden", "uncertainty"],
                    }
                }
            ),
            encoding="utf-8",
        )
        config_path = tmp_path / "experiment.json"
        config_path.write_text(
            json.dumps(
                {
                    "experiment_name": "internal",
                    "method": "counterfactual_internal",
                    "model": {
                        "name": "sshleifer/tiny-gpt2",
                        "feature_config": "configs/debug.yaml",
                    },
                    "detector": {"config": "configs/detector.yaml"},
                    "training_config": str(training_path),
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

    assert config.feature_selection["use_hidden"] is True
    assert config.feature_selection["use_uncertainty"] is True
    assert config.feature_selection["use_direction"] is True
    assert config.feature_selection["hidden_layer_indices"] == [0, 1]
    assert config.feature_selection["direction_source_prefixes"] == ["hidden", "uncertainty"]
