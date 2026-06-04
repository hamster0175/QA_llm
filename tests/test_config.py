"""Tests for YAML-backed experiment config loading."""

from __future__ import annotations

import tempfile
from pathlib import Path

from qallmscan.config import ExperimentConfig, load_config


def test_load_config_parses_yaml_fields() -> None:
    """YAML config loading should populate the expected fields."""
    yaml_text = """
model_name: meta-llama/Llama-2-7b-hf
max_length: 512
selected_layers:
  - 8
  - 16
  - 24
feature_output_path: outputs/features/debug.jsonl
detector_config:
  threshold: 0.55
  aggregation: mean
seed: 123
""".strip()

    with tempfile.TemporaryDirectory() as tmp_dir:
        config_path = Path(tmp_dir) / "debug.yaml"
        config_path.write_text(yaml_text, encoding="utf-8")
        config = load_config(config_path)

    assert isinstance(config, ExperimentConfig)
    assert config.model_name == "meta-llama/Llama-2-7b-hf"
    assert config.max_length == 512
    assert config.selected_layers == [8, 16, 24]
    assert config.feature_output_path == Path("outputs/features/debug.jsonl")
    assert config.detector_config == {"threshold": 0.55, "aggregation": "mean"}
    assert config.seed == 123


def test_load_config_requires_selected_layers() -> None:
    """Missing required config fields should raise an error."""
    yaml_text = """
model_name: meta-llama/Llama-2-7b-hf
max_length: 512
feature_output_path: outputs/features/debug.jsonl
detector_config:
  threshold: 0.55
seed: 123
""".strip()

    with tempfile.TemporaryDirectory() as tmp_dir:
        config_path = Path(tmp_dir) / "bad.yaml"
        config_path.write_text(yaml_text, encoding="utf-8")
        try:
            load_config(config_path)
        except ValueError:
            return

    raise AssertionError("load_config should reject YAML without selected_layers")
