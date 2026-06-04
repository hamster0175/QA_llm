"""YAML-backed experiment configuration for QA-LLMScan."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class ExperimentConfig:
    """Experiment configuration shared by QA-LLMScan pipelines."""

    model_name: str = "debug/mock-model"
    max_length: int = 256
    selected_layers: list[int] = field(default_factory=lambda: [4, 8, 12])
    feature_output_path: Path = Path("outputs/features/debug_features.jsonl")
    detector_config: dict[str, Any] = field(default_factory=dict)
    seed: int = 42

    def __post_init__(self) -> None:
        """Normalize and validate configuration fields."""
        self.feature_output_path = Path(self.feature_output_path)
        self.selected_layers = [int(layer) for layer in self.selected_layers]
        if not self.model_name:
            raise ValueError("model_name must not be empty")
        if self.max_length <= 0:
            raise ValueError("max_length must be positive")
        if not self.selected_layers:
            raise ValueError("selected_layers must not be empty")
        if any(layer < 0 for layer in self.selected_layers):
            raise ValueError("selected_layers must contain non-negative integers")
        if not isinstance(self.detector_config, dict):
            raise ValueError("detector_config must be a dictionary")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentConfig":
        """Create an ``ExperimentConfig`` from a parsed mapping."""
        try:
            return cls(
                model_name=str(data["model_name"]),
                max_length=int(data["max_length"]),
                selected_layers=_coerce_layers(data["selected_layers"]),
                feature_output_path=Path(str(data["feature_output_path"])),
                detector_config=dict(data.get("detector_config", {})),
                seed=int(data.get("seed", 42)),
            )
        except KeyError as exc:
            raise ValueError(f"Missing required config field: {exc.args[0]}") from exc

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        """Load an experiment config from a YAML file."""
        return cls.from_dict(_parse_yaml_file(Path(path)))

    def to_dict(self) -> dict[str, Any]:
        """Convert the config into a serializable dictionary."""
        return {
            "model_name": self.model_name,
            "max_length": self.max_length,
            "selected_layers": list(self.selected_layers),
            "feature_output_path": str(self.feature_output_path),
            "detector_config": dict(self.detector_config),
            "seed": self.seed,
        }


def load_config(path: str | Path) -> ExperimentConfig:
    """Load a YAML experiment configuration from disk."""
    return ExperimentConfig.from_yaml(path)


def _coerce_layers(value: Any) -> list[int]:
    """Normalize the selected layer field."""
    if not isinstance(value, list):
        raise ValueError("selected_layers must be a list")
    return [int(item) for item in value]


def _parse_yaml_file(path: Path) -> dict[str, Any]:
    """Parse a small YAML subset used by local experiment configs."""
    lines = _prepare_yaml_lines(path.read_text(encoding="utf-8"))
    if not lines:
        return {}

    parsed, next_index = _parse_block(lines, start_index=0, indent=0)
    if next_index != len(lines):
        raise ValueError(f"Unexpected trailing YAML content in {path}")
    if not isinstance(parsed, dict):
        raise ValueError("Top-level YAML document must be a mapping")
    return parsed


def _prepare_yaml_lines(text: str) -> list[tuple[int, str]]:
    """Normalize YAML text into indentation-aware logical lines."""
    prepared: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            continue
        stripped = line.lstrip()
        if stripped.startswith("#"):
            continue
        indent = len(line) - len(stripped)
        prepared.append((indent, stripped))
    return prepared


def _parse_block(
    lines: list[tuple[int, str]],
    start_index: int,
    indent: int,
) -> tuple[Any, int]:
    """Parse a mapping or list block at a given indentation level."""
    if start_index >= len(lines):
        raise ValueError("Unexpected end of YAML input")

    _, content = lines[start_index]
    if content.startswith("- "):
        return _parse_list(lines, start_index, indent)
    return _parse_mapping(lines, start_index, indent)


def _parse_mapping(
    lines: list[tuple[int, str]],
    start_index: int,
    indent: int,
) -> tuple[dict[str, Any], int]:
    """Parse an indented mapping block."""
    result: dict[str, Any] = {}
    index = start_index

    while index < len(lines):
        current_indent, content = lines[index]
        if current_indent < indent:
            break
        if current_indent > indent:
            raise ValueError(f"Unexpected indentation before line: {content}")
        if content.startswith("- "):
            break
        if ":" not in content:
            raise ValueError(f"Expected key-value pair, got: {content}")

        key, raw_value = content.split(":", 1)
        key = key.strip()
        value_text = raw_value.strip()
        index += 1

        if value_text:
            result[key] = _parse_scalar(value_text)
            continue

        if index < len(lines) and lines[index][0] > current_indent:
            nested_indent = lines[index][0]
            nested_value, index = _parse_block(lines, index, nested_indent)
            result[key] = nested_value
        else:
            result[key] = None

    return result, index


def _parse_list(
    lines: list[tuple[int, str]],
    start_index: int,
    indent: int,
) -> tuple[list[Any], int]:
    """Parse an indented list block."""
    result: list[Any] = []
    index = start_index

    while index < len(lines):
        current_indent, content = lines[index]
        if current_indent < indent:
            break
        if current_indent > indent:
            raise ValueError(f"Unexpected indentation before line: {content}")
        if not content.startswith("- "):
            break

        item_text = content[2:].strip()
        index += 1

        if item_text:
            result.append(_parse_scalar(item_text))
            continue

        if index < len(lines) and lines[index][0] > current_indent:
            nested_indent = lines[index][0]
            nested_value, index = _parse_block(lines, index, nested_indent)
            result.append(nested_value)
        else:
            result.append(None)

    return result, index


def _parse_scalar(value: str) -> Any:
    """Parse a scalar YAML value used by local config files."""
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"null", "none"}:
        return None

    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part.strip()) for part in inner.split(",")]

    if value.startswith("{") and value.endswith("}"):
        try:
            parsed = ast.literal_eval(value)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"Invalid inline mapping: {value}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"Invalid inline mapping: {value}")
        return parsed

    try:
        return ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return value
