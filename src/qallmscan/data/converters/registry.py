"""Registry for raw dataset converters."""

from __future__ import annotations

from pathlib import Path

from qallmscan.data.converters.base import BaseDatasetConverter
from qallmscan.data.converters.halueval import HaluEvalQAConverter, HaluEvalQADebugConverter
from qallmscan.data.converters.truthfulqa import TruthfulQAConverter, TruthfulQAFirstIncorrectConverter

ConverterType = type[BaseDatasetConverter]

_CONVERTERS: dict[tuple[str, str], ConverterType] = {
    HaluEvalQAConverter.key(): HaluEvalQAConverter,
    HaluEvalQADebugConverter.key(): HaluEvalQADebugConverter,
    TruthfulQAConverter.key(): TruthfulQAConverter,
    TruthfulQAFirstIncorrectConverter.key(): TruthfulQAFirstIncorrectConverter,
}


def get_converter(dataset_name: str, subtype: str = "default") -> ConverterType:
    """Return the converter class for a dataset name and subtype."""
    key = (dataset_name.lower(), subtype.lower())
    if key not in _CONVERTERS:
        available = ", ".join(f"{name}/{kind}" for name, kind in sorted(_CONVERTERS))
        raise ValueError(f"Unsupported dataset converter '{dataset_name}/{subtype}'. Available: {available}")
    return _CONVERTERS[key]


def convert_dataset(
    dataset_name: str,
    subtype: str,
    raw_path: Path,
    processed_dir: Path,
    test_size: float,
    seed: int,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Convert a raw dataset into stable train/test QA-LLMScan JSONL files."""
    converter_cls = get_converter(dataset_name=dataset_name, subtype=subtype)
    return converter_cls(raw_path, processed_dir, test_size, seed, overwrite).convert()
