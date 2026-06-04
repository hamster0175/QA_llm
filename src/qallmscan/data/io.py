"""JSONL input/output helpers for QA-LLMScan datasets."""

from __future__ import annotations

import json
from pathlib import Path

from qallmscan.data.schema import QASample


def load_jsonl(path: str | Path) -> list[QASample]:
    """Load a JSONL file into a list of validated ``QASample`` objects."""
    dataset_path = Path(path)
    samples: list[QASample] = []

    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} in {dataset_path}") from exc

            try:
                samples.append(QASample.from_dict(payload))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid sample on line {line_number} in {dataset_path}") from exc

    return samples


def save_jsonl(samples: list[QASample], path: str | Path) -> None:
    """Save validated samples to a JSONL file."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for sample in samples:
            handle.write(json.dumps(sample.to_dict(), ensure_ascii=False))
            handle.write("\n")


def validate_dataset(path: str | Path) -> None:
    """Validate that every row in a JSONL file can be loaded as ``QASample``."""
    _ = load_jsonl(path)
