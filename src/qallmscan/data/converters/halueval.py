"""HaluEval raw dataset converter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from qallmscan.data.converters.base import BaseDatasetConverter
from qallmscan.data.schema import QASample


class HaluEvalQAConverter(BaseDatasetConverter):
    """Standardize HaluEval QA rows into paired right/hallucinated samples."""

    dataset_name = "halueval"
    subtype = "qa"
    max_rows: int | None = None

    def load_raw_rows(self) -> list[dict[str, Any]]:
        """Load and optionally cap HaluEval QA raw rows."""
        rows = _load_halueval_rows(self.raw_path)
        if self.max_rows is not None:
            rows = rows[: self.max_rows]
        return rows

    def build_samples(self, rows: list[dict[str, Any]], indices: list[int], split: str) -> list[QASample]:
        """Build paired right/hallucinated samples from selected HaluEval rows."""
        return _rows_to_samples(rows, indices, split)


class HaluEvalQADebugConverter(HaluEvalQAConverter):
    """Small deterministic HaluEval QA converter for smoke experiments."""

    subtype = "qa_debug"
    max_rows = 20


def convert_halueval_qa(
    raw_path: Path,
    processed_dir: Path,
    test_size: float,
    seed: int,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Convert HaluEval QA rows into paired correct/hallucinated QA samples."""
    return HaluEvalQAConverter(raw_path, processed_dir, test_size, seed, overwrite).convert()


def convert_halueval_qa_debug(
    raw_path: Path,
    processed_dir: Path,
    test_size: float,
    seed: int,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Convert a small deterministic HaluEval QA subset for smoke experiments."""
    return HaluEvalQADebugConverter(raw_path, processed_dir, test_size, seed, overwrite).convert()


def _load_halueval_rows(raw_path: Path) -> list[dict[str, Any]]:
    """Load HaluEval rows from JSONL, JSON array, or parquet."""
    suffix = raw_path.suffix.lower()
    if suffix in {".json", ".jsonl"}:
        return _load_json_rows(raw_path)
    if suffix == ".parquet":
        return _load_parquet_rows(raw_path)
    raise ValueError("Unsupported HaluEval raw format. Use .json, .jsonl, or .parquet")


def _load_json_rows(raw_path: Path) -> list[dict[str, Any]]:
    """Load JSONL or JSON-array HaluEval rows."""
    text = raw_path.read_text(encoding="utf-8-sig").strip()
    if not text:
        raise ValueError("HaluEval raw JSON file is empty")
    if text.startswith("["):
        payload = json.loads(text)
        if not isinstance(payload, list):
            raise ValueError("HaluEval JSON array file must contain a list")
        rows = [dict(item) for item in payload if isinstance(item, dict)]
    else:
        rows = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid HaluEval JSON on line {line_number} in {raw_path}") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"HaluEval row on line {line_number} must be a JSON object")
            rows.append(payload)
    return _validate_halueval_rows(rows)


def _load_parquet_rows(raw_path: Path) -> list[dict[str, Any]]:
    """Load HaluEval parquet rows when pandas/pyarrow are installed."""
    try:
        import pandas as pd  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on runtime environment
        raise ImportError("Reading HaluEval parquet requires pandas and pyarrow; use qa_data.json instead.") from exc
    frame = pd.read_parquet(raw_path)
    return _validate_halueval_rows([dict(row) for _, row in frame.iterrows()])


def _validate_halueval_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate HaluEval QA rows and keep only rows with required fields."""
    required = {"knowledge", "question", "right_answer", "hallucinated_answer"}
    valid_rows: list[dict[str, Any]] = []
    for row in rows:
        if required.issubset(row) and all(str(row[field]).strip() for field in required):
            valid_rows.append(row)
    if not valid_rows:
        raise ValueError(f"HaluEval QA data must include non-empty fields: {sorted(required)}")
    return valid_rows


def _rows_to_samples(rows: list[dict[str, Any]], indices: list[int], split: str) -> list[QASample]:
    """Build paired QA-LLMScan samples from HaluEval rows."""
    samples: list[QASample] = []
    for original_idx in indices:
        row = rows[original_idx]
        question = str(row["question"]).strip()
        right_answer = str(row["right_answer"]).strip()
        hallucinated_answer = str(row["hallucinated_answer"]).strip()
        knowledge = str(row.get("knowledge", "")).strip()
        pair_id = f"halueval-qa-{original_idx:05d}"
        base_meta = {
            "split": split,
            "knowledge": knowledge,
            "source": "pminervini/HaluEval",
        }
        samples.append(
            QASample(
                id=f"{pair_id}-right",
                question=question,
                answer=right_answer,
                label=0,
                reference_answers=[right_answer],
                dataset="halueval_qa",
                meta={**base_meta, "pair_id": pair_id, "pair_label": 0, "answer_source": "right_answer"},
            )
        )
        samples.append(
            QASample(
                id=f"{pair_id}-hallucinated",
                question=question,
                answer=hallucinated_answer,
                label=1,
                reference_answers=[right_answer],
                dataset="halueval_qa",
                meta={
                    **base_meta,
                    "pair_id": pair_id,
                    "pair_label": 1,
                    "answer_source": "hallucinated_answer",
                },
            )
        )
    if not samples:
        raise ValueError(f"No usable HaluEval QA samples were produced for split '{split}'")
    return samples
