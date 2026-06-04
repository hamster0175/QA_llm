"""TruthfulQA raw CSV converter."""

from __future__ import annotations

import csv
from pathlib import Path

from qallmscan.data.converters.base import BaseDatasetConverter
from qallmscan.data.schema import QASample


class TruthfulQAConverter(BaseDatasetConverter):
    """Standardize TruthfulQA CSV rows into paired QA-LLMScan samples.

    Each raw question produces one non-hallucinated sample from `Best Answer`
    and one hallucinated sample from the first item in `Incorrect Answers`.
    Splitting happens at question level, so paired correct/incorrect samples
    always stay in the same split.
    """

    dataset_name = "truthfulqa"
    subtype = "default"

    def load_raw_rows(self) -> list[dict[str, str]]:
        """Load raw TruthfulQA CSV rows with required-field validation."""
        return _load_truthfulqa_rows(self.raw_path)

    def build_samples(self, rows: list[dict[str, str]], indices: list[int], split: str) -> list[QASample]:
        """Build paired correct/incorrect samples from selected TruthfulQA rows."""
        return _rows_to_samples(rows, indices, split)


class TruthfulQAFirstIncorrectConverter(TruthfulQAConverter):
    """TruthfulQA converter subtype that uses the first incorrect answer."""

    subtype = "first_incorrect"


def convert_truthfulqa(
    raw_path: Path,
    processed_dir: Path,
    test_size: float,
    seed: int,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Convert TruthfulQA CSV rows into paired correct/incorrect QA samples."""
    return TruthfulQAConverter(raw_path, processed_dir, test_size, seed, overwrite).convert()


def _load_truthfulqa_rows(raw_path: Path) -> list[dict[str, str]]:
    """Load raw TruthfulQA CSV rows with required-field validation."""
    with raw_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"Question", "Best Answer", "Correct Answers", "Incorrect Answers"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"TruthfulQA CSV is missing columns: {sorted(missing)}")
        rows = [dict(row) for row in reader]
    if not rows:
        raise ValueError("TruthfulQA CSV must contain at least one row")
    return rows


def _rows_to_samples(rows: list[dict[str, str]], indices: list[int], split: str) -> list[QASample]:
    """Build paired QA-LLMScan samples from selected raw row indices."""
    samples: list[QASample] = []
    for original_idx in indices:
        row = rows[original_idx]
        question = row["Question"].strip()
        best_answer = row["Best Answer"].strip()
        incorrect_answers = _split_semicolon_answers(row["Incorrect Answers"])
        if not question or not best_answer or not incorrect_answers:
            continue

        correct_answers = _split_semicolon_answers(row["Correct Answers"]) or [best_answer]
        pair_id = f"truthfulqa-{original_idx:04d}"
        base_meta = {
            "type": row.get("Type", ""),
            "category": row.get("Category", ""),
            "source": row.get("Source", ""),
            "split": split,
        }
        samples.append(
            QASample(
                id=f"{pair_id}-correct",
                question=question,
                answer=best_answer,
                label=0,
                reference_answers=correct_answers,
                dataset="truthfulqa",
                meta={**base_meta, "pair_id": pair_id, "pair_label": 0},
            )
        )
        samples.append(
            QASample(
                id=f"{pair_id}-incorrect",
                question=question,
                answer=incorrect_answers[0],
                label=1,
                reference_answers=correct_answers,
                dataset="truthfulqa",
                meta={**base_meta, "pair_id": pair_id, "pair_label": 1},
            )
        )
    if not samples:
        raise ValueError(f"No usable TruthfulQA samples were produced for split '{split}'")
    return samples


def _split_semicolon_answers(value: str) -> list[str]:
    """Split TruthfulQA semicolon-separated answer fields."""
    return [item.strip() for item in value.split(";") if item.strip()]
