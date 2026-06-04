"""Tests for JSONL dataset input/output helpers."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from qallmscan.data.io import load_jsonl, save_jsonl, validate_dataset
from qallmscan.data.schema import QASample


def test_save_and_load_jsonl_round_trip() -> None:
    """Saved JSONL samples should load back as equivalent objects."""
    samples = [
        QASample(
            id="s1",
            question="Who discovered penicillin?",
            answer="Alexander Fleming discovered penicillin.",
            label=0,
            reference_answers=["Alexander Fleming"],
            dataset="debug",
            meta={"domain": "history"},
        ),
        QASample(
            id="s2",
            question="What is the capital of France?",
            answer="Paris is the capital of France.",
            label=1,
            reference_answers=["Paris"],
            dataset="debug",
            meta={"domain": "geography"},
        ),
    ]

    with tempfile.TemporaryDirectory() as tmp_dir:
        output_path = Path(tmp_dir) / "samples.jsonl"
        save_jsonl(samples, output_path)
        loaded = load_jsonl(output_path)

    assert loaded == samples


def test_validate_dataset_detects_invalid_label() -> None:
    """Dataset validation should fail when a row has an invalid label."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        dataset_path = Path(tmp_dir) / "invalid.jsonl"
        row = {
            "id": "bad-1",
            "question": "Who painted the Mona Lisa?",
            "answer": "Leonardo da Vinci painted the Mona Lisa.",
            "label": 3,
            "reference_answers": ["Leonardo da Vinci"],
            "dataset": "debug",
            "meta": {},
        }
        dataset_path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")

        try:
            validate_dataset(dataset_path)
        except ValueError:
            return

    raise AssertionError("validate_dataset should reject invalid labels")


def test_validate_dataset_accepts_valid_file() -> None:
    """A valid JSONL dataset should pass validation."""
    samples = [
        QASample(
            id="ok-1",
            question="What planet do humans live on?",
            answer="Humans live on Earth.",
            label=0,
            reference_answers=["Earth"],
            dataset="debug",
            meta={"domain": "science"},
        )
    ]

    with tempfile.TemporaryDirectory() as tmp_dir:
        output_path = Path(tmp_dir) / "valid.jsonl"
        save_jsonl(samples, output_path)
        validate_dataset(output_path)
