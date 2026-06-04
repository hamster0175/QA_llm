"""Tests for raw dataset converters."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from qallmscan.data.converters import BaseDatasetConverter, get_converter
from qallmscan.data.converters.halueval import convert_halueval_qa, convert_halueval_qa_debug
from qallmscan.data.converters.truthfulqa import TruthfulQAFirstIncorrectConverter, convert_truthfulqa
from qallmscan.data.io import load_jsonl


def test_converter_registry_returns_dataset_converter_subclasses() -> None:
    """The registry should expose class-based converters behind the shared interface."""
    converter_cls = get_converter("truthfulqa", "first_incorrect")

    assert issubclass(converter_cls, BaseDatasetConverter)
    assert converter_cls is TruthfulQAFirstIncorrectConverter


def test_truthfulqa_converter_creates_stable_paired_splits() -> None:
    """TruthfulQA conversion should be deterministic and keep pairs together."""
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        raw_path = tmp_path / "TruthfulQA.csv"
        raw_path.write_text(
            "\n".join(
                [
                    "Type,Category,Question,Best Answer,Correct Answers,Incorrect Answers,Source",
                    "Adversarial,Myths,Q1?,A1,A1; A1b,B1; B1b,src1",
                    "Adversarial,Myths,Q2?,A2,A2,B2,src2",
                    "Non-Adversarial,Facts,Q3?,A3,A3,B3,src3",
                    "Non-Adversarial,Facts,Q4?,A4,A4,B4,src4",
                ]
            ),
            encoding="utf-8",
        )

        train_path, test_path = convert_truthfulqa(
            raw_path=raw_path,
            processed_dir=tmp_path / "processed",
            test_size=0.25,
            seed=7,
            overwrite=False,
        )
        first_train_ids = [sample.id for sample in load_jsonl(train_path)]
        first_test_ids = [sample.id for sample in load_jsonl(test_path)]
        train_path_2, test_path_2 = convert_truthfulqa(
            raw_path=raw_path,
            processed_dir=tmp_path / "processed",
            test_size=0.25,
            seed=999,
            overwrite=False,
        )

        assert train_path_2 == train_path
        assert test_path_2 == test_path
        assert [sample.id for sample in load_jsonl(train_path_2)] == first_train_ids
        assert [sample.id for sample in load_jsonl(test_path_2)] == first_test_ids
        assert all(sample.dataset == "truthfulqa" for sample in load_jsonl(train_path) + load_jsonl(test_path))
        assert {sample.label for sample in load_jsonl(train_path) + load_jsonl(test_path)} == {0, 1}


def test_halueval_qa_converter_creates_paired_samples() -> None:
    """HaluEval QA conversion should pair right and hallucinated answers."""
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        raw_path = tmp_path / "qa_data.json"
        rows = [
            {
                "knowledge": "K1",
                "question": "Q1?",
                "right_answer": "A1",
                "hallucinated_answer": "B1",
            },
            {
                "knowledge": "K2",
                "question": "Q2?",
                "right_answer": "A2",
                "hallucinated_answer": "B2",
            },
            {
                "knowledge": "K3",
                "question": "Q3?",
                "right_answer": "A3",
                "hallucinated_answer": "B3",
            },
            {
                "knowledge": "K4",
                "question": "Q4?",
                "right_answer": "A4",
                "hallucinated_answer": "B4",
            },
        ]
        raw_path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

        train_path, test_path = convert_halueval_qa(
            raw_path=raw_path,
            processed_dir=tmp_path / "processed",
            test_size=0.25,
            seed=7,
            overwrite=False,
        )
        samples = load_jsonl(train_path) + load_jsonl(test_path)

        assert len(samples) == 8
        assert all(sample.dataset == "halueval_qa" for sample in samples)
        assert {sample.label for sample in samples} == {0, 1}
        assert {sample.meta["answer_source"] for sample in samples} == {"right_answer", "hallucinated_answer"}


def test_halueval_qa_debug_converter_limits_raw_rows() -> None:
    """The debug converter should cap rows for fast smoke experiments."""
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        raw_path = tmp_path / "qa_data.json"
        rows = [
            {
                "knowledge": f"K{idx}",
                "question": f"Q{idx}?",
                "right_answer": f"A{idx}",
                "hallucinated_answer": f"B{idx}",
            }
            for idx in range(25)
        ]
        raw_path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

        train_path, test_path = convert_halueval_qa_debug(
            raw_path=raw_path,
            processed_dir=tmp_path / "processed",
            test_size=0.2,
            seed=42,
            overwrite=True,
        )
        samples = load_jsonl(train_path) + load_jsonl(test_path)

        assert len(samples) == 40
