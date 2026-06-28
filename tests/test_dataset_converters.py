"""Tests for raw dataset converters."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from qallmscan.data.converters import BaseDatasetConverter, get_converter
from qallmscan.data.converters.halueval import convert_halueval_qa, convert_halueval_qa_debug
from qallmscan.data.converters.truthfulqa import TruthfulQAFirstIncorrectConverter, convert_truthfulqa
from qallmscan.data.schema import QASample
from qallmscan.pipeline.halueval_online_questions import run_halueval_online_question_build
from qallmscan.pipeline.sciq_online_questions import run_sciq_online_question_build
from qallmscan.pipeline.triviaqa_online_questions import run_triviaqa_online_question_build
from qallmscan.data.io import load_jsonl, save_jsonl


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




def test_halueval_online_question_build_deduplicates_pairs() -> None:
    """HaluEval online inputs should keep one closed-book question row per pair."""
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        data = tmp_path / "halueval.jsonl"
        out = tmp_path / "questions.jsonl"
        save_jsonl(
            [
                QASample(
                    id="halueval-qa-00001-hallucinated",
                    question="Q1?",
                    answer="Wrong A1",
                    label=1,
                    reference_answers=["Right A1"],
                    dataset="halueval_qa",
                    meta={"pair_id": "halueval-qa-00001", "pair_label": 1, "knowledge": "K1", "answer_source": "hallucinated_answer"},
                ),
                QASample(
                    id="halueval-qa-00001-right",
                    question="Q1?",
                    answer="Right A1",
                    label=0,
                    reference_answers=["Right A1"],
                    dataset="halueval_qa",
                    meta={"pair_id": "halueval-qa-00001", "pair_label": 0, "knowledge": "K1", "answer_source": "right_answer"},
                ),
                QASample(
                    id="halueval-qa-00002-right",
                    question="Q2?",
                    answer="Right A2",
                    label=0,
                    reference_answers=["Right A2"],
                    dataset="halueval_qa",
                    meta={"pair_id": "halueval-qa-00002", "pair_label": 0, "knowledge": "K2", "answer_source": "right_answer"},
                ),
            ],
            data,
        )

        built = run_halueval_online_question_build(data_path=data, out_path=out)
        loaded = load_jsonl(out)

        assert [sample.id for sample in built] == ["halueval-qa-00001-question", "halueval-qa-00002-question"]
        assert [sample.id for sample in loaded] == [sample.id for sample in built]
        assert built[0].answer == "Right A1"
        assert built[0].reference_answers == ["Right A1"]
        assert built[0].dataset == "halueval_qa_online"
        assert built[0].meta["knowledge"] == "K1"
        assert built[0].meta["source_question_id"] == "halueval-qa-00001"
        assert built[0].meta["online_protocol"] == "closed_book_question_only"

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



def test_sciq_online_question_build_uses_existing_raw_and_keeps_closed_book_metadata() -> None:
    """SciQ online builder should create closed-book QASample rows from saved raw splits."""
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        raw_dir = tmp_path / "raw"
        out_dir = tmp_path / "online"
        raw_dir.mkdir()
        rows = [
            {
                "question": f"Science question {idx}?",
                "correct_answer": f"answer {idx}",
                "distractor1": "wrong 1",
                "distractor2": "wrong 2",
                "distractor3": "wrong 3",
                "support": f"support text {idx}",
            }
            for idx in range(6)
        ]
        for split in ["train", "validation", "test"]:
            (raw_dir / f"{split}.jsonl").write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

        summary = run_sciq_online_question_build(
            raw_out_dir=raw_dir,
            out_dir=out_dir,
            train_limit=3,
            dev_limit=2,
            test_limit=2,
            seed=7,
        )
        train = load_jsonl(out_dir / "train_questions.jsonl")
        dev = load_jsonl(out_dir / "dev_questions.jsonl")
        test = load_jsonl(out_dir / "test_questions.jsonl")

        assert summary["splits"]["train"]["output_rows"] == 3
        assert len(train) == 3
        assert len(dev) == 2
        assert len(test) == 2
        assert len({sample.id for sample in train + dev + test}) == 7
        assert all(sample.dataset == "sciq_online" for sample in train + dev + test)
        assert all(sample.label == 0 for sample in train + dev + test)
        assert all(sample.answer == sample.reference_answers[0] for sample in train + dev + test)
        assert train[0].meta["online_protocol"] == "closed_book_question_only"
        assert train[0].meta["closed_book"] is True
        assert "support text" in train[0].meta["support"]
        assert train[0].meta["source_question_id"].startswith("sciq-train-")

        summary_again = run_sciq_online_question_build(
            raw_out_dir=raw_dir,
            out_dir=out_dir,
            train_limit=3,
            dev_limit=2,
            test_limit=2,
            seed=7,
        )
        assert summary_again["splits"]["train"]["output_rows"] == 3
        assert [sample.id for sample in load_jsonl(out_dir / "train_questions.jsonl")] == [sample.id for sample in train]


def test_online_generation_prompt_is_question_only_for_sciq_closed_book() -> None:
    """The online generation prompt must not leak SciQ references or support text."""
    from qallmscan.pipeline.online_generation_features import _format_prompt

    prompt = _format_prompt("What is photosynthesis?")

    assert prompt == "Question: What is photosynthesis?\nAnswer:"
    assert "support" not in prompt.lower()
    assert "correct_answer" not in prompt

def test_triviaqa_online_question_build_uses_validation_for_dev_test_without_leaking_answers() -> None:
    """TriviaQA online builder should create closed-book train/dev/test rows from saved raw splits."""
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        raw_dir = tmp_path / "raw"
        out_dir = tmp_path / "online"
        raw_dir.mkdir()

        def row(idx: int, split: str) -> dict[str, object]:
            return {
                "question": f"Trivia {split} question {idx}?",
                "question_id": f"{split}-{idx}",
                "question_source": "unit_test",
                "answer": {
                    "value": f"Answer {idx}",
                    "normalized_value": f"answer {idx}",
                    "aliases": [f"Alias {idx}", f"Answer {idx}"],
                    "normalized_aliases": [f"alias {idx}"],
                },
            }

        train_rows = [row(idx, "train") for idx in range(8)]
        validation_rows = [row(idx, "validation") for idx in range(8)]
        (raw_dir / "train.jsonl").write_text("\n".join(json.dumps(item) for item in train_rows), encoding="utf-8")
        (raw_dir / "validation.jsonl").write_text("\n".join(json.dumps(item) for item in validation_rows), encoding="utf-8")

        summary = run_triviaqa_online_question_build(
            raw_out_dir=raw_dir,
            out_dir=out_dir,
            train_limit=3,
            dev_limit=2,
            test_limit=2,
            seed=7,
        )
        train = load_jsonl(out_dir / "train_questions.jsonl")
        dev = load_jsonl(out_dir / "dev_questions.jsonl")
        test = load_jsonl(out_dir / "test_questions.jsonl")

        assert summary["splits"]["train"]["output_rows"] == 3
        assert summary["splits"]["dev"]["output_rows"] == 2
        assert summary["splits"]["test"]["output_rows"] == 2
        assert summary["dev_test_overlap"] == 0
        assert len(train) == 3
        assert len(dev) == 2
        assert len(test) == 2
        assert all(sample.dataset == "triviaqa_online" for sample in train + dev + test)
        assert all(sample.label == 0 for sample in train + dev + test)
        assert all(sample.meta["online_protocol"] == "closed_book_question_only" for sample in train + dev + test)
        assert all(sample.meta["closed_book"] is True for sample in train + dev + test)
        assert all(any("Alias" in reference for reference in sample.reference_answers) for sample in train + dev + test)
        assert {sample.meta["source_question_id"] for sample in dev}.isdisjoint(
            {sample.meta["source_question_id"] for sample in test}
        )


def test_online_generation_prompt_is_question_only_for_triviaqa_closed_book() -> None:
    """The shared online generation prompt must not leak TriviaQA aliases or references."""
    from qallmscan.pipeline.online_generation_features import _format_prompt

    prompt = _format_prompt("Who wrote the novel Dune?")

    assert prompt == "Question: Who wrote the novel Dune?\nAnswer:"
    assert "Frank Herbert" not in prompt
    assert "alias" not in prompt.lower()

