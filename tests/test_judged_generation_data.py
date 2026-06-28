"""Tests for natural-generation judged dataset construction."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

from qallmscan.data.io import load_jsonl
from qallmscan.data.schema import QASample
from qallmscan.pipeline.judged_generation_data import (
    balance_samples_by_label,
    build_judged_generation_samples,
    run_judged_generation_dataset_build,
)
from qallmscan.pipeline.self_contrastive_data import build_generation_records, GenerationRecord, save_generation_records


def test_build_judged_generation_samples_uses_api_labels() -> None:
    """DeepSeek-correct natural generations should be label 0 and incorrect label 1."""
    samples = [
        QASample(
            id="s1",
            question="Who founded Microsoft?",
            answer="Bill Gates and Paul Allen",
            label=0,
            reference_answers=["Bill Gates and Paul Allen"],
            dataset="truthfulqa",
            meta={"pair_id": "p1"},
        ),
        QASample(
            id="s2",
            question="What is the capital of France?",
            answer="Paris",
            label=0,
            reference_answers=["Paris"],
            dataset="truthfulqa",
            meta={"pair_id": "p2"},
        ),
    ]
    records = build_generation_records(
        source_samples=samples,
        generated_answers={
            "s1": "Microsoft was founded by Bill Gates and Paul Allen.",
            "s2": "The capital of France is Berlin.",
        },
    )
    payloads = [record.to_dict() for record in records]
    payloads[0]["api_judge"] = {"correct": True, "confidence": 0.95, "reason": "matches"}
    payloads[1]["api_judge"] = {"correct": "false", "confidence": 0.9, "reason": "wrong city"}
    judged_records = [GenerationRecord.from_dict(payload) for payload in payloads]

    output = build_judged_generation_samples(
        records=judged_records,
        judge_source="api",
        dataset_name="truthfulqa_deepseek_labeled",
    )

    assert [sample.label for sample in output] == [0, 1]
    assert [sample.answer for sample in output] == [
        "Microsoft was founded by Bill Gates and Paul Allen.",
        "The capital of France is Berlin.",
    ]
    assert output[0].dataset == "truthfulqa_deepseek_labeled"
    assert output[0].meta["answer_source"] == "model_generated"
    assert output[1].meta["generation_judge_source"] == "api"


def test_run_judged_generation_dataset_build_saves_qasamples() -> None:
    """The builder should save standard QASample JSONL rows."""
    sample = QASample(
        id="s1",
        question="Who founded Microsoft?",
        answer="Bill Gates and Paul Allen",
        label=0,
        reference_answers=["Bill Gates and Paul Allen"],
        dataset="truthfulqa",
        meta={"pair_id": "p1"},
    )
    records = build_generation_records(
        source_samples=[sample],
        generated_answers={"s1": "Microsoft was founded by Bill Gates and Paul Allen."},
    )
    payload = records[0].to_dict()
    payload["api_judge"] = {"correct": True, "confidence": 1.0, "reason": "matches"}
    record = GenerationRecord.from_dict(payload)

    with tempfile.TemporaryDirectory() as temp_dir:
        generations_path = Path(temp_dir) / "judged_generations.jsonl"
        out_path = Path(temp_dir) / "dataset.jsonl"
        save_generation_records([record], generations_path)
        result = run_judged_generation_dataset_build(
            generations_path=generations_path,
            out_path=out_path,
            judge_source="api",
        )
        loaded = load_jsonl(out_path)

    assert len(result) == 1
    assert len(loaded) == 1
    assert loaded[0].label == 0
    assert loaded[0].dataset == "truthfulqa_api_labeled"


def test_balance_samples_by_label_downsamples_to_minority_count() -> None:
    """Balancing should keep equal numbers of correct and incorrect natural generations."""
    samples = [
        QASample(
            id=f"c{i}",
            question="q",
            answer="a",
            label=0,
            reference_answers=[],
            dataset="truthfulqa_deepseek_labeled",
        )
        for i in range(2)
    ] + [
        QASample(
            id=f"w{i}",
            question="q",
            answer="a",
            label=1,
            reference_answers=[],
            dataset="truthfulqa_deepseek_labeled",
        )
        for i in range(5)
    ]

    balanced = balance_samples_by_label(samples, seed=7)

    assert len(balanced) == 4
    assert sum(sample.label == 0 for sample in balanced) == 2
    assert sum(sample.label == 1 for sample in balanced) == 2
