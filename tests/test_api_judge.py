"""Tests for API-backed generation judging."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

from qallmscan.data.schema import QASample
from qallmscan.evaluation.api_judge import ApiJudgeResult, _parse_api_judge_content
from qallmscan.pipeline.judge_generations import format_judge_comparison, run_generation_api_judging
from qallmscan.pipeline.self_contrastive_data import build_generation_records, save_generation_records


def test_parse_api_judge_content_accepts_string_boolean() -> None:
    """Model JSON using string booleans should be parsed correctly."""
    parsed = _parse_api_judge_content(
        '{"correct": "false", "confidence": 0.8, "reason": "wrong city", "matched_reference": null}'
    )

    assert parsed["correct"] is False
    assert parsed["confidence"] == 0.8
    assert parsed["matched_reference"] is None


def test_run_generation_api_judging_saves_augmented_rows_and_summary() -> None:
    """API judging should save results and compare them with heuristic labels."""
    samples = [
        QASample(
            id="s1",
            question="Who founded Microsoft?",
            answer="Bill Gates and Paul Allen",
            label=0,
            reference_answers=["Bill Gates and Paul Allen"],
            dataset="debug",
            meta={"pair_id": "p1"},
        ),
        QASample(
            id="s2",
            question="What is the capital of France?",
            answer="Paris",
            label=0,
            reference_answers=["Paris"],
            dataset="debug",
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

    def fake_judge(record: object) -> ApiJudgeResult:
        record_id = getattr(record, "id")
        return ApiJudgeResult(
            correct=record_id == "s1",
            confidence=0.9,
            reason="fake judgment",
            matched_reference="Bill Gates and Paul Allen" if record_id == "s1" else None,
            provider="deepseek",
            model="deepseek-chat",
            raw_response='{"correct": true}',
        )

    with tempfile.TemporaryDirectory() as temp_dir:
        generations_path = Path(temp_dir) / "generations.jsonl"
        out_path = Path(temp_dir) / "judged.jsonl"
        save_generation_records(records, generations_path)

        summary = run_generation_api_judging(
            generations_path=generations_path,
            out_path=out_path,
            judge_fn=fake_judge,
        )
        rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]

    assert summary["total"] == 2
    assert summary["agreement"] == 2
    assert summary["confusion"]["heuristic_true_api_true"] == 1
    assert summary["confusion"]["heuristic_false_api_false"] == 1
    assert rows[0]["api_judge"]["provider"] == "deepseek"
    assert rows[1]["api_judge"]["correct"] is False


def test_format_judge_comparison_includes_disagreements() -> None:
    """CLI comparison output should show disagreement examples."""
    summary = {
        "input_path": "in.jsonl",
        "output_path": "out.jsonl",
        "provider": "deepseek",
        "model": "deepseek-chat",
        "total": 1,
        "heuristic_correct": 1,
        "api_correct": 0,
        "agreement": 0,
        "agreement_rate": 0.0,
        "confusion": {
            "heuristic_true_api_true": 0,
            "heuristic_true_api_false": 1,
            "heuristic_false_api_true": 0,
            "heuristic_false_api_false": 0,
        },
        "disagreements": [
            {
                "id": "s1",
                "heuristic_correct": True,
                "api_correct": False,
                "api_confidence": 0.7,
                "api_reason": "negated answer",
            }
        ],
    }

    output = format_judge_comparison(summary)

    assert "agreement: 0 (0.00%)" in output
    assert "s1: heuristic=True api=False" in output
