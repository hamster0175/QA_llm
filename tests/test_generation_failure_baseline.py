"""Tests for post-hoc generation failure baselines."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from qallmscan.analysis.generation_failure_baseline import run_generation_failure_baselines


def test_generation_failure_baseline_marks_output_as_post_hoc() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        generations = root / "generations.jsonl"
        out = root / "result.json"
        rows = [
            {"id": "empty", "generated_answer": "", "api_judge": {"correct": False}},
            {"id": "wrong", "generated_answer": "wrong answer", "api_judge": {"correct": False}},
            {"id": "right", "generated_answer": "right", "api_judge": {"correct": True}},
        ]
        generations.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

        result = run_generation_failure_baselines(generations_path=generations, out_path=out)

        assert result["diagnostic_only"] is True
        assert result["online_eligible"] is False
        assert result["answer_length_counts"]["empty"] == 1
        assert result["baselines"]["oracle_empty_output"]["recall"] == 0.5
