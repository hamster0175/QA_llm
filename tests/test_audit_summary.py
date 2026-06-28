"""Tests for human audit summary utilities."""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

from qallmscan.analysis.audit_summary import summarize_audit_csv


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = ["dataset", "api_correct", "human_correct", "human_notes", "id"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def test_audit_summary_reports_unlabeled_csv() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        audit_path = tmp_path / "audit.csv"
        _write_csv(audit_path, [{"dataset": "truthfulqa_deepseek_labeled", "api_correct": "True", "human_correct": "", "id": "a"}])

        summary = summarize_audit_csv(audit_csv_path=audit_path, out_json_path=tmp_path / "summary.json")

        assert summary["status"] == "needs_human_labels"
        assert summary["labeled_rows"] == 0
        assert summary["overall"]["agreement"] is None


def test_audit_summary_parses_boolean_forms_and_groups_dataset() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        audit_path = tmp_path / "audit.csv"
        _write_csv(
            audit_path,
            [
                {"dataset": "truthfulqa_deepseek_labeled", "api_correct": "True", "human_correct": "1", "id": "a"},
                {"dataset": "halueval_qa_online", "api_correct": "False", "human_correct": "no", "id": "b"},
                {"dataset": "halueval_qa_online", "api_correct": "True", "human_correct": "false", "human_notes": "too vague", "id": "c"},
            ],
        )

        summary = summarize_audit_csv(
            audit_csv_path=audit_path,
            out_json_path=tmp_path / "summary.json",
            out_csv_path=tmp_path / "summary.csv",
        )

        assert summary["overall"]["agreement"] == 2 / 3
        assert summary["by_dataset"]["truthfulqa"]["agreement"] == 1.0
        assert summary["by_dataset"]["halueval"]["num_disagree"] == 1
        assert summary["disagreement_examples"][0]["human_notes"] == "too vague"
