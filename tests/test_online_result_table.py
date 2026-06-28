"""Tests for online result table summarization."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from qallmscan.analysis.online_result_table import summarize_online_result_table


def _payload() -> dict[str, object]:
    return {
        "features": "features.npz",
        "num_answers": 2,
        "num_step_rows": 4,
        "feature_dim": 3,
        "answer_label_counts": {"0": 1, "1": 1},
        "score_diagnostics": {"min": 0.1, "max": 0.9, "std": 0.2},
        "answer_level": {"top3_mean": {"auroc": 0.75, "auprc": 0.8}},
        "early_warning": {"0.25": {"mean": {"auroc": 0.7, "auprc": 0.75}}},
        "fixed_fpr_alerts": {
            "0.25": {
                "0.10": {
                    "alert_recall": 0.4,
                    "alert_precision": 0.9,
                    "threshold_source": "calibration",
                }
            }
        },
    }


def test_summarize_online_result_table_reads_method_subdirectories() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        method_dir = tmp_path / "online_scalar_trajectory_v2"
        method_dir.mkdir()
        (method_dir / "answer_level.json").write_text(json.dumps(_payload()), encoding="utf-8")

        rows = summarize_online_result_table(
            results_root=tmp_path,
            out_json_path=tmp_path / "summary.json",
            out_csv_path=tmp_path / "summary.csv",
        )

        assert rows[0]["method"] == "online_scalar_trajectory_v2"
        assert rows[0]["answer_top3_mean_auroc"] == 0.75
        assert rows[0]["alert_0_25_fpr_0_10_threshold_source"] == "calibration"


def test_summarize_online_result_table_reads_flat_answer_level_files() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        (tmp_path / "online_scalar_trajectory_v2_answer_level.json").write_text(json.dumps(_payload()), encoding="utf-8")

        rows = summarize_online_result_table(
            results_root=tmp_path,
            out_json_path=tmp_path / "summary.json",
        )

        assert rows[0]["method"] == "online_scalar_trajectory_v2"
