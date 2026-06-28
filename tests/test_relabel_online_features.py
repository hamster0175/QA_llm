from __future__ import annotations

import json
from pathlib import Path
import tempfile

import numpy as np

from qallmscan.pipeline.feature_store import load_feature_records, save_feature_records
from qallmscan.pipeline.relabel_online_features import run_online_feature_relabeling


def test_run_online_feature_relabeling_applies_api_final_answer_labels() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        features = temp_path / "online.npz"
        judged = temp_path / "judged.jsonl"
        out = temp_path / "relabeled.npz"
        save_feature_records(
            [
                _record("online-s1-step-001", "s1", 0),
                _record("online-s1-step-002", "s1", 0),
                _record("online-s2-step-001", "s2", 1),
            ],
            features,
        )
        judged.write_text(
            "\n".join(
                [
                    json.dumps({"id": "s1", "api_judge": {"correct": False}}),
                    json.dumps({"id": "s2", "api_judge": {"correct": True}}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        summary = run_online_feature_relabeling(
            features_path=features,
            judged_generations_path=judged,
            out_path=out,
            require_all=True,
        )
        rows = load_feature_records(out)

    assert summary["changed_rows"] == 3
    assert [row["label"] for row in rows] == [1, 1, 0]
    assert rows[0]["diagnostics"]["online_generation"]["api_correct"] is False


def _record(record_id: str, source_id: str, label: int) -> dict:
    return {
        "id": record_id,
        "label": label,
        "dataset": "online",
        "feature_vector": np.array([1.0, 2.0]),
        "feature_names": ["online.step_index", "online.last_token_nll"],
        "diagnostics": {
            "online_generation": {
                "source_sample_id": source_id,
            }
        },
    }
