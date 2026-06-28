"""Tests for online calibration analysis helpers."""

from __future__ import annotations

import numpy as np

from qallmscan.analysis.online_calibration_analysis import (
    _calibration_for_horizon,
    _isotonic_calibrator,
    _platt_calibrator,
    _question_group_dev_split,
)


def _group(label: int, scores: list[float]) -> dict[str, object]:
    return {
        "label": label,
        "question_group_id": f"q{label}",
        "steps": [
            {"score": score, "step_index": index + 1, "prefix_fraction": (index + 1) / len(scores)}
            for index, score in enumerate(scores)
        ],
    }


def test_calibration_for_horizon_outputs_all_methods() -> None:
    calibration_groups = {
        "n0": _group(0, [0.1, 0.2]),
        "n1": _group(0, [0.2, 0.3]),
        "p0": _group(1, [0.6, 0.8]),
        "p1": _group(1, [0.7, 0.9]),
    }
    test_groups = {
        "tn": _group(0, [0.15, 0.25]),
        "tp": _group(1, [0.75, 0.85]),
    }

    result = _calibration_for_horizon(
        calibration_groups=calibration_groups,
        test_groups=test_groups,
        horizon=1.0,
        fixed_fprs=[0.5],
    )

    assert set(result) == {"fixed_threshold", "platt", "isotonic"}
    assert result["fixed_threshold"]["0.50"]["empirical_fpr"] in {0.0, 1.0}
    assert "group_score_metrics" in result["platt"]


def test_platt_and_isotonic_calibrators_return_probabilities() -> None:
    scores = np.asarray([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
    labels = np.asarray([0, 0, 1, 1], dtype=np.int64)

    for calibrator in [_platt_calibrator(scores, labels), _isotonic_calibrator(scores, labels)]:
        values = calibrator.transform(np.asarray([0.15, 0.85], dtype=np.float64))
        assert values.shape == (2,)
        assert np.all(values >= 0.0)
        assert np.all(values <= 1.0)
        assert values[1] >= values[0]


def test_question_group_dev_split_keeps_question_rows_together() -> None:
    records = []
    for question_id, label in [("q0", 0), ("q1", 0), ("q2", 1), ("q3", 1)]:
        for step in [1, 2]:
            records.append(
                {
                    "id": f"{question_id}-{step}",
                    "label": label,
                    "diagnostics": {"online_generation": {"source_question_id": question_id}},
                }
            )

    dev = _question_group_dev_split(records, dev_fraction=0.5, seed=7)
    by_question = {}
    for record in dev:
        by_question.setdefault(record["diagnostics"]["online_generation"]["source_question_id"], []).append(record)

    assert by_question
    assert all(len(rows) == 2 for rows in by_question.values())
