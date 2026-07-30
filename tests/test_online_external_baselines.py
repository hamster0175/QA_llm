"""Tests for strict fixed-token low-confidence trigger baselines."""

from __future__ import annotations

from qallmscan.analysis.online_external_baselines import (
    _fixed_fpr_token_trigger_metrics,
    _token_checkpoint_trigger_metrics,
)


def _group(label: int, values: list[float]) -> dict[str, object]:
    return {
        "label": label,
        "steps": [
            {
                "step_index": index,
                "prefix_fraction": index / len(values),
                "features": {"entropy": value},
            }
            for index, value in enumerate(values, start=1)
        ],
    }


def test_fixed_token_trigger_excludes_completed_answers() -> None:
    groups = {
        "negative": _group(0, [0.1, 0.2, 0.3]),
        "positive": _group(1, [0.8, 0.9, 1.0]),
        "completed": _group(1, [0.7]),
    }

    metrics = _token_checkpoint_trigger_metrics(
        groups=groups,
        scorer=lambda row: row["entropy"],
        checkpoint=1,
    )

    assert metrics["eligible_answers"] == 2
    assert metrics["coverage"] == 2 / 3
    assert metrics["auroc"] == 1.0


def test_fixed_token_trigger_uses_calibration_threshold_and_reports_lead() -> None:
    calibration = {
        "negative-a": _group(0, [0.1, 0.2, 0.3]),
        "negative-b": _group(0, [0.2, 0.3, 0.4]),
        "positive": _group(1, [0.9, 1.0, 1.1]),
    }
    evaluation = {
        "negative": _group(0, [0.1, 0.2, 0.3]),
        "positive": _group(1, [0.9, 1.0, 1.1]),
    }

    metrics = _fixed_fpr_token_trigger_metrics(
        groups=evaluation,
        scorer=lambda row: row["entropy"],
        checkpoint=1,
        target_fpr=0.1,
        calibration_groups=calibration,
    )

    assert metrics["alert_recall"] == 1.0
    assert metrics["empirical_fpr"] == 0.0
    assert metrics["avg_lead_tokens"] == 2.0
