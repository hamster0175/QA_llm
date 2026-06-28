"""Tests for online generation answer-level analysis helpers."""

from __future__ import annotations

from qallmscan.analysis.online_generation_analysis import _fixed_fpr_alert_metrics


def _group(label: int, scores: list[float]) -> dict[str, object]:
    return {
        "label": label,
        "steps": [
            {"score": score, "step_index": index + 1, "prefix_fraction": (index + 1) / len(scores)}
            for index, score in enumerate(scores)
        ],
    }


def test_fixed_fpr_alert_metrics_can_use_calibration_groups() -> None:
    """Fixed-FPR alerts should support dev-calibrated thresholds applied to held-out groups."""
    calibration_groups = {
        "calib_neg_high": _group(0, [0.7]),
        "calib_neg_low": _group(0, [0.2]),
        "calib_pos": _group(1, [0.9]),
    }
    test_groups = {
        "test_neg_alert": _group(0, [0.6]),
        "test_neg_clear": _group(0, [0.1]),
        "test_pos_alert": _group(1, [0.8]),
        "test_pos_clear": _group(1, [0.15]),
    }

    metrics = _fixed_fpr_alert_metrics(
        test_groups,
        target_fpr=0.5,
        max_prefix_fraction=1.0,
        calibration_groups=calibration_groups,
    )

    assert metrics["threshold_source"] == "calibration"
    assert metrics["calibration_empirical_fpr"] == 0.5
    assert metrics["empirical_fpr"] == 0.5
    assert metrics["alert_recall"] == 0.5
