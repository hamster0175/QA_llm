"""Tests for online generation answer-level analysis helpers."""

from __future__ import annotations

from qallmscan.analysis.online_generation_analysis import (
    _fixed_fpr_alert_metrics,
    _fixed_fpr_token_alert_metrics,
    _metrics_for_groups_at_token_checkpoint,
    _top3_mean,
)


def _group(label: int, scores: list[float]) -> dict[str, object]:
    return {
        "label": label,
        "steps": [
            {
                "score": score,
                "step_index": index + 1,
                "prefix_fraction": (index + 1) / len(scores),
                "lead_tokens": len(scores) - index - 1,
            }
            for index, score in enumerate(scores)
        ],
        "effective_answer_tokens": len(scores),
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


def test_token_checkpoint_metrics_exclude_completed_answers() -> None:
    groups = {
        "short": _group(0, [0.1]),
        "long_correct": _group(0, [0.1, 0.2, 0.3]),
        "long_error": _group(1, [0.8, 0.9, 0.95]),
    }

    metrics = _metrics_for_groups_at_token_checkpoint(groups, _top3_mean, checkpoint=1)

    assert metrics["eligible_answers"] == 2
    assert metrics["coverage"] == 2 / 3
    assert metrics["auroc"] == 1.0


def test_fixed_token_alert_reports_actual_lead_tokens() -> None:
    groups = {
        "neg": _group(0, [0.1, 0.2, 0.3]),
        "pos": _group(1, [0.9, 0.8, 0.7]),
    }

    metrics = _fixed_fpr_token_alert_metrics(
        groups,
        target_fpr=0.0,
        checkpoint=1,
        calibration_groups=None,
    )

    assert metrics["alert_recall"] == 1.0
    assert metrics["avg_alert_step"] == 1.0
    assert metrics["avg_lead_tokens"] == 2.0
