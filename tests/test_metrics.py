"""Metric tests for QA-LLMScan."""

from __future__ import annotations

from qallmscan.evaluation.metrics import (
    compute_binary_metrics_from_scores,
    compute_classification_metrics,
    compute_pair_level_metrics,
    find_best_accuracy_threshold,
    find_best_f1_threshold,
)


def test_compute_classification_metrics_returns_expected_values() -> None:
    """Basic metric computation should produce deterministic results."""
    metrics = compute_classification_metrics(
        y_true=[1, 0, 1, 0],
        y_pred=[1, 0, 0, 0],
    )

    assert metrics.accuracy == 0.75
    assert metrics.precision == 1.0
    assert metrics.recall == 0.5
    assert round(metrics.f1, 4) == 0.6667


def test_compute_binary_metrics_from_scores_is_tie_order_invariant() -> None:
    """AUROC/AUPRC should not depend on input order when scores have ties."""
    labels = [1, 0, 1, 0, 1, 0]
    scores = [0.8, 0.8, 0.5, 0.5, 0.2, 0.2]
    shuffled_labels = [0, 1, 0, 1, 0, 1]
    shuffled_scores = [0.8, 0.8, 0.5, 0.5, 0.2, 0.2]

    metrics = compute_binary_metrics_from_scores(labels, scores)
    shuffled = compute_binary_metrics_from_scores(shuffled_labels, shuffled_scores)

    assert metrics.auroc == shuffled.auroc
    assert metrics.auprc == shuffled.auprc


def test_find_best_f1_threshold_prefers_best_validation_f1() -> None:
    """Threshold tuning should find a threshold with better F1 than 0.5 when possible."""
    threshold, metrics = find_best_f1_threshold(
        y_true=[0, 1, 1, 0],
        y_score=[0.2, 0.31, 0.4, 0.9],
        num_thresholds=11,
    )

    assert round(threshold, 4) == 0.3
    assert round(metrics.f1, 4) == 0.8


def test_find_best_accuracy_threshold_prefers_best_validation_accuracy() -> None:
    """Accuracy threshold tuning should optimize correctness instead of F1."""
    threshold, metrics = find_best_accuracy_threshold(
        y_true=[0, 0, 0, 1],
        y_score=[0.2, 0.3, 0.4, 0.9],
        num_thresholds=11,
    )

    assert round(threshold, 4) == 0.5
    assert metrics.accuracy == 1.0
    assert metrics.f1 == 1.0


def test_compute_pair_level_metrics_checks_incorrect_scores_higher() -> None:
    """Pair-level accuracy should count pairs where incorrect answers score higher."""
    records = [
        {"pair_id": "p1", "pair_label": 0},
        {"pair_id": "p1", "pair_label": 1},
        {"pair_id": "p2", "pair_label": 0},
        {"pair_id": "p2", "pair_label": 1},
    ]

    metrics = compute_pair_level_metrics(records=records, scores=[0.2, 0.8, 0.7, 0.6])

    assert metrics["pair_accuracy"] == 0.5
    assert metrics["num_pairs"] == 2.0
    assert round(metrics["mean_score_margin"], 4) == 0.25
