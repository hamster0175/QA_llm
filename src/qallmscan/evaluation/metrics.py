"""Evaluation metrics interfaces for QA-LLMScan."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np


@dataclass(slots=True)
class ClassificationMetrics:
    """Container for sample-level evaluation outputs."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    auroc: float = 0.0
    auprc: float = 0.0


def compute_classification_metrics(y_true: list[int], y_pred: list[int]) -> ClassificationMetrics:
    """Compute basic classification metrics for binary predictions."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if not y_true:
        raise ValueError("y_true and y_pred must not be empty")

    total = len(y_true)
    correct = sum(1 for truth, pred in zip(y_true, y_pred) if truth == pred)
    tp = sum(1 for truth, pred in zip(y_true, y_pred) if truth == 1 and pred == 1)
    fp = sum(1 for truth, pred in zip(y_true, y_pred) if truth == 0 and pred == 1)
    fn = sum(1 for truth, pred in zip(y_true, y_pred) if truth == 1 and pred == 0)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return ClassificationMetrics(
        accuracy=correct / total,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def compute_binary_metrics_from_scores(
    y_true: list[int] | np.ndarray,
    y_score: list[float] | np.ndarray,
    threshold: float = 0.5,
) -> ClassificationMetrics:
    """Compute thresholded metrics plus AUROC and AUPRC from binary scores."""
    y_true_array = np.asarray(y_true, dtype=np.int64)
    y_score_array = np.asarray(y_score, dtype=np.float64)
    if y_true_array.shape != y_score_array.shape:
        raise ValueError("y_true and y_score must have the same shape")
    if y_true_array.ndim != 1 or y_true_array.size == 0:
        raise ValueError("y_true and y_score must be non-empty 1D arrays")

    y_pred_array = (y_score_array >= threshold).astype(np.int64)
    base = compute_classification_metrics(y_true_array.tolist(), y_pred_array.tolist())
    return ClassificationMetrics(
        accuracy=base.accuracy,
        precision=base.precision,
        recall=base.recall,
        f1=base.f1,
        auroc=_compute_auroc(y_true_array, y_score_array),
        auprc=_compute_auprc(y_true_array, y_score_array),
    )


def find_best_f1_threshold(
    y_true: list[int] | np.ndarray,
    y_score: list[float] | np.ndarray,
    num_thresholds: int = 101,
) -> tuple[float, ClassificationMetrics]:
    """Find the threshold with the best F1 score on a validation set."""
    return _find_best_threshold(
        y_true=y_true,
        y_score=y_score,
        primary_metric="f1",
        num_thresholds=num_thresholds,
    )


def find_best_accuracy_threshold(
    y_true: list[int] | np.ndarray,
    y_score: list[float] | np.ndarray,
    num_thresholds: int = 101,
) -> tuple[float, ClassificationMetrics]:
    """Find the threshold with the best accuracy on a validation set."""
    return _find_best_threshold(
        y_true=y_true,
        y_score=y_score,
        primary_metric="accuracy",
        num_thresholds=num_thresholds,
    )


def _find_best_threshold(
    y_true: list[int] | np.ndarray,
    y_score: list[float] | np.ndarray,
    primary_metric: str,
    num_thresholds: int,
) -> tuple[float, ClassificationMetrics]:
    """Find a threshold by optimizing one primary metric with stable tie-breakers."""
    y_true_array = np.asarray(y_true, dtype=np.int64)
    y_score_array = np.asarray(y_score, dtype=np.float64)
    if y_true_array.shape != y_score_array.shape:
        raise ValueError("y_true and y_score must have the same shape")
    if y_true_array.ndim != 1 or y_true_array.size == 0:
        raise ValueError("y_true and y_score must be non-empty 1D arrays")
    if num_thresholds <= 1:
        raise ValueError("num_thresholds must be greater than 1")
    if primary_metric not in {"f1", "accuracy"}:
        raise ValueError("primary_metric must be 'f1' or 'accuracy'")

    thresholds = np.linspace(0.0, 1.0, num_thresholds)
    best_threshold = 0.5
    best_metrics = compute_binary_metrics_from_scores(y_true_array, y_score_array, threshold=best_threshold)
    for threshold in thresholds:
        metrics = compute_binary_metrics_from_scores(y_true_array, y_score_array, threshold=float(threshold))
        if _threshold_score(metrics, primary_metric) > _threshold_score(best_metrics, primary_metric):
            best_threshold = float(threshold)
            best_metrics = metrics
    return best_threshold, best_metrics


def _threshold_score(metrics: ClassificationMetrics, primary_metric: str) -> tuple[float, float, float]:
    """Return a comparable threshold score for deterministic tie-breaking."""
    if primary_metric == "f1":
        return (metrics.f1, metrics.accuracy, metrics.recall)
    return (metrics.accuracy, metrics.f1, metrics.recall)


def compute_pair_level_metrics(records: list[dict[str, Any]], scores: list[float] | np.ndarray) -> dict[str, float]:
    """Evaluate whether each paired incorrect answer scores above its correct answer."""
    score_array = np.asarray(scores, dtype=np.float64)
    if len(records) != int(score_array.shape[0]):
        raise ValueError("records and scores must have the same length")

    grouped: dict[str, dict[int, float]] = {}
    for record, score in zip(records, score_array):
        pair_id = record.get("pair_id")
        pair_label = record.get("pair_label")
        if pair_id is None or pair_label is None:
            continue
        grouped.setdefault(str(pair_id), {})[int(pair_label)] = float(score)

    evaluated = 0
    correct = 0
    ties = 0
    margins: list[float] = []
    for values in grouped.values():
        if 0 not in values or 1 not in values:
            continue
        evaluated += 1
        margin = values[1] - values[0]
        margins.append(margin)
        if margin > 0:
            correct += 1
        elif margin == 0:
            ties += 1

    return {
        "pair_accuracy": (correct / evaluated) if evaluated else 0.0,
        "num_pairs": float(evaluated),
        "num_ties": float(ties),
        "mean_score_margin": float(np.mean(margins)) if margins else 0.0,
    }


def _compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute AUROC from binary labels and continuous scores."""
    positives = int((y_true == 1).sum())
    negatives = int((y_true == 0).sum())
    if positives == 0 or negatives == 0:
        return 0.0

    # AUROC is a Mann-Whitney statistic. Average ranks make ties order-invariant,
    # which matters for coarse baselines such as length-only scores.
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(y_score, dtype=np.float64)
    start = 0
    while start < y_score.size:
        end = start + 1
        while end < y_score.size and y_score[order[end]] == y_score[order[start]]:
            end += 1
        average_rank = (start + 1 + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end

    positive_rank_sum = float(ranks[y_true == 1].sum())
    auc = (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)
    return float(auc)


def _compute_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute AUPRC from binary labels and continuous scores."""
    positives = int((y_true == 1).sum())
    if positives == 0:
        return 0.0

    order = np.argsort(-y_score, kind="mergesort")
    sorted_scores = y_score[order]
    y_sorted = y_true[order]
    precision_values = [1.0]
    recall_values = [0.0]
    tp = 0
    fp = 0
    start = 0
    while start < y_sorted.size:
        end = start + 1
        while end < y_sorted.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        labels_at_score = y_sorted[start:end]
        tp += int((labels_at_score == 1).sum())
        fp += int((labels_at_score == 0).sum())
        precision_values.append(tp / max(tp + fp, 1))
        recall_values.append(tp / positives)
        start = end
    precision = np.asarray(precision_values, dtype=np.float64)
    recall = np.asarray(recall_values, dtype=np.float64)
    return _integrate_trapezoid(precision, recall)


def _integrate_trapezoid(y_values: np.ndarray, x_values: np.ndarray) -> float:
    """Integrate a curve across NumPy versions.

    NumPy 2.x removes the long-deprecated `np.trapz` alias, while older
    environments may not expose `np.trapezoid`. Keeping the compatibility shim
    here makes metric computation explicit instead of failing at evaluation time.
    """
    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is not None:
        return float(trapezoid(y_values, x_values))
    return float(np.trapz(y_values, x_values))  # pragma: no cover - NumPy < 2 fallback
