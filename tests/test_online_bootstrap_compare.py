"""Tests for paired online bootstrap comparisons."""

from __future__ import annotations

import numpy as np

from qallmscan.analysis.online_bootstrap_compare import paired_bootstrap_metric_differences


def test_paired_bootstrap_metric_differences_reports_candidate_gain() -> None:
    labels = np.asarray([0, 0, 1, 1, 0, 1], dtype=np.int64)
    baseline = np.asarray([0.2, 0.4, 0.6, 0.7, 0.5, 0.8], dtype=np.float64)
    candidate = np.asarray([0.1, 0.2, 0.8, 0.9, 0.3, 0.95], dtype=np.float64)

    result = paired_bootstrap_metric_differences(
        labels=labels,
        baseline_scores=baseline,
        candidate_scores=candidate,
        num_resamples=100,
        seed=3,
    )

    auroc = result["metrics"]["auroc"]
    assert result["valid_resamples"] > 0
    assert auroc["candidate"] >= auroc["baseline"]
    assert auroc["delta"] >= 0.0
    assert 0.0 <= auroc["prob_delta_gt_0"] <= 1.0




def test_paired_bootstrap_metric_differences_accepts_cluster_units() -> None:
    labels = np.asarray([0, 1, 0, 1], dtype=np.int64)
    baseline = np.asarray([0.3, 0.4, 0.4, 0.5], dtype=np.float64)
    candidate = np.asarray([0.2, 0.8, 0.3, 0.9], dtype=np.float64)
    units = [np.asarray([0, 1], dtype=np.int64), np.asarray([2, 3], dtype=np.int64)]

    result = paired_bootstrap_metric_differences(
        labels=labels,
        baseline_scores=baseline,
        candidate_scores=candidate,
        num_resamples=50,
        seed=9,
        resample_units=units,
    )

    assert result["num_resample_units"] == 2
    assert result["valid_resamples"] == 50
    assert result["metrics"]["auroc"]["candidate"] >= result["metrics"]["auroc"]["baseline"]


def test_paired_bootstrap_metric_differences_validates_cluster_units() -> None:
    try:
        paired_bootstrap_metric_differences(
            labels=np.asarray([0, 1, 0], dtype=np.int64),
            baseline_scores=np.asarray([0.1, 0.9, 0.2], dtype=np.float64),
            candidate_scores=np.asarray([0.2, 0.8, 0.3], dtype=np.float64),
            resample_units=[np.asarray([0, 1], dtype=np.int64)],
        )
    except ValueError as exc:
        assert "cover each answer index" in str(exc)
    else:
        raise AssertionError("Expected ValueError for incomplete cluster units")

def test_paired_bootstrap_metric_differences_validates_shapes() -> None:
    try:
        paired_bootstrap_metric_differences(
            labels=np.asarray([0, 1], dtype=np.int64),
            baseline_scores=np.asarray([0.1], dtype=np.float64),
            candidate_scores=np.asarray([0.2, 0.8], dtype=np.float64),
        )
    except ValueError as exc:
        assert "same shape" in str(exc)
    else:
        raise AssertionError("Expected ValueError for mismatched shapes")
