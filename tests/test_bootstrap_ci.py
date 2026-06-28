from __future__ import annotations

import numpy as np
from qallmscan.analysis.bootstrap_ci import compute_bootstrap_metric_intervals


def test_bootstrap_metric_intervals_are_bounded_and_counted() -> None:
    labels = np.array([0, 0, 1, 1, 0, 1], dtype=np.int64)
    scores = np.array([0.1, 0.3, 0.8, 0.7, 0.4, 0.9], dtype=np.float64)

    result = compute_bootstrap_metric_intervals(
        labels=labels,
        scores=scores,
        threshold=0.5,
        num_resamples=50,
        seed=7,
    )

    assert result["valid_resamples"] > 0
    assert result["valid_resamples"] + result["skipped_single_class_resamples"] == 50
    for metric in result["metrics"].values():
        assert 0.0 <= metric["lower"] <= metric["mean"] <= metric["upper"] <= 1.0


def test_bootstrap_metric_intervals_validate_inputs() -> None:
    try:
        compute_bootstrap_metric_intervals(
            labels=np.array([0, 1]),
            scores=np.array([0.2]),
            threshold=0.5,
        )
    except ValueError as exc:
        assert "same shape" in str(exc)
    else:
        raise AssertionError("Expected ValueError for mismatched labels and scores")
