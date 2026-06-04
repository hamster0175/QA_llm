"""Tests for detector architectures."""

from __future__ import annotations


def test_logistic_regression_detector_returns_one_logit_per_sample() -> None:
    """The linear detector should behave like a binary logistic regression head."""
    try:
        import torch
    except ImportError:
        return

    from qallmscan.detectors.logistic import LogisticRegressionDetector

    model = LogisticRegressionDetector(input_dim=3)
    logits = model(torch.ones((2, 3), dtype=torch.float32))

    assert logits.shape == (2,)


def test_detector_builder_supports_logistic_regression_alias() -> None:
    """Training pipeline detector resolution should accept short logreg aliases."""
    from qallmscan.pipeline.train_detector import _build_detector, _resolve_detector_type

    detector_type = _resolve_detector_type({"detector_type": "logreg"})
    model = _build_detector(detector_type=detector_type, input_dim=2, model_cfg={})

    assert detector_type == "logistic_regression"
    assert hasattr(model, "forward")
