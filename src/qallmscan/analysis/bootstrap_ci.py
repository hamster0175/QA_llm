"""Bootstrap confidence intervals for detector evaluation metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from qallmscan.evaluation.metrics import compute_binary_metrics_from_scores
from qallmscan.pipeline.evaluate_detector import (
    _build_checkpoint_detector,
    _infer_detector_type_from_checkpoint,
    _predict_scores,
)
from qallmscan.pipeline.feature_store import load_feature_records
from qallmscan.pipeline.train_detector import _records_to_tensors, _require_torch
from qallmscan.utils.device import resolve_device
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for bootstrap confidence intervals."""
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.bootstrap_ci",
        description="Compute bootstrap confidence intervals for a detector checkpoint.",
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-resamples", type=int, default=1000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run bootstrap CI analysis from the command line."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    result = run_bootstrap_ci(
        checkpoint_path=Path(args.checkpoint),
        features_path=Path(args.features),
        out_path=Path(args.out),
        requested_device=args.device,
        num_resamples=args.num_resamples,
        confidence=args.confidence,
        seed=args.seed,
    )
    LOGGER.info(
        "Bootstrap CI complete: n=%d, valid_resamples=%d",
        result["num_examples"],
        result["bootstrap"]["default_threshold"]["valid_resamples"],
    )
    return 0


def run_bootstrap_ci(
    checkpoint_path: Path,
    features_path: Path,
    out_path: Path,
    requested_device: str = "auto",
    num_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Load a detector, score a feature file, and write bootstrap CIs."""
    if num_resamples <= 0:
        raise ValueError("num_resamples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")

    torch = _require_torch()
    device = resolve_device(requested_device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    records = load_feature_records(features_path)
    feature_names = records[0]["feature_names"]
    if feature_names != checkpoint["feature_names"]:
        raise ValueError("Checkpoint feature_names do not match the feature file")

    detector_type = str(checkpoint.get("detector_type", _infer_detector_type_from_checkpoint(checkpoint)))
    model = _build_checkpoint_detector(
        detector_type=detector_type,
        input_dim=len(feature_names),
        checkpoint=checkpoint,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    tensors = _records_to_tensors(records, device=device, torch=torch)
    scores = _predict_scores(model=model, features=tensors["features"], torch=torch)
    labels = tensors["labels"].detach().cpu().numpy().astype(np.int64)

    default_threshold = 0.5
    f1_threshold = float(checkpoint.get("best_threshold", default_threshold))
    accuracy_threshold = float(checkpoint.get("best_accuracy_threshold", f1_threshold))

    thresholds = {
        "default_threshold": default_threshold,
        "f1_tuned_threshold": f1_threshold,
        "accuracy_tuned_threshold": accuracy_threshold,
    }
    result = {
        "checkpoint": str(checkpoint_path),
        "features": str(features_path),
        "num_examples": int(labels.size),
        "num_positive": int((labels == 1).sum()),
        "num_negative": int((labels == 0).sum()),
        "num_resamples": int(num_resamples),
        "confidence": float(confidence),
        "seed": int(seed),
        "thresholds": thresholds,
        "baseline": {
            name: _metrics_to_plain_dict(compute_binary_metrics_from_scores(labels, scores, threshold=threshold))
            for name, threshold in thresholds.items()
        },
        "bootstrap": {
            name: compute_bootstrap_metric_intervals(
                labels=labels,
                scores=scores,
                threshold=threshold,
                num_resamples=num_resamples,
                confidence=confidence,
                seed=seed,
            )
            for name, threshold in thresholds.items()
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def compute_bootstrap_metric_intervals(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    num_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute percentile bootstrap intervals for binary metrics."""
    label_array = np.asarray(labels, dtype=np.int64)
    score_array = np.asarray(scores, dtype=np.float64)
    if label_array.shape != score_array.shape:
        raise ValueError("labels and scores must have the same shape")
    if label_array.ndim != 1 or label_array.size == 0:
        raise ValueError("labels and scores must be non-empty 1D arrays")
    if num_resamples <= 0:
        raise ValueError("num_resamples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")

    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {name: [] for name in ["auroc", "auprc", "accuracy", "f1", "precision", "recall"]}
    skipped = 0
    n = int(label_array.size)
    for _ in range(num_resamples):
        indices = rng.integers(0, n, size=n)
        sampled_labels = label_array[indices]
        if len(np.unique(sampled_labels)) < 2:
            skipped += 1
            continue
        metrics = compute_binary_metrics_from_scores(sampled_labels, score_array[indices], threshold=threshold)
        samples["auroc"].append(metrics.auroc)
        samples["auprc"].append(metrics.auprc)
        samples["accuracy"].append(metrics.accuracy)
        samples["f1"].append(metrics.f1)
        samples["precision"].append(metrics.precision)
        samples["recall"].append(metrics.recall)

    return {
        "valid_resamples": int(num_resamples - skipped),
        "skipped_single_class_resamples": int(skipped),
        "metrics": {
            name: _interval(values, confidence=confidence)
            for name, values in samples.items()
        },
    }


def _interval(values: list[float], confidence: float) -> dict[str, float]:
    """Return mean and percentile interval for a metric sample."""
    if not values:
        return {"mean": 0.0, "lower": 0.0, "upper": 0.0}
    array = np.asarray(values, dtype=np.float64)
    alpha = (1.0 - confidence) / 2.0
    return {
        "mean": float(np.mean(array)),
        "lower": float(np.quantile(array, alpha)),
        "upper": float(np.quantile(array, 1.0 - alpha)),
    }


def _metrics_to_plain_dict(metrics: Any) -> dict[str, float]:
    """Convert a ClassificationMetrics object to a JSON-safe dict."""
    return {
        "auroc": float(metrics.auroc),
        "auprc": float(metrics.auprc),
        "accuracy": float(metrics.accuracy),
        "f1": float(metrics.f1),
        "precision": float(metrics.precision),
        "recall": float(metrics.recall),
    }
