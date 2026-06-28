"""Detector evaluation pipeline for QA-LLMScan feature files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from qallmscan.evaluation.metrics import compute_binary_metrics_from_scores, compute_pair_level_metrics
from qallmscan.pipeline.feature_store import load_feature_records
from qallmscan.pipeline.train_detector import _records_to_tensors, _require_torch
from qallmscan.utils.device import resolve_device
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for detector evaluation."""
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.evaluate_detector",
        description="Evaluate a trained detector on QA-LLMScan features.",
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run detector evaluation from the command line."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    metrics = run_evaluation(
        checkpoint_path=Path(args.checkpoint),
        features_path=Path(args.features),
        out_path=Path(args.out) if args.out else None,
        requested_device=args.device,
    )
    LOGGER.info("Evaluation metrics: %s", metrics["overall"])
    return 0


def run_evaluation(
    checkpoint_path: Path,
    features_path: Path,
    out_path: Path | None = None,
    requested_device: str = "auto",
) -> dict[str, Any]:
    """Evaluate a saved detector checkpoint on test features."""
    torch = _require_torch()
    checkpoint = torch.load(checkpoint_path, map_location=resolve_device(requested_device))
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
    model.to(resolve_device(requested_device))
    model.eval()

    tensors = _records_to_tensors(records, device=resolve_device(requested_device), torch=torch, feature_scaler=checkpoint.get("feature_scaler"))
    scores = _predict_scores(model=model, features=tensors["features"], torch=torch)
    labels = tensors["labels"].detach().cpu().numpy()
    threshold = float(checkpoint.get("best_threshold", 0.5))
    accuracy_threshold = float(checkpoint.get("best_accuracy_threshold", threshold))
    overall = compute_binary_metrics_from_scores(labels, scores)
    threshold_tuned = compute_binary_metrics_from_scores(labels, scores, threshold=threshold)
    threshold_tuned_accuracy = compute_binary_metrics_from_scores(labels, scores, threshold=accuracy_threshold)
    by_dataset = _group_metrics_by_dataset(records=records, scores=scores)
    result = {
        "overall": _metrics_to_dict(overall, threshold=0.5),
        "threshold_tuned": _metrics_to_dict(threshold_tuned, threshold=threshold),
        "threshold_tuned_accuracy": _metrics_to_dict(threshold_tuned_accuracy, threshold=accuracy_threshold),
        "pair_level": compute_pair_level_metrics(records, scores),
        "score_diagnostics": _score_diagnostics(scores=scores, labels=labels),
        "feature_importance": _compute_permutation_importance(
            model=model,
            tensors=tensors,
            labels=labels,
            feature_names=feature_names,
            torch=torch,
        ),
        "by_dataset": by_dataset,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _score_diagnostics(*, scores: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Summarize detector score distribution to catch saturated checkpoints."""
    flat_scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    flat_labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    by_label: dict[str, dict[str, float]] = {}
    for label in sorted(set(int(value) for value in flat_labels.tolist())):
        values = flat_scores[flat_labels == label]
        by_label[str(label)] = {
            "count": int(values.size),
            "mean": float(values.mean()) if values.size else 0.0,
            "std": float(values.std()) if values.size else 0.0,
        }
    return {
        "min": float(flat_scores.min()),
        "max": float(flat_scores.max()),
        "mean": float(flat_scores.mean()),
        "std": float(flat_scores.std()),
        "unique_rounded_6": int(len(set(np.round(flat_scores, 6).tolist()))),
        "all_scores_ge_0_5": bool(np.all(flat_scores >= 0.5)),
        "all_scores_le_0_5": bool(np.all(flat_scores <= 0.5)),
        "by_label": by_label,
    }


def _group_metrics_by_dataset(records: list[dict[str, Any]], scores: np.ndarray) -> dict[str, dict[str, float]]:
    """Compute grouped metrics for each dataset name."""
    grouped: dict[str, list[tuple[int, float]]] = {}
    for record, score in zip(records, scores):
        grouped.setdefault(str(record["dataset"]), []).append((int(record["label"]), float(score)))

    metrics_by_dataset: dict[str, dict[str, float]] = {}
    for dataset_name, values in grouped.items():
        labels = [label for label, _ in values]
        dataset_scores = [score for _, score in values]
        metrics = compute_binary_metrics_from_scores(labels, dataset_scores)
        metrics_by_dataset[dataset_name] = _metrics_to_dict(metrics, threshold=0.5)
    return metrics_by_dataset


def _metrics_to_dict(metrics: Any, threshold: float) -> dict[str, float]:
    """Serialize metric dataclasses into JSON-friendly dictionaries."""
    return {
        "auroc": metrics.auroc,
        "auprc": metrics.auprc,
        "f1": metrics.f1,
        "accuracy": metrics.accuracy,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "threshold": float(threshold),
    }


def _predict_scores(model: Any, features: Any, torch: Any) -> np.ndarray:
    """Predict hallucination probabilities for a feature tensor."""
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(features)).detach().cpu().numpy()


def _compute_permutation_importance(
    model: Any,
    tensors: dict[str, Any],
    labels: np.ndarray,
    feature_names: list[str],
    torch: Any,
) -> dict[str, Any]:
    """Estimate feature importance by AUROC drop after deterministic shuffling."""
    baseline_scores = _predict_scores(model=model, features=tensors["features"], torch=torch)
    baseline = compute_binary_metrics_from_scores(labels, baseline_scores).auroc
    features_np = tensors["features"].detach().cpu().numpy()
    rng = np.random.default_rng(42)

    by_feature: dict[str, float] = {}
    for index, feature_name in enumerate(feature_names):
        permuted = features_np.copy()
        permuted[:, index] = rng.permutation(permuted[:, index])
        scores = _predict_scores(
            model=model,
            features=torch.tensor(permuted, dtype=tensors["features"].dtype, device=tensors["features"].device),
            torch=torch,
        )
        by_feature[feature_name] = float(baseline - compute_binary_metrics_from_scores(labels, scores).auroc)

    by_group: dict[str, float] = {}
    for group in sorted({name.split(".", 1)[0] for name in feature_names}):
        indices = [index for index, name in enumerate(feature_names) if name.startswith(f"{group}.")]
        permuted = features_np.copy()
        for index in indices:
            permuted[:, index] = rng.permutation(permuted[:, index])
        scores = _predict_scores(
            model=model,
            features=torch.tensor(permuted, dtype=tensors["features"].dtype, device=tensors["features"].device),
            torch=torch,
        )
        by_group[group] = float(baseline - compute_binary_metrics_from_scores(labels, scores).auroc)

    return {
        "baseline_auroc": float(baseline),
        "by_feature": dict(sorted(by_feature.items(), key=lambda item: item[1], reverse=True)),
        "by_group": dict(sorted(by_group.items(), key=lambda item: item[1], reverse=True)),
    }


def _infer_hidden_dims_from_state_dict(state_dict: dict[str, Any]) -> list[int]:
    """Infer hidden layer sizes from a saved sequential MLP state dict."""
    hidden_dims: list[int] = []
    for key, value in state_dict.items():
        if not key.endswith(".weight"):
            continue
        if value.ndim != 2:
            continue
        hidden_dims.append(int(value.shape[0]))
    return hidden_dims[:-1]


def _infer_detector_type_from_checkpoint(checkpoint: dict[str, Any]) -> str:
    """Infer detector type for checkpoints saved before detector_type existed."""
    state_dict = checkpoint["model_state_dict"]
    if any(str(key).startswith("linear.") for key in state_dict):
        return "logistic_regression"
    return "mlp"


def _build_checkpoint_detector(detector_type: str, input_dim: int, checkpoint: dict[str, Any]) -> Any:
    """Rebuild the saved detector architecture for evaluation."""
    normalized = detector_type.lower().replace("-", "_")
    if normalized == "mlp":
        model_cfg = dict(checkpoint.get("config", {}).get("detector_config", {}).get("mlp", {}))
        hidden_dims = [
            int(value)
            for value in model_cfg.get("hidden_dims", _infer_hidden_dims_from_state_dict(checkpoint["model_state_dict"]))
        ]
        dropout = float(model_cfg.get("dropout", 0.0))
        from qallmscan.detectors.mlp import MLPDetector

        return MLPDetector(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
            class_weight=None,
        )
    if normalized == "logistic_regression":
        from qallmscan.detectors.logistic import LogisticRegressionDetector

        return LogisticRegressionDetector(input_dim=input_dim, class_weight=None)
    raise ValueError(f"Unsupported detector_type in checkpoint: {detector_type}")
