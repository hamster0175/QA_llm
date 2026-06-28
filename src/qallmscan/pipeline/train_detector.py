"""Detector training pipeline for QA-LLMScan feature files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from qallmscan.config import load_config
from qallmscan.detectors.logistic import LogisticRegressionDetector
from qallmscan.detectors.mlp import MLPDetector, infer_input_dim_from_records
from qallmscan.evaluation.metrics import (
    compute_binary_metrics_from_scores,
    compute_pair_level_metrics,
    find_best_accuracy_threshold,
    find_best_f1_threshold,
)
from qallmscan.pipeline.feature_store import load_feature_records
from qallmscan.training.losses import compute_training_loss
from qallmscan.utils.device import resolve_device
from qallmscan.utils.logging import configure_logging, get_logger
from qallmscan.utils.seed import set_global_seed

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for detector training."""
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.train_detector",
        description="Train a hallucination detector from extracted QA-LLMScan features.",
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--dev", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run detector training from the command line."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    run_training(
        config_path=Path(args.config),
        train_features_path=Path(args.features),
        dev_features_path=Path(args.dev),
        out_path=Path(args.out),
        requested_device=args.device,
    )
    return 0


def run_training(
    config_path: Path,
    train_features_path: Path,
    dev_features_path: Path,
    out_path: Path,
    requested_device: str = "auto",
) -> dict[str, float]:
    """Train an MLP detector on extracted features and evaluate on dev."""
    torch = _require_torch()
    config = load_config(config_path)
    set_global_seed(config.seed)
    device = torch.device(resolve_device(requested_device))

    train_records = load_feature_records(train_features_path)
    dev_records = load_feature_records(dev_features_path)
    feature_names = train_records[0]["feature_names"]
    if dev_records and dev_records[0]["feature_names"] != feature_names:
        raise ValueError("Train and dev feature_names must match exactly")

    detector_type = _resolve_detector_type(config.detector_config)
    model_cfg = _resolve_detector_model_config(config.detector_config, detector_type)
    model = _build_detector(
        detector_type=detector_type,
        input_dim=infer_input_dim_from_records(train_records),
        model_cfg=model_cfg,
    ).to(device)

    feature_scaler = _fit_feature_scaler(train_records, config.detector_config)
    train_tensors = _records_to_tensors(train_records, device=device, torch=torch, feature_scaler=feature_scaler)
    dev_tensors = _records_to_tensors(dev_records, device=device, torch=torch, feature_scaler=feature_scaler)

    lr = float(model_cfg.get("lr", 1e-3))
    epochs = int(model_cfg.get("epochs", 20))
    gamma = float(model_cfg.get("ranking_gamma", 0.2))
    ranking_weight = float(model_cfg.get("ranking_weight", 1.0))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(train_tensors["features"])
        loss = compute_training_loss(
            logits=logits,
            labels=train_tensors["labels"],
            pos_weight=model_cfg.get("class_weight"),
            pair_ids=train_tensors["pair_ids"],
            pair_labels=train_tensors["pair_labels"],
            gamma=gamma,
            ranking_weight=ranking_weight,
        )
        loss.backward()
        optimizer.step()
        LOGGER.info("Epoch %d/%d - loss=%.6f", epoch + 1, epochs, float(loss.detach().cpu().item()))

    metrics, best_threshold, best_accuracy_threshold = evaluate_trained_detector(
        model=model,
        tensors=dev_tensors,
        records=dev_records,
        torch=torch,
    )
    _save_checkpoint(
        model=model,
        out_path=out_path,
        feature_names=feature_names,
        config=config.to_dict(),
        metrics=metrics,
        detector_type=detector_type,
        best_threshold=best_threshold,
        best_accuracy_threshold=best_accuracy_threshold,
        torch=torch,
        feature_scaler=feature_scaler,
    )
    LOGGER.info("Dev metrics: %s", metrics)
    return metrics


def evaluate_trained_detector(
    model: Any,
    tensors: dict[str, Any],
    records: list[dict[str, Any]],
    torch: Any,
) -> tuple[dict[str, Any], float, float]:
    """Evaluate a trained detector on feature tensors."""
    model.eval()
    with torch.no_grad():
        logits = model(tensors["features"])
        scores = torch.sigmoid(logits).detach().cpu().numpy()
    labels = tensors["labels"].detach().cpu().numpy()
    metrics = compute_binary_metrics_from_scores(y_true=labels, y_score=scores)
    best_threshold, tuned = find_best_f1_threshold(labels, scores)
    best_accuracy_threshold, accuracy_tuned = find_best_accuracy_threshold(labels, scores)
    return {
        "auroc": metrics.auroc,
        "auprc": metrics.auprc,
        "f1": metrics.f1,
        "accuracy": metrics.accuracy,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "threshold": 0.5,
        "threshold_tuned": {
            "best_threshold": best_threshold,
            "auroc": tuned.auroc,
            "auprc": tuned.auprc,
            "f1": tuned.f1,
            "accuracy": tuned.accuracy,
            "precision": tuned.precision,
            "recall": tuned.recall,
        },
        "threshold_tuned_accuracy": {
            "best_threshold": best_accuracy_threshold,
            "auroc": accuracy_tuned.auroc,
            "auprc": accuracy_tuned.auprc,
            "f1": accuracy_tuned.f1,
            "accuracy": accuracy_tuned.accuracy,
            "precision": accuracy_tuned.precision,
            "recall": accuracy_tuned.recall,
        },
        "pair_level": compute_pair_level_metrics(records, scores),
    }, best_threshold, best_accuracy_threshold


def _records_to_tensors(
    records: list[dict[str, Any]],
    device: Any,
    torch: Any,
    feature_scaler: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert feature records into tensors for training or evaluation."""
    if not records:
        raise ValueError("Feature records must not be empty")
    matrix = np.stack([np.asarray(record["feature_vector"], dtype=np.float32) for record in records], axis=0)
    matrix = _apply_feature_scaler_numpy(matrix, feature_scaler)
    features = torch.tensor(
        matrix,
        dtype=torch.float32,
        device=device,
    )
    labels = torch.tensor([int(record["label"]) for record in records], dtype=torch.float32, device=device)
    pair_ids = [record.get("pair_id") for record in records]
    pair_labels = [record.get("pair_label") for record in records]
    if any(pair_id is not None for pair_id in pair_ids) and any(pair_label is not None for pair_label in pair_labels):
        pair_id_mapping = {pair_id: index for index, pair_id in enumerate(sorted({value for value in pair_ids if value is not None}))}
        pair_id_tensor = torch.tensor(
            [pair_id_mapping.get(pair_id, -1) for pair_id in pair_ids],
            dtype=torch.long,
            device=device,
        )
        pair_label_tensor = torch.tensor(
            [int(value) if value is not None else -1 for value in pair_labels],
            dtype=torch.long,
            device=device,
        )
    else:
        pair_id_tensor = None
        pair_label_tensor = None
    return {
        "features": features,
        "labels": labels,
        "pair_ids": pair_id_tensor,
        "pair_labels": pair_label_tensor,
    }


def _fit_feature_scaler(records: list[dict[str, Any]], detector_config: dict[str, Any]) -> dict[str, Any]:
    """Fit an optional train-set feature standardizer from detector_config."""
    cfg = dict(detector_config.get("feature_scaler", {}))
    enabled = bool(cfg.get("standardize", cfg.get("enabled", False)))
    eps = float(cfg.get("eps", 1e-6))
    if not enabled:
        return {"standardize": False}
    matrix = np.stack([np.asarray(record["feature_vector"], dtype=np.float32) for record in records], axis=0)
    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale = np.where(scale < eps, 1.0, scale)
    return {
        "standardize": True,
        "eps": eps,
        "mean": mean.astype(float).tolist(),
        "scale": scale.astype(float).tolist(),
    }


def _apply_feature_scaler_numpy(matrix: np.ndarray, feature_scaler: dict[str, Any] | None) -> np.ndarray:
    """Apply a checkpoint feature scaler to a feature matrix when present."""
    if not feature_scaler or not bool(feature_scaler.get("standardize", False)):
        return np.asarray(matrix, dtype=np.float32)
    mean = np.asarray(feature_scaler.get("mean"), dtype=np.float32)
    scale = np.asarray(feature_scaler.get("scale"), dtype=np.float32)
    if mean.shape != matrix.shape[1:] or scale.shape != matrix.shape[1:]:
        raise ValueError("Feature scaler shape does not match feature matrix dimension")
    return ((np.asarray(matrix, dtype=np.float32) - mean) / scale).astype(np.float32)


def _save_checkpoint(
    model: Any,
    out_path: Path,
    feature_names: list[str],
    config: dict[str, Any],
    metrics: dict[str, Any],
    detector_type: str,
    best_threshold: float,
    best_accuracy_threshold: float,
    torch: Any,
    feature_scaler: dict[str, Any] | None = None,
) -> None:
    """Save a trained detector checkpoint and sidecar metadata."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "detector_type": detector_type,
        "feature_names": feature_names,
        "config": config,
        "metrics": metrics,
        "best_threshold": best_threshold,
        "best_accuracy_threshold": best_accuracy_threshold,
        "feature_scaler": feature_scaler or {"standardize": False},
    }
    torch.save(checkpoint, out_path)
    (out_path.parent / "feature_names.json").write_text(json.dumps(feature_names, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_path.parent / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_path.parent / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")


def _resolve_detector_type(detector_config: dict[str, Any]) -> str:
    """Resolve which detector architecture to train."""
    detector_type = str(detector_config.get("detector_type", "mlp")).lower().replace("-", "_")
    aliases = {
        "logreg": "logistic_regression",
        "logistic": "logistic_regression",
        "linear": "logistic_regression",
    }
    detector_type = aliases.get(detector_type, detector_type)
    if detector_type not in {"mlp", "logistic_regression"}:
        raise ValueError("detector_config.detector_type must be 'mlp' or 'logistic_regression'")
    return detector_type


def _resolve_detector_model_config(detector_config: dict[str, Any], detector_type: str) -> dict[str, Any]:
    """Return architecture-specific optimization settings."""
    if detector_type == "mlp":
        return dict(detector_config.get("mlp", {}))
    logreg_cfg = dict(detector_config.get("logistic_regression", {}))
    if not logreg_cfg and "mlp" in detector_config:
        # Keep old detector configs usable when switching only detector_type.
        logreg_cfg = dict(detector_config.get("mlp", {}))
    return logreg_cfg


def _build_detector(detector_type: str, input_dim: int, model_cfg: dict[str, Any]) -> Any:
    """Build a detector module from the resolved detector type."""
    if detector_type == "mlp":
        return MLPDetector(
            input_dim=input_dim,
            hidden_dims=[int(value) for value in model_cfg.get("hidden_dims", [128, 64])],
            dropout=float(model_cfg.get("dropout", 0.1)),
            class_weight=model_cfg.get("class_weight"),
        )
    if detector_type == "logistic_regression":
        return LogisticRegressionDetector(
            input_dim=input_dim,
            class_weight=model_cfg.get("class_weight"),
        )
    raise ValueError(f"Unsupported detector_type: {detector_type}")


def _require_torch() -> Any:
    """Import torch or raise a clear runtime error."""
    try:
        import torch  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError("torch is required for detector training.") from exc
    return torch
