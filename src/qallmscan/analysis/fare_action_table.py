"""Deployment-oriented fixed-token action metrics for FARE checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from qallmscan.pipeline.evaluate_detector import _build_checkpoint_detector, _predict_scores
from qallmscan.pipeline.feature_store import load_feature_records
from qallmscan.pipeline.train_detector import _records_to_tensors, _require_torch
from qallmscan.utils.device import resolve_device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build fixed-FPR FARE intervention metrics at exact token checkpoints.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--features", required=True, help="Test features selected for the checkpoint.")
    parser.add_argument("--calibration-features", required=True, help="Development features selected for the checkpoint.")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--token-checkpoints", nargs="*", type=int, default=[1, 2, 4, 8, 16])
    parser.add_argument("--target-fpr", type=float, default=0.10)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_fare_action_table(
        checkpoint_path=Path(args.checkpoint),
        features_path=Path(args.features),
        calibration_features_path=Path(args.calibration_features),
        out_json=Path(args.out_json),
        out_csv=Path(args.out_csv),
        token_checkpoints=[int(item) for item in args.token_checkpoints],
        target_fpr=float(args.target_fpr),
        requested_device=args.device,
    )
    print(json.dumps({"rows": len(result["rows"]), "target_fpr": result["target_fpr"]}, indent=2))
    return 0


def run_fare_action_table(
    *,
    checkpoint_path: Path,
    features_path: Path,
    calibration_features_path: Path,
    out_json: Path,
    out_csv: Path,
    token_checkpoints: list[int],
    target_fpr: float,
    requested_device: str = "auto",
) -> dict[str, Any]:
    """Calibrate at dev FPR and report intervention consequences on test.

    Evaluation uses the score exactly after token ``k``. Final answer length is
    consulted only after prediction to report the counterfactual lead time, not
    as a detector feature or threshold input.
    """
    if not 0.0 < target_fpr < 1.0:
        raise ValueError("target_fpr must be in (0, 1)")
    checkpoints = sorted({int(value) for value in token_checkpoints})
    if not checkpoints or any(value <= 0 for value in checkpoints):
        raise ValueError("token_checkpoints must be positive")
    test_groups = _score_groups(checkpoint_path, features_path, requested_device=requested_device)
    dev_groups = _score_groups(checkpoint_path, calibration_features_path, requested_device=requested_device)
    rows = [_action_row(test_groups, dev_groups, checkpoint=checkpoint, target_fpr=target_fpr) for checkpoint in checkpoints]
    result = {
        "checkpoint": str(checkpoint_path),
        "features": str(features_path),
        "calibration_features": str(calibration_features_path),
        "target_fpr": target_fpr,
        "protocol": "Threshold is fitted on dev negatives at exact visible token k; test lead time uses final length only after alerting.",
        "rows": rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["token_checkpoint"])
        writer.writeheader()
        writer.writerows(rows)
    return result


def _score_groups(checkpoint_path: Path, features_path: Path, *, requested_device: str) -> dict[str, dict[str, Any]]:
    torch = _require_torch()
    device = resolve_device(requested_device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    records = load_feature_records(features_path)
    if not records:
        raise ValueError(f"No feature records in {features_path}")
    names = records[0]["feature_names"]
    if names != checkpoint["feature_names"]:
        raise ValueError("Checkpoint feature names do not match features")
    detector = _build_checkpoint_detector(
        detector_type=str(checkpoint.get("detector_type", "mlp")),
        input_dim=len(names),
        checkpoint=checkpoint,
    )
    detector.load_state_dict(checkpoint["model_state_dict"])
    detector.to(device)
    detector.eval()
    tensors = _records_to_tensors(records, device=device, torch=torch, feature_scaler=checkpoint.get("feature_scaler"))
    scores = _predict_scores(model=detector, features=tensors["features"], torch=torch)
    groups: dict[str, dict[str, Any]] = {}
    for record, score in zip(records, scores):
        online = dict(record.get("diagnostics", {}).get("online_generation", {}))
        answer_id = str(online.get("source_sample_id") or record.get("pair_id") or record["id"])
        group = groups.setdefault(answer_id, {"label": int(record["label"]), "steps": {}})
        if int(group["label"]) != int(record["label"]):
            raise ValueError(f"Inconsistent final label in answer group {answer_id}")
        step = int(online.get("step_index", 0))
        if step <= 0:
            raise ValueError(f"Missing positive step index for {answer_id}")
        group["steps"][step] = float(score)
    return groups


def _action_row(
    test_groups: dict[str, dict[str, Any]],
    dev_groups: dict[str, dict[str, Any]],
    *,
    checkpoint: int,
    target_fpr: float,
) -> dict[str, Any]:
    eligible_test = {key: value for key, value in test_groups.items() if checkpoint in value["steps"]}
    eligible_dev = {key: value for key, value in dev_groups.items() if checkpoint in value["steps"]}
    dev_negative = np.asarray(
        [float(value["steps"][checkpoint]) for value in eligible_dev.values() if int(value["label"]) == 0],
        dtype=np.float64,
    )
    if dev_negative.size == 0:
        raise ValueError(f"No development negatives at token {checkpoint}")
    threshold = float(np.quantile(dev_negative, 1.0 - target_fpr, method="higher"))
    labels = np.asarray([int(value["label"]) for value in eligible_test.values()], dtype=np.int64)
    scores = np.asarray([float(value["steps"][checkpoint]) for value in eligible_test.values()], dtype=np.float64)
    alerts = scores >= threshold
    positives = labels == 1
    negatives = labels == 0
    alerted_positive = alerts & positives
    alerted_negative = alerts & negatives
    non_alert = ~alerts
    remaining = [max(value["steps"]) - checkpoint for value, alerted, label in zip(eligible_test.values(), alerts, labels) if alerted and label == 1]
    return {
        "token_checkpoint": int(checkpoint),
        "eligible_answers": int(labels.size),
        "eligible_coverage": float(labels.size / max(len(test_groups), 1)),
        "target_fpr": float(target_fpr),
        "threshold": threshold,
        "calibration_empirical_fpr": float(np.mean(dev_negative >= threshold)),
        "empirical_fpr": float(alerted_negative.sum() / max(negatives.sum(), 1)),
        "error_recall": float(alerted_positive.sum() / max(positives.sum(), 1)),
        "alert_precision": float(alerted_positive.sum() / max(alerts.sum(), 1)),
        "alerted_answer_coverage": float(alerts.mean()) if labels.size else 0.0,
        "alerted_incorrect_answers": int(alerted_positive.sum()),
        "average_remaining_tokens_alerted_incorrect": float(np.mean(remaining)) if remaining else 0.0,
        "remaining_answer_error_rate_after_abstain": float((positives & non_alert).sum() / max(non_alert.sum(), 1)),
    }


if __name__ == "__main__":
    raise SystemExit(main())
