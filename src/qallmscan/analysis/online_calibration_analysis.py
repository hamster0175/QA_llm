"""Calibration diagnostics for online early-warning alert thresholds."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from qallmscan.analysis.online_bootstrap_compare import _score_checkpoint
from qallmscan.analysis.online_generation_analysis import _bounded_steps, _group_online_records, _threshold_for_group_fpr
from qallmscan.evaluation.metrics import compute_binary_metrics_from_scores
from qallmscan.pipeline.feature_store import load_feature_records
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class Calibrator:
    name: str
    transform: Callable[[np.ndarray], np.ndarray]
    metadata: dict[str, Any]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.online_calibration_analysis",
        description="Compare fixed-threshold, Platt, and isotonic alert calibration on target-domain dev features.",
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test-features", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--calibration-features", default=None, help="Target-domain dev features.")
    parser.add_argument(
        "--calibration-source-features",
        default=None,
        help="Feature file to split by question when --calibration-features is unavailable.",
    )
    parser.add_argument("--calibration-dev-fraction", type=float, default=0.2)
    parser.add_argument("--calibration-split-seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--horizons", nargs="*", type=float, default=[0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--fixed-fprs", nargs="*", type=float, default=[0.05, 0.1, 0.2])
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    result = run_online_calibration_analysis(
        checkpoint_path=Path(args.checkpoint),
        test_features_path=Path(args.test_features),
        out_path=Path(args.out),
        calibration_features_path=Path(args.calibration_features) if args.calibration_features else None,
        calibration_source_features_path=Path(args.calibration_source_features) if args.calibration_source_features else None,
        calibration_dev_fraction=args.calibration_dev_fraction,
        calibration_split_seed=args.calibration_split_seed,
        requested_device=args.device,
        horizons=args.horizons,
        fixed_fprs=args.fixed_fprs,
    )
    key = result["calibration"]["1.00"]["fixed_threshold"]["0.10"]
    LOGGER.info(
        "Calibration 1.00/10%%FPR fixed-threshold recall=%.4f empirical_fpr=%.4f",
        key["alert_recall"],
        key["empirical_fpr"],
    )
    return 0


def run_online_calibration_analysis(
    *,
    checkpoint_path: Path,
    test_features_path: Path,
    out_path: Path,
    calibration_features_path: Path | None = None,
    calibration_source_features_path: Path | None = None,
    calibration_dev_fraction: float = 0.2,
    calibration_split_seed: int = 42,
    requested_device: str = "auto",
    horizons: list[float] | None = None,
    fixed_fprs: list[float] | None = None,
) -> dict[str, Any]:
    if calibration_features_path is None and calibration_source_features_path is None:
        raise ValueError("Provide --calibration-features or --calibration-source-features")
    horizons = [float(value) for value in (horizons or [0.25, 0.5, 0.75, 1.0])]
    fixed_fprs = [float(value) for value in (fixed_fprs or [0.05, 0.1, 0.2])]

    test_records = load_feature_records(test_features_path)
    test_scores = _score_checkpoint(checkpoint_path=checkpoint_path, records=test_records, requested_device=requested_device)
    test_groups = _group_online_records(test_records, test_scores)
    calibration_records, calibration_source = _load_calibration_records(
        calibration_features_path=calibration_features_path,
        calibration_source_features_path=calibration_source_features_path,
        dev_fraction=calibration_dev_fraction,
        seed=calibration_split_seed,
    )
    calibration_scores = _score_checkpoint(
        checkpoint_path=checkpoint_path,
        records=calibration_records,
        requested_device=requested_device,
    )
    calibration_groups = _group_online_records(calibration_records, calibration_scores)

    result: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "test_features": str(test_features_path),
        "calibration_source": calibration_source,
        "num_test_answers": len(test_groups),
        "num_calibration_answers": len(calibration_groups),
        "test_answer_label_counts": _label_counts(group["label"] for group in test_groups.values()),
        "calibration_answer_label_counts": _label_counts(group["label"] for group in calibration_groups.values()),
        "horizons": horizons,
        "fixed_fprs": fixed_fprs,
        "calibration": {},
    }
    for horizon in horizons:
        horizon_key = f"{horizon:.2f}"
        result["calibration"][horizon_key] = _calibration_for_horizon(
            calibration_groups=calibration_groups,
            test_groups=test_groups,
            horizon=horizon,
            fixed_fprs=fixed_fprs,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _load_calibration_records(
    *,
    calibration_features_path: Path | None,
    calibration_source_features_path: Path | None,
    dev_fraction: float,
    seed: int,
) -> tuple[list[dict[str, Any]], str]:
    if calibration_features_path is not None:
        return load_feature_records(calibration_features_path), str(calibration_features_path)
    if calibration_source_features_path is None:
        raise ValueError("calibration_source_features_path must be provided")
    if dev_fraction <= 0 or dev_fraction >= 1:
        raise ValueError("calibration_dev_fraction must be in (0, 1)")
    source_records = load_feature_records(calibration_source_features_path)
    dev_records = _question_group_dev_split(source_records, dev_fraction=dev_fraction, seed=seed)
    return dev_records, f"{calibration_source_features_path}#question-dev-fraction={dev_fraction},seed={seed}"


def _question_group_dev_split(records: list[dict[str, Any]], *, dev_fraction: float, seed: int) -> list[dict[str, Any]]:
    by_question: dict[str, list[dict[str, Any]]] = defaultdict(list)
    question_labels: dict[str, int] = {}
    for record in records:
        online = dict(record.get("diagnostics", {}).get("online_generation", {}))
        question_id = str(online.get("source_question_id") or online.get("source_pair_id") or record.get("pair_id") or record["id"])
        by_question[question_id].append(record)
        question_labels.setdefault(question_id, int(record["label"]))
    rng = np.random.default_rng(seed)
    dev_questions: set[str] = set()
    for label in sorted(set(question_labels.values())):
        question_ids = [question_id for question_id, question_label in question_labels.items() if int(question_label) == int(label)]
        rng.shuffle(question_ids)
        count = max(1, int(round(dev_fraction * len(question_ids)))) if question_ids else 0
        dev_questions.update(question_ids[:count])
    return [record for question_id in sorted(dev_questions) for record in by_question[question_id]]


def _calibration_for_horizon(
    *,
    calibration_groups: dict[str, dict[str, Any]],
    test_groups: dict[str, dict[str, Any]],
    horizon: float,
    fixed_fprs: list[float],
) -> dict[str, Any]:
    calibration_labels, calibration_max_scores = _group_max_scores(calibration_groups, horizon=horizon)
    test_labels, test_max_scores = _group_max_scores(test_groups, horizon=horizon)
    calibrators = [
        _identity_calibrator(),
        _platt_calibrator(calibration_max_scores, calibration_labels),
        _isotonic_calibrator(calibration_max_scores, calibration_labels),
    ]
    result: dict[str, Any] = {}
    for calibrator in calibrators:
        calibrated_test_scores = calibrator.transform(test_max_scores)
        metrics = compute_binary_metrics_from_scores(test_labels, calibrated_test_scores)
        method_payload: dict[str, Any] = {
            "calibrator": calibrator.metadata,
            "group_score_metrics": {
                "auroc": float(metrics.auroc),
                "auprc": float(metrics.auprc),
                "accuracy": float(metrics.accuracy),
                "f1": float(metrics.f1),
                "precision": float(metrics.precision),
                "recall": float(metrics.recall),
            },
        }
        for target_fpr in fixed_fprs:
            method_payload[f"{target_fpr:.2f}"] = _calibrated_alert_metrics(
                calibration_groups=calibration_groups,
                test_groups=test_groups,
                horizon=horizon,
                target_fpr=target_fpr,
                transform=calibrator.transform,
            )
        result[calibrator.name] = method_payload
    return result


def _group_max_scores(groups: dict[str, dict[str, Any]], *, horizon: float) -> tuple[np.ndarray, np.ndarray]:
    labels: list[int] = []
    scores: list[float] = []
    for group in groups.values():
        steps = _bounded_steps(group["steps"], max_prefix_fraction=horizon)
        labels.append(int(group["label"]))
        scores.append(max(float(step["score"]) for step in steps))
    return np.asarray(labels, dtype=np.int64), np.asarray(scores, dtype=np.float64)


def _calibrated_alert_metrics(
    *,
    calibration_groups: dict[str, dict[str, Any]],
    test_groups: dict[str, dict[str, Any]],
    horizon: float,
    target_fpr: float,
    transform: Callable[[np.ndarray], np.ndarray],
) -> dict[str, float]:
    calibration_negative_scores: list[float] = []
    for group in calibration_groups.values():
        if int(group["label"]) != 0:
            continue
        steps = _bounded_steps(group["steps"], max_prefix_fraction=horizon)
        raw = np.asarray([float(step["score"]) for step in steps], dtype=np.float64)
        calibration_negative_scores.append(float(np.max(transform(raw))))
    threshold = _threshold_for_group_fpr(calibration_negative_scores, target_fpr=target_fpr)
    calibration_false_alerts = sum(score >= threshold for score in calibration_negative_scores)

    positive_alert_prefixes: list[float] = []
    negative_alerts = 0
    positives = 0
    negatives = 0
    for group in test_groups.values():
        steps = _bounded_steps(group["steps"], max_prefix_fraction=horizon)
        raw = np.asarray([float(step["score"]) for step in steps], dtype=np.float64)
        calibrated_scores = transform(raw)
        first_prefix = None
        for step, score in zip(steps, calibrated_scores):
            if float(score) >= threshold:
                first_prefix = float(step["prefix_fraction"])
                break
        if int(group["label"]) == 1:
            positives += 1
            if first_prefix is not None:
                positive_alert_prefixes.append(first_prefix)
        else:
            negatives += 1
            if first_prefix is not None:
                negative_alerts += 1

    all_alerts = negative_alerts + len(positive_alert_prefixes)
    avg_prefix = float(np.mean(positive_alert_prefixes)) if positive_alert_prefixes else 1.0
    return {
        "target_fpr": float(target_fpr),
        "threshold": float(threshold),
        "calibration_empirical_fpr": 0.0
        if not calibration_negative_scores
        else float(calibration_false_alerts / len(calibration_negative_scores)),
        "empirical_fpr": 0.0 if negatives == 0 else float(negative_alerts / negatives),
        "alert_recall": 0.0 if positives == 0 else float(len(positive_alert_prefixes) / positives),
        "alert_precision": 0.0 if all_alerts == 0 else float(len(positive_alert_prefixes) / all_alerts),
        "avg_alert_prefix_fraction": avg_prefix,
        "avg_lead_fraction": float(1.0 - avg_prefix),
        "num_positive": float(positives),
        "num_negative": float(negatives),
    }


def _identity_calibrator() -> Calibrator:
    return Calibrator(name="fixed_threshold", transform=lambda values: np.asarray(values, dtype=np.float64), metadata={"type": "identity"})


def _platt_calibrator(scores: np.ndarray, labels: np.ndarray) -> Calibrator:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if len(np.unique(labels)) < 2:
        return Calibrator(name="platt", transform=lambda values: np.asarray(values, dtype=np.float64), metadata={"type": "identity_fallback"})
    mean = float(scores.mean())
    std = float(scores.std()) if float(scores.std()) > 1e-12 else 1.0
    x = (scores - mean) / std
    weight = 0.0
    bias = float(np.log((labels.mean() + 1e-6) / (1.0 - labels.mean() + 1e-6)))
    lr = 0.1
    l2 = 1e-3
    for _ in range(1000):
        logits = np.clip(weight * x + bias, -50.0, 50.0)
        pred = 1.0 / (1.0 + np.exp(-logits))
        error = pred - labels
        weight -= lr * (float(np.mean(error * x)) + l2 * weight)
        bias -= lr * float(np.mean(error))

    def transform(values: np.ndarray) -> np.ndarray:
        array = (np.asarray(values, dtype=np.float64) - mean) / std
        logits = np.clip(weight * array + bias, -50.0, 50.0)
        return 1.0 / (1.0 + np.exp(-logits))

    return Calibrator(
        name="platt",
        transform=transform,
        metadata={"type": "logistic", "weight": float(weight), "bias": float(bias), "score_mean": mean, "score_std": std},
    )


def _isotonic_calibrator(scores: np.ndarray, labels: np.ndarray) -> Calibrator:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if len(np.unique(labels)) < 2:
        return Calibrator(name="isotonic", transform=lambda values: np.asarray(values, dtype=np.float64), metadata={"type": "identity_fallback"})
    order = np.argsort(scores, kind="mergesort")
    sorted_x = scores[order]
    sorted_y = labels[order]
    blocks: list[dict[str, float]] = []
    for x_value, y_value in zip(sorted_x, sorted_y):
        blocks.append({"x_sum": float(x_value), "y_sum": float(y_value), "weight": 1.0})
        while len(blocks) >= 2 and _block_value(blocks[-2]) > _block_value(blocks[-1]):
            right = blocks.pop()
            left = blocks.pop()
            blocks.append(
                {
                    "x_sum": left["x_sum"] + right["x_sum"],
                    "y_sum": left["y_sum"] + right["y_sum"],
                    "weight": left["weight"] + right["weight"],
                }
            )
    knots_x = np.asarray([block["x_sum"] / block["weight"] for block in blocks], dtype=np.float64)
    knots_y = np.asarray([_block_value(block) for block in blocks], dtype=np.float64)

    def transform(values: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(values, dtype=np.float64), knots_x, knots_y, left=float(knots_y[0]), right=float(knots_y[-1]))

    return Calibrator(
        name="isotonic",
        transform=transform,
        metadata={"type": "pav", "num_knots": int(knots_x.size), "knots_x": knots_x.tolist(), "knots_y": knots_y.tolist()},
    )


def _block_value(block: dict[str, float]) -> float:
    return float(block["y_sum"] / block["weight"])


def _label_counts(labels: Any) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for label in labels:
        counts[str(int(label))] += 1
    return dict(sorted(counts.items()))
