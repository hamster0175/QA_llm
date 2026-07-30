"""Answer-level and early-warning evaluation for online generation detectors."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

from qallmscan.evaluation.metrics import compute_binary_metrics_from_scores
from qallmscan.pipeline.evaluate_detector import _build_checkpoint_detector, _predict_scores
from qallmscan.pipeline.feature_store import load_feature_records
from qallmscan.pipeline.train_detector import _records_to_tensors, _require_torch
from qallmscan.utils.device import resolve_device
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for online generation detector analysis."""
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.online_generation_analysis",
        description="Aggregate online prefix-step detector scores to answer-level and early-warning metrics.",
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument(
        "--calibration-features",
        default=None,
        help="Optional dev feature file used to calibrate fixed-FPR alert thresholds.",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--horizons", nargs="*", type=float, default=[0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--token-checkpoints", nargs="*", type=int, default=[1, 2, 4, 8, 16])
    parser.add_argument("--fixed-fprs", nargs="*", type=float, default=[0.05, 0.1, 0.2])
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run online detector answer-level analysis from the command line."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    summary = run_online_generation_analysis(
        checkpoint_path=Path(args.checkpoint),
        features_path=Path(args.features),
        calibration_features_path=Path(args.calibration_features) if args.calibration_features else None,
        out_path=Path(args.out),
        requested_device=args.device,
        horizons=args.horizons,
        token_checkpoints=args.token_checkpoints,
        fixed_fprs=args.fixed_fprs,
    )
    LOGGER.info("Online answer-level AUROC by last score: %.4f", summary["answer_level"]["last"]["auroc"])
    return 0


def run_online_generation_analysis(
    checkpoint_path: Path,
    features_path: Path,
    out_path: Path,
    calibration_features_path: Path | None = None,
    requested_device: str = "auto",
    horizons: list[float] | None = None,
    token_checkpoints: list[int] | None = None,
    fixed_fprs: list[float] | None = None,
) -> dict[str, Any]:
    """Evaluate a prefix-step detector as answer-level and early-warning risk scores."""
    torch = _require_torch()
    device = resolve_device(requested_device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    records = load_feature_records(features_path)
    feature_names = records[0]["feature_names"]
    if feature_names != checkpoint["feature_names"]:
        raise ValueError("Checkpoint feature_names do not match the feature file")

    detector_type = str(checkpoint.get("detector_type", "mlp"))
    model = _build_checkpoint_detector(
        detector_type=detector_type,
        input_dim=len(feature_names),
        checkpoint=checkpoint,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    tensors = _records_to_tensors(records, device=device, torch=torch, feature_scaler=checkpoint.get("feature_scaler"))
    scores = _predict_scores(model=model, features=tensors["features"], torch=torch)
    groups = _group_online_records(records, scores)
    calibration_groups = None
    if calibration_features_path is not None:
        calibration_records = load_feature_records(calibration_features_path)
        calibration_feature_names = calibration_records[0]["feature_names"]
        if calibration_feature_names != checkpoint["feature_names"]:
            raise ValueError("Checkpoint feature_names do not match the calibration feature file")
        calibration_tensors = _records_to_tensors(
            calibration_records,
            device=device,
            torch=torch,
            feature_scaler=checkpoint.get("feature_scaler"),
        )
        calibration_scores = _predict_scores(model=model, features=calibration_tensors["features"], torch=torch)
        calibration_groups = _group_online_records(calibration_records, calibration_scores)
    horizons = [float(value) for value in (horizons or [0.25, 0.5, 0.75, 1.0])]
    fixed_fprs = [float(value) for value in (fixed_fprs or [0.05, 0.1, 0.2])]
    token_checkpoints = sorted({int(value) for value in (token_checkpoints or [1, 2, 4, 8, 16])})
    if any(value <= 0 for value in token_checkpoints):
        raise ValueError("token_checkpoints must contain positive integers")

    answer_level = {
        name: _metrics_for_groups(groups, reducer)
        for name, reducer in _AGGREGATORS.items()
    }
    early_warning = {
        f"{horizon:.2f}": {
            name: _metrics_for_groups(groups, reducer, max_prefix_fraction=horizon)
            for name, reducer in _EARLY_AGGREGATORS.items()
        }
        for horizon in horizons
    }
    fixed_fpr_alerts = {
        f"{horizon:.2f}": {
            f"{target_fpr:.2f}": _fixed_fpr_alert_metrics(
                groups,
                target_fpr=target_fpr,
                max_prefix_fraction=horizon,
                calibration_groups=calibration_groups,
            )
            for target_fpr in fixed_fprs
        }
        for horizon in horizons
    }
    token_checkpoint_metrics = {
        str(checkpoint): {
            name: _metrics_for_groups_at_token_checkpoint(groups, reducer, checkpoint=checkpoint)
            for name, reducer in _EARLY_AGGREGATORS.items()
        }
        for checkpoint in token_checkpoints
        if _eligible_group_count(groups, checkpoint=checkpoint) > 0
    }
    fixed_token_alerts = {
        str(checkpoint): {
            f"{target_fpr:.2f}": _fixed_fpr_token_alert_metrics(
                groups,
                target_fpr=target_fpr,
                checkpoint=checkpoint,
                calibration_groups=calibration_groups,
            )
            for target_fpr in fixed_fprs
        }
        for checkpoint in token_checkpoints
        if _eligible_group_count(groups, checkpoint=checkpoint) > 0
    }
    result = {
        "checkpoint": str(checkpoint_path),
        "features": str(features_path),
        "calibration_features": str(calibration_features_path) if calibration_features_path is not None else None,
        "num_step_rows": len(records),
        "num_answers": len(groups),
        "feature_dim": len(feature_names),
        "step_label_counts": _label_counts([int(record["label"]) for record in records]),
        "answer_label_counts": _label_counts([group["label"] for group in groups.values()]),
        "score_diagnostics": _score_diagnostics(scores=scores, labels=[int(record["label"]) for record in records]),
        "answer_level": answer_level,
        "early_warning": early_warning,
        "fixed_fpr_alerts": fixed_fpr_alerts,
        "token_checkpoint_metrics": token_checkpoint_metrics,
        "fixed_token_alerts": fixed_token_alerts,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _score_diagnostics(*, scores: np.ndarray, labels: list[int]) -> dict[str, Any]:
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


def _fixed_fpr_alert_metrics(
    groups: dict[str, dict[str, Any]],
    *,
    target_fpr: float,
    max_prefix_fraction: float,
    calibration_groups: dict[str, dict[str, Any]] | None = None,
) -> dict[str, float]:
    """Compute alert metrics with thresholds calibrated on dev negatives when provided."""
    if not 0.0 <= target_fpr <= 1.0:
        raise ValueError("target_fpr must be between 0 and 1")
    threshold_groups = calibration_groups or groups
    negative_max_scores = _negative_max_scores(threshold_groups, max_prefix_fraction=max_prefix_fraction)
    threshold = _threshold_for_group_fpr(negative_max_scores, target_fpr=target_fpr)
    calibration_negatives = len(negative_max_scores)
    calibration_false_alerts = sum(float(score) >= threshold for score in negative_max_scores)

    positives: list[list[dict[str, float]]] = []
    negatives: list[list[dict[str, float]]] = []
    for group in groups.values():
        steps = _bounded_steps(group["steps"], max_prefix_fraction=max_prefix_fraction)
        if int(group["label"]) == 1:
            positives.append(steps)
        else:
            negatives.append(steps)
    if not positives or not negatives:
        return {
            "target_fpr": float(target_fpr),
            "threshold": float(threshold),
            "threshold_source": "calibration" if calibration_groups is not None else "evaluation",
            "calibration_empirical_fpr": 0.0 if calibration_negatives == 0 else float(calibration_false_alerts / calibration_negatives),
            "calibration_num_negative": float(calibration_negatives),
            "empirical_fpr": 0.0,
            "alert_recall": 0.0,
            "alert_precision": 0.0,
            "avg_alert_prefix_fraction": 1.0,
            "avg_lead_fraction": 0.0,
            "num_alerted_positive": 0.0,
            "num_positive": float(len(positives)),
            "num_negative": float(len(negatives)),
        }

    neg_alerts = sum(any(float(step["score"]) >= threshold for step in steps) for steps in negatives)
    pos_alert_prefixes: list[float] = []
    for steps in positives:
        prefix = _first_alert_prefix_fraction(steps, threshold=threshold)
        if prefix is not None:
            pos_alert_prefixes.append(prefix)
    all_alerts = neg_alerts + len(pos_alert_prefixes)
    precision = 0.0 if all_alerts == 0 else len(pos_alert_prefixes) / all_alerts
    avg_prefix = float(np.mean(pos_alert_prefixes)) if pos_alert_prefixes else 1.0
    return {
        "target_fpr": float(target_fpr),
        "threshold": float(threshold),
        "threshold_source": "calibration" if calibration_groups is not None else "evaluation",
        "calibration_empirical_fpr": 0.0 if calibration_negatives == 0 else float(calibration_false_alerts / calibration_negatives),
        "calibration_num_negative": float(calibration_negatives),
        "empirical_fpr": float(neg_alerts / len(negatives)),
        "alert_recall": float(len(pos_alert_prefixes) / len(positives)),
        "alert_precision": float(precision),
        "avg_alert_prefix_fraction": avg_prefix,
        "avg_lead_fraction": float(1.0 - avg_prefix),
        "num_alerted_positive": float(len(pos_alert_prefixes)),
        "num_positive": float(len(positives)),
        "num_negative": float(len(negatives)),
    }


def _negative_max_scores(groups: dict[str, dict[str, Any]], *, max_prefix_fraction: float) -> list[float]:
    """Return the max alert score for each negative answer under a horizon."""
    negative_max_scores: list[float] = []
    for group in groups.values():
        if int(group["label"]) == 0:
            steps = _bounded_steps(group["steps"], max_prefix_fraction=max_prefix_fraction)
            negative_max_scores.append(max(float(step["score"]) for step in steps))
    return negative_max_scores


def _group_online_records(records: list[dict[str, Any]], scores: np.ndarray) -> dict[str, dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for record, score in zip(records, scores):
        online = dict(record.get("diagnostics", {}).get("online_generation", {}))
        source_id = str(online.get("source_sample_id") or record.get("pair_id") or record["id"])
        question_id = str(online.get("source_question_id") or online.get("source_pair_id") or record.get("pair_id") or source_id)
        group = grouped.setdefault(source_id, {"label": int(record["label"]), "question_group_id": question_id, "steps": []})
        if int(record["label"]) != int(group["label"]):
            raise ValueError(f"Inconsistent labels inside online answer group: {source_id}")
        if str(group["question_group_id"]) != question_id:
            raise ValueError(f"Inconsistent question group inside online answer group: {source_id}")
        group["steps"].append(
            {
                "score": float(score),
                "step_index": int(online.get("step_index", len(group["steps"]) + 1)),
                "prefix_fraction": float(online.get("scalars", {}).get("prefix_fraction", 1.0)),
                "lead_tokens": float(
                    dict(online.get("effective_time", {})).get("lead_tokens", 0.0)
                ),
            }
        )
    for group in grouped.values():
        group["steps"].sort(key=lambda item: (item["step_index"], item["prefix_fraction"]))
        group["effective_answer_tokens"] = int(group["steps"][-1]["step_index"])
    return grouped


def _eligible_group_count(groups: dict[str, dict[str, Any]], *, checkpoint: int) -> int:
    return sum(int(group["effective_answer_tokens"]) > checkpoint for group in groups.values())


def _metrics_for_groups_at_token_checkpoint(
    groups: dict[str, dict[str, Any]],
    reducer: Callable[[list[dict[str, float]]], float],
    *,
    checkpoint: int,
) -> dict[str, float]:
    eligible = {
        group_id: group
        for group_id, group in groups.items()
        if int(group["effective_answer_tokens"]) > checkpoint
    }
    if not eligible:
        raise ValueError(f"No unfinished answers are eligible at token checkpoint {checkpoint}")
    labels: list[int] = []
    scores: list[float] = []
    for group in eligible.values():
        steps = _bounded_steps_by_token(group["steps"], checkpoint=checkpoint)
        labels.append(int(group["label"]))
        scores.append(float(reducer(steps)))
    metrics = compute_binary_metrics_from_scores(labels, scores)
    return {
        "auroc": float(metrics.auroc),
        "auprc": float(metrics.auprc),
        "accuracy": float(metrics.accuracy),
        "f1": float(metrics.f1),
        "precision": float(metrics.precision),
        "recall": float(metrics.recall),
        "eligible_answers": float(len(eligible)),
        "coverage": float(len(eligible) / max(len(groups), 1)),
        "positive_rate": float(np.mean(labels)),
    }


def _fixed_fpr_token_alert_metrics(
    groups: dict[str, dict[str, Any]],
    *,
    target_fpr: float,
    checkpoint: int,
    calibration_groups: dict[str, dict[str, Any]] | None,
) -> dict[str, float]:
    threshold_groups = calibration_groups or groups
    calibration_negatives = [
        max(float(step["score"]) for step in _bounded_steps_by_token(group["steps"], checkpoint=checkpoint))
        for group in threshold_groups.values()
        if int(group["label"]) == 0 and int(group["effective_answer_tokens"]) > checkpoint
    ]
    threshold = _threshold_for_group_fpr(calibration_negatives, target_fpr=target_fpr)
    eligible = [group for group in groups.values() if int(group["effective_answer_tokens"]) > checkpoint]
    positives = [group for group in eligible if int(group["label"]) == 1]
    negatives = [group for group in eligible if int(group["label"]) == 0]
    negative_alerts = sum(
        any(float(step["score"]) >= threshold for step in _bounded_steps_by_token(group["steps"], checkpoint=checkpoint))
        for group in negatives
    )
    positive_alert_steps: list[dict[str, float]] = []
    for group in positives:
        for step in _bounded_steps_by_token(group["steps"], checkpoint=checkpoint):
            if float(step["score"]) >= threshold:
                positive_alert_steps.append(step)
                break
    all_alerts = negative_alerts + len(positive_alert_steps)
    return {
        "target_fpr": float(target_fpr),
        "threshold": float(threshold),
        "threshold_source": "calibration" if calibration_groups is not None else "evaluation",
        "empirical_fpr": float(negative_alerts / max(len(negatives), 1)),
        "alert_recall": float(len(positive_alert_steps) / max(len(positives), 1)),
        "alert_precision": float(len(positive_alert_steps) / max(all_alerts, 1)),
        "avg_alert_step": float(np.mean([step["step_index"] for step in positive_alert_steps])) if positive_alert_steps else 0.0,
        "avg_lead_tokens": float(np.mean([step["lead_tokens"] for step in positive_alert_steps])) if positive_alert_steps else 0.0,
        "eligible_answers": float(len(eligible)),
        "coverage": float(len(eligible) / max(len(groups), 1)),
        "num_positive": float(len(positives)),
        "num_negative": float(len(negatives)),
    }


def _metrics_for_groups(
    groups: dict[str, dict[str, Any]],
    reducer: Callable[[list[dict[str, float]]], float],
    max_prefix_fraction: float | None = None,
) -> dict[str, float]:
    labels: list[int] = []
    scores: list[float] = []
    for group in groups.values():
        steps = list(group["steps"])
        if max_prefix_fraction is not None:
            steps = _bounded_steps(steps, max_prefix_fraction=max_prefix_fraction)
        labels.append(int(group["label"]))
        scores.append(float(reducer(steps)))
    metrics = compute_binary_metrics_from_scores(labels, scores)
    return {
        "auroc": float(metrics.auroc),
        "auprc": float(metrics.auprc),
        "accuracy": float(metrics.accuracy),
        "f1": float(metrics.f1),
        "precision": float(metrics.precision),
        "recall": float(metrics.recall),
    }


def _bounded_steps(steps: list[dict[str, float]], *, max_prefix_fraction: float) -> list[dict[str, float]]:
    bounded = [step for step in steps if float(step["prefix_fraction"]) <= max_prefix_fraction + 1e-12]
    if bounded:
        return bounded
    return [steps[0]]


def _bounded_steps_by_token(steps: list[dict[str, float]], *, checkpoint: int) -> list[dict[str, float]]:
    bounded = [step for step in steps if int(step["step_index"]) <= checkpoint]
    return bounded or [steps[0]]


def _threshold_for_group_fpr(negative_max_scores: list[float], *, target_fpr: float) -> float:
    """Return a score threshold whose negative group alert rate is near the target FPR."""
    values = sorted(float(value) for value in negative_max_scores)
    if not values:
        return 1.0
    if target_fpr <= 0:
        return float(np.nextafter(max(values), np.inf))
    if target_fpr >= 1:
        return float(min(values))
    descending = sorted(values, reverse=True)
    allowed_false_alerts = int(np.floor(target_fpr * len(descending)))
    if allowed_false_alerts <= 0:
        return float(np.nextafter(descending[0], np.inf))
    if allowed_false_alerts >= len(descending):
        return float(descending[-1])
    # Use the score just above the first disallowed negative score. This is conservative
    # when many negative answers share the same max score at the cutoff.
    return float(np.nextafter(descending[allowed_false_alerts], np.inf))


def _first_alert_prefix_fraction(steps: list[dict[str, float]], *, threshold: float) -> float | None:
    for step in steps:
        if float(step["score"]) >= threshold:
            return float(step["prefix_fraction"])
    return None


def _last(steps: list[dict[str, float]]) -> float:
    return float(steps[-1]["score"])


def _mean(steps: list[dict[str, float]]) -> float:
    return float(np.mean([step["score"] for step in steps]))


def _max(steps: list[dict[str, float]]) -> float:
    return float(np.max([step["score"] for step in steps]))


def _top3_mean(steps: list[dict[str, float]]) -> float:
    scores = sorted((float(step["score"]) for step in steps), reverse=True)
    return float(np.mean(scores[: min(3, len(scores))]))


def _slope(steps: list[dict[str, float]]) -> float:
    if len(steps) < 2:
        return 0.0
    x = np.asarray([step["prefix_fraction"] for step in steps], dtype=np.float64)
    y = np.asarray([step["score"] for step in steps], dtype=np.float64)
    if np.std(x) < 1e-12:
        return 0.0
    return float(np.polyfit(x, y, deg=1)[0])


def _label_counts(labels: list[int]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for label in labels:
        counts[str(int(label))] += 1
    return dict(sorted(counts.items()))


_AGGREGATORS: dict[str, Callable[[list[dict[str, float]]], float]] = {
    "last": _last,
    "mean": _mean,
    "max": _max,
    "top3_mean": _top3_mean,
    "slope": _slope,
}

_EARLY_AGGREGATORS: dict[str, Callable[[list[dict[str, float]]], float]] = {
    "last": _last,
    "mean": _mean,
    "max": _max,
    "top3_mean": _top3_mean,
}
