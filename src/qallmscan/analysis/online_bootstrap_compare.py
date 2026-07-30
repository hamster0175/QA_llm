"""Paired bootstrap comparisons for online answer-level detectors."""

from __future__ import annotations

import argparse
import json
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
    """Build the CLI parser for paired online detector bootstrap comparisons."""
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.online_bootstrap_compare",
        description="Compare two online detectors with paired answer-level bootstrap resampling.",
    )
    parser.add_argument("--baseline-checkpoint", required=True)
    parser.add_argument("--candidate-checkpoint", required=True)
    parser.add_argument("--features", required=True, help="Shared feature file, or candidate feature file when baseline/candidate feature files differ.")
    parser.add_argument("--baseline-features", default=None, help="Optional baseline-specific feature file.")
    parser.add_argument("--candidate-features", default=None, help="Optional candidate-specific feature file.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-resamples", type=int, default=2000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizons", nargs="*", type=float, default=[0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--token-checkpoints", nargs="*", type=int, default=[1, 2, 4, 8, 16])
    parser.add_argument(
        "--aggregators",
        nargs="*",
        choices=["last", "mean", "max", "top3_mean", "slope"],
        default=None,
    )
    parser.add_argument("--skip-fraction-metrics", action="store_true")
    parser.add_argument("--resample-group", choices=["answer", "question"], default="answer")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run paired online bootstrap comparison from the command line."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    result = run_online_paired_bootstrap_compare(
        baseline_checkpoint_path=Path(args.baseline_checkpoint),
        candidate_checkpoint_path=Path(args.candidate_checkpoint),
        features_path=Path(args.features),
        baseline_features_path=Path(args.baseline_features) if args.baseline_features else None,
        candidate_features_path=Path(args.candidate_features) if args.candidate_features else None,
        out_path=Path(args.out),
        requested_device=args.device,
        num_resamples=args.num_resamples,
        confidence=args.confidence,
        seed=args.seed,
        horizons=args.horizons,
        token_checkpoints=args.token_checkpoints,
        aggregators=args.aggregators,
        include_fraction_metrics=not args.skip_fraction_metrics,
        resample_group=args.resample_group,
    )
    top3 = result["answer_level"]["top3_mean"]["metrics"]["auroc"]
    LOGGER.info(
        "Paired bootstrap top3 AUROC: baseline=%.4f candidate=%.4f delta=%.4f CI=[%.4f, %.4f]",
        top3["baseline"],
        top3["candidate"],
        top3["delta"],
        top3["delta_ci"]["lower"],
        top3["delta_ci"]["upper"],
    )
    return 0


def run_online_paired_bootstrap_compare(
    *,
    baseline_checkpoint_path: Path,
    candidate_checkpoint_path: Path,
    features_path: Path,
    out_path: Path,
    baseline_features_path: Path | None = None,
    candidate_features_path: Path | None = None,
    requested_device: str = "auto",
    num_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
    horizons: list[float] | None = None,
    token_checkpoints: list[int] | None = None,
    aggregators: list[str] | None = None,
    include_fraction_metrics: bool = True,
    resample_group: str = "answer",
) -> dict[str, Any]:
    """Compare two checkpoints by resampling generated answers, not prefix rows."""
    if num_resamples <= 0:
        raise ValueError("num_resamples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if resample_group not in {"answer", "question"}:
        raise ValueError("resample_group must be 'answer' or 'question'")

    baseline_features = baseline_features_path or features_path
    candidate_features = candidate_features_path or features_path
    baseline_records = load_feature_records(baseline_features)
    candidate_records = load_feature_records(candidate_features)
    baseline_scores = _score_checkpoint(
        checkpoint_path=baseline_checkpoint_path,
        records=baseline_records,
        requested_device=requested_device,
    )
    candidate_scores = _score_checkpoint(
        checkpoint_path=candidate_checkpoint_path,
        records=candidate_records,
        requested_device=requested_device,
    )
    baseline_groups = _group_online_records(baseline_records, baseline_scores)
    candidate_groups = _group_online_records(candidate_records, candidate_scores)
    group_ids = sorted(baseline_groups)
    if group_ids != sorted(candidate_groups):
        raise ValueError("Baseline and candidate groups do not match")
    labels = np.asarray([int(baseline_groups[group_id]["label"]) for group_id in group_ids], dtype=np.int64)
    resample_units = _resample_units(group_ids, baseline_groups, resample_group=resample_group)
    for group_id in group_ids:
        if int(baseline_groups[group_id]["label"]) != int(candidate_groups[group_id]["label"]):
            raise ValueError(f"Mismatched label for group {group_id}")

    horizons = [float(value) for value in (horizons or [0.25, 0.5, 0.75, 1.0])]
    result: dict[str, Any] = {
        "baseline_checkpoint": str(baseline_checkpoint_path),
        "candidate_checkpoint": str(candidate_checkpoint_path),
        "features": str(features_path),
        "baseline_features": str(baseline_features),
        "candidate_features": str(candidate_features),
        "num_answers": int(labels.size),
        "num_positive": int((labels == 1).sum()),
        "num_negative": int((labels == 0).sum()),
        "num_resamples": int(num_resamples),
        "confidence": float(confidence),
        "seed": int(seed),
        "resample_group": resample_group,
        "num_resample_units": len(resample_units),
        "answer_level": {},
        "early_warning": {},
        "token_checkpoints": {},
    }
    selected_answer_aggregators = {
        name: reducer for name, reducer in _AGGREGATORS.items() if aggregators is None or name in aggregators
    }
    selected_early_aggregators = {
        name: reducer for name, reducer in _EARLY_AGGREGATORS.items() if aggregators is None or name in aggregators
    }
    if not selected_answer_aggregators and not selected_early_aggregators:
        raise ValueError("No compatible aggregators were selected")
    for name, reducer in selected_answer_aggregators.items():
        base = _group_scores(group_ids, baseline_groups, reducer=reducer)
        cand = _group_scores(group_ids, candidate_groups, reducer=reducer)
        result["answer_level"][name] = paired_bootstrap_metric_differences(
            labels=labels,
            baseline_scores=base,
            candidate_scores=cand,
            num_resamples=num_resamples,
            confidence=confidence,
            seed=seed,
            resample_units=resample_units,
        )

    for horizon in horizons if include_fraction_metrics else []:
        key = f"{horizon:.2f}"
        result["early_warning"][key] = {}
        for name, reducer in selected_early_aggregators.items():
            base = _group_scores(group_ids, baseline_groups, reducer=reducer, max_prefix_fraction=horizon)
            cand = _group_scores(group_ids, candidate_groups, reducer=reducer, max_prefix_fraction=horizon)
            result["early_warning"][key][name] = paired_bootstrap_metric_differences(
                labels=labels,
                baseline_scores=base,
                candidate_scores=cand,
                num_resamples=num_resamples,
                confidence=confidence,
                seed=seed,
                resample_units=resample_units,
            )

    token_checkpoints = sorted({int(value) for value in (token_checkpoints or [1, 2, 4, 8, 16])})
    if any(value <= 0 for value in token_checkpoints):
        raise ValueError("token_checkpoints must contain positive integers")
    for checkpoint in token_checkpoints:
        eligible_ids = [
            group_id
            for group_id in group_ids
            if max(int(step["step_index"]) for step in baseline_groups[group_id]["steps"]) > checkpoint
            and max(int(step["step_index"]) for step in candidate_groups[group_id]["steps"]) > checkpoint
        ]
        if not eligible_ids:
            continue
        eligible_labels = np.asarray(
            [int(baseline_groups[group_id]["label"]) for group_id in eligible_ids], dtype=np.int64
        )
        eligible_units = _resample_units(eligible_ids, baseline_groups, resample_group=resample_group)
        checkpoint_result: dict[str, Any] = {
            "eligible_answers": int(len(eligible_ids)),
            "coverage": float(len(eligible_ids) / max(len(group_ids), 1)),
            "aggregators": {},
        }
        for name, reducer in selected_early_aggregators.items():
            base = _group_scores_at_token_checkpoint(
                eligible_ids, baseline_groups, reducer=reducer, checkpoint=checkpoint
            )
            cand = _group_scores_at_token_checkpoint(
                eligible_ids, candidate_groups, reducer=reducer, checkpoint=checkpoint
            )
            checkpoint_result["aggregators"][name] = paired_bootstrap_metric_differences(
                labels=eligible_labels,
                baseline_scores=base,
                candidate_scores=cand,
                num_resamples=num_resamples,
                confidence=confidence,
                seed=seed,
                resample_units=eligible_units,
            )
        result["token_checkpoints"][str(checkpoint)] = checkpoint_result

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def paired_bootstrap_metric_differences(
    *,
    labels: np.ndarray,
    baseline_scores: np.ndarray,
    candidate_scores: np.ndarray,
    num_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
    resample_units: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Return paired bootstrap intervals for candidate-minus-baseline metric deltas."""
    labels = np.asarray(labels, dtype=np.int64)
    baseline_scores = np.asarray(baseline_scores, dtype=np.float64)
    candidate_scores = np.asarray(candidate_scores, dtype=np.float64)
    if labels.shape != baseline_scores.shape or labels.shape != candidate_scores.shape:
        raise ValueError("labels, baseline_scores, and candidate_scores must have the same shape")
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("paired bootstrap inputs must be non-empty 1D arrays")
    if num_resamples <= 0:
        raise ValueError("num_resamples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    units = _normalize_resample_units(labels.size, resample_units)

    baseline = _metrics_dict(labels, baseline_scores)
    candidate = _metrics_dict(labels, candidate_scores)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {name: [] for name in baseline}
    skipped = 0
    unit_count = len(units)
    for _ in range(num_resamples):
        sampled_unit_indices = rng.integers(0, unit_count, size=unit_count)
        indices = np.concatenate([units[index] for index in sampled_unit_indices])
        sampled_labels = labels[indices]
        if len(np.unique(sampled_labels)) < 2:
            skipped += 1
            continue
        base = _metrics_dict(sampled_labels, baseline_scores[indices])
        cand = _metrics_dict(sampled_labels, candidate_scores[indices])
        for metric_name in samples:
            samples[metric_name].append(cand[metric_name] - base[metric_name])

    return {
        "num_resample_units": int(len(units)),
        "valid_resamples": int(num_resamples - skipped),
        "skipped_single_class_resamples": int(skipped),
        "metrics": {
            metric_name: {
                "baseline": float(baseline[metric_name]),
                "candidate": float(candidate[metric_name]),
                "delta": float(candidate[metric_name] - baseline[metric_name]),
                "delta_ci": _interval(values, confidence),
                "prob_delta_gt_0": _prob_delta_gt_zero(values),
                "two_sided_bootstrap_p": _two_sided_bootstrap_p(values),
            }
            for metric_name, values in samples.items()
        },
    }


def _score_checkpoint(*, checkpoint_path: Path, records: list[dict[str, Any]], requested_device: str) -> np.ndarray:
    torch = _require_torch()
    device = resolve_device(requested_device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    feature_names = records[0]["feature_names"]
    if feature_names != checkpoint["feature_names"]:
        raise ValueError(f"Checkpoint feature_names do not match the feature file: {checkpoint_path}")
    detector_type = str(checkpoint.get("detector_type", "mlp"))
    model = _build_checkpoint_detector(detector_type=detector_type, input_dim=len(feature_names), checkpoint=checkpoint)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    tensors = _records_to_tensors(records, device=device, torch=torch, feature_scaler=checkpoint.get("feature_scaler"))
    return _predict_scores(model=model, features=tensors["features"], torch=torch)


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
            }
        )
    for group in grouped.values():
        group["steps"].sort(key=lambda item: (item["step_index"], item["prefix_fraction"]))
    return grouped


def _resample_units(
    group_ids: list[str],
    groups: dict[str, dict[str, Any]],
    *,
    resample_group: str,
) -> list[np.ndarray]:
    if resample_group == "answer":
        return [np.asarray([index], dtype=np.int64) for index in range(len(group_ids))]
    by_question: dict[str, list[int]] = {}
    for index, group_id in enumerate(group_ids):
        question_id = str(groups[group_id].get("question_group_id", group_id))
        by_question.setdefault(question_id, []).append(index)
    return [np.asarray(indices, dtype=np.int64) for _, indices in sorted(by_question.items())]


def _normalize_resample_units(n: int, units: list[np.ndarray] | None) -> list[np.ndarray]:
    if units is None:
        return [np.asarray([index], dtype=np.int64) for index in range(n)]
    normalized: list[np.ndarray] = []
    covered: list[int] = []
    for unit in units:
        array = np.asarray(unit, dtype=np.int64)
        if array.ndim != 1 or array.size == 0:
            raise ValueError("resample_units must contain non-empty 1D index arrays")
        if np.any(array < 0) or np.any(array >= n):
            raise ValueError("resample_units contain an out-of-range index")
        normalized.append(array)
        covered.extend(int(index) for index in array)
    if sorted(covered) != list(range(n)):
        raise ValueError("resample_units must cover each answer index exactly once")
    return normalized


def _group_scores(
    group_ids: list[str],
    groups: dict[str, dict[str, Any]],
    *,
    reducer: Callable[[list[dict[str, float]]], float],
    max_prefix_fraction: float | None = None,
) -> np.ndarray:
    values: list[float] = []
    for group_id in group_ids:
        steps = list(groups[group_id]["steps"])
        if max_prefix_fraction is not None:
            steps = _bounded_steps(steps, max_prefix_fraction=max_prefix_fraction)
        values.append(float(reducer(steps)))
    return np.asarray(values, dtype=np.float64)


def _group_scores_at_token_checkpoint(
    group_ids: list[str],
    groups: dict[str, dict[str, Any]],
    *,
    reducer: Callable[[list[dict[str, float]]], float],
    checkpoint: int,
) -> np.ndarray:
    values: list[float] = []
    for group_id in group_ids:
        steps = [step for step in groups[group_id]["steps"] if int(step["step_index"]) <= checkpoint]
        if not steps:
            raise ValueError(f"Answer {group_id} has no prefix at token checkpoint {checkpoint}")
        values.append(float(reducer(steps)))
    return np.asarray(values, dtype=np.float64)


def _bounded_steps(steps: list[dict[str, float]], *, max_prefix_fraction: float) -> list[dict[str, float]]:
    bounded = [step for step in steps if float(step["prefix_fraction"]) <= max_prefix_fraction + 1e-12]
    if bounded:
        return bounded
    return [steps[0]]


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


def _metrics_dict(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    metrics = compute_binary_metrics_from_scores(labels, scores)
    return {
        "auroc": float(metrics.auroc),
        "auprc": float(metrics.auprc),
        "accuracy": float(metrics.accuracy),
        "f1": float(metrics.f1),
        "precision": float(metrics.precision),
        "recall": float(metrics.recall),
    }


def _interval(values: list[float], confidence: float) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "lower": 0.0, "upper": 0.0}
    array = np.asarray(values, dtype=np.float64)
    alpha = (1.0 - confidence) / 2.0
    return {
        "mean": float(np.mean(array)),
        "lower": float(np.quantile(array, alpha)),
        "upper": float(np.quantile(array, 1.0 - alpha)),
    }


def _prob_delta_gt_zero(values: list[float]) -> float:
    if not values:
        return 0.0
    array = np.asarray(values, dtype=np.float64)
    return float(np.mean(array > 0.0))


def _two_sided_bootstrap_p(values: list[float]) -> float:
    if not values:
        return 1.0
    array = np.asarray(values, dtype=np.float64)
    left = float(np.mean(array <= 0.0))
    right = float(np.mean(array >= 0.0))
    return float(min(1.0, 2.0 * min(left, right)))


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
