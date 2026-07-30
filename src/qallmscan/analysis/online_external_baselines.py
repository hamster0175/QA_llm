"""Training-free online/full-answer baselines for ODD-HEW diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from qallmscan.evaluation.metrics import compute_binary_metrics_from_scores
from qallmscan.pipeline.feature_store import load_feature_records
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.online_external_baselines",
        description="Evaluate training-free full-answer logprob/entropy/self-consistency baselines.",
    )
    parser.add_argument("--features", required=True, help="Online feature file with scalar features.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--out-csv", default=None, help="Optional flat CSV summary path.")
    parser.add_argument(
        "--calibration-features",
        default=None,
        help="Optional dev feature file used to calibrate low-confidence trigger fixed-FPR alerts.",
    )
    parser.add_argument(
        "--generations",
        default=None,
        help="Optional judged generation JSONL used for answer-text self-consistency diagnostics.",
    )
    parser.add_argument("--horizons", nargs="*", type=float, default=[0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--fixed-fprs", nargs="*", type=float, default=[0.05, 0.1, 0.2])
    parser.add_argument("--token-checkpoints", nargs="*", type=int, default=[1, 2, 4, 8, 16])
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)
    result = run_online_external_baselines(
        features_path=Path(args.features),
        out_path=Path(args.out),
        out_csv_path=Path(args.out_csv) if args.out_csv else None,
        calibration_features_path=Path(args.calibration_features) if args.calibration_features else None,
        generations_path=Path(args.generations) if args.generations else None,
        horizons=args.horizons,
        fixed_fprs=args.fixed_fprs,
        token_checkpoints=args.token_checkpoints,
    )
    candidates = []
    for name, metrics in result["baselines"].items():
        final_metrics = dict(metrics.get("answer_level", {})).get("1.00")
        if isinstance(final_metrics, dict) and final_metrics.get("auroc") is not None:
            candidates.append((name, float(final_metrics["auroc"])))
    if candidates:
        best = max(candidates, key=lambda item: item[1])
        LOGGER.info("External baselines complete: best=%s AUROC=%.4f", best[0], best[1])
    else:
        LOGGER.info("External baselines complete: no valid AUROC values")
    return 0


def run_online_external_baselines(
    *,
    features_path: Path,
    out_path: Path,
    out_csv_path: Path | None = None,
    calibration_features_path: Path | None = None,
    generations_path: Path | None = None,
    horizons: list[float] | None = None,
    fixed_fprs: list[float] | None = None,
    token_checkpoints: list[int] | None = None,
) -> dict[str, Any]:
    records = load_feature_records(features_path)
    groups = _group_records(records)
    group_ids = sorted(groups)
    labels = np.asarray([groups[group_id]["label"] for group_id in group_ids], dtype=np.int64)
    if len(np.unique(labels)) < 2:
        raise ValueError("External baselines require both answer labels")
    feature_names = list(records[0]["feature_names"])
    horizons = [float(value) for value in (horizons or [0.25, 0.5, 0.75, 1.0])]
    fixed_fprs = [float(value) for value in (fixed_fprs or [0.05, 0.1, 0.2])]
    token_checkpoints = sorted({int(value) for value in (token_checkpoints or [1, 2, 4, 8, 16])})
    if any(value <= 0 for value in token_checkpoints):
        raise ValueError("token_checkpoints must contain positive integers")
    calibration_groups = None
    if calibration_features_path is not None:
        calibration_records = load_feature_records(calibration_features_path)
        calibration_feature_names = list(calibration_records[0]["feature_names"])
        if calibration_feature_names != feature_names:
            raise ValueError("Feature names in calibration and test feature files do not match")
        calibration_groups = _group_records(calibration_records)

    baselines: dict[str, dict[str, Any]] = {}
    for name, scorer in _BASELINE_SCORERS.items():
        if not _has_required_features(feature_names, scorer.required_features):
            baselines[name] = {
                "status": "missing_features",
                "required_features": sorted(scorer.required_features),
                "answer_level": {},
            }
            continue
        baselines[name] = {
            "status": "ok",
            "description": scorer.description,
            "answer_level": {
                f"{horizon:.2f}": _metrics_dict(labels, _score_groups(group_ids, groups, scorer.func, horizon))
                for horizon in horizons
            },
        }

    for name, scorer in _LOW_CONFIDENCE_TRIGGER_SCORERS.items():
        if not _has_required_features(feature_names, scorer.required_features):
            baselines[name] = {
                "status": "missing_features",
                "required_features": sorted(scorer.required_features),
                "answer_level": {},
                "fixed_fpr_alerts": {},
            }
            continue
        baselines[name] = {
            "status": "ok",
            "baseline_type": "low_confidence_trigger",
            "description": scorer.description,
            "answer_level": {
                f"{horizon:.2f}": _metrics_dict(labels, _score_trigger_groups(group_ids, groups, scorer.func, horizon))
                for horizon in horizons
            },
            "fixed_fpr_alerts": {
                f"{horizon:.2f}": {
                    f"{target_fpr:.2f}": _fixed_fpr_trigger_metrics(
                        groups=groups,
                        scorer=scorer.func,
                        target_fpr=target_fpr,
                        max_prefix_fraction=horizon,
                        calibration_groups=calibration_groups,
                    )
                    for target_fpr in fixed_fprs
                }
                for horizon in horizons
            },
            "token_checkpoint_metrics": {
                str(checkpoint): _token_checkpoint_trigger_metrics(
                    groups=groups, scorer=scorer.func, checkpoint=checkpoint
                )
                for checkpoint in token_checkpoints
                if _eligible_trigger_groups(groups, checkpoint=checkpoint)
            },
            "fixed_token_alerts": {
                str(checkpoint): {
                    f"{target_fpr:.2f}": _fixed_fpr_token_trigger_metrics(
                        groups=groups,
                        scorer=scorer.func,
                        checkpoint=checkpoint,
                        target_fpr=target_fpr,
                        calibration_groups=calibration_groups,
                    )
                    for target_fpr in fixed_fprs
                }
                for checkpoint in token_checkpoints
                if _eligible_trigger_groups(groups, checkpoint=checkpoint)
            },
        }

    if generations_path is not None:
        baselines["answer_text_self_consistency"] = _self_consistency_baseline(
            group_ids=group_ids,
            groups=groups,
            labels=labels,
            generations_path=generations_path,
        )

    result = {
        "features": str(features_path),
        "calibration_features": str(calibration_features_path) if calibration_features_path else None,
        "generations": str(generations_path) if generations_path else None,
        "num_answers": int(labels.size),
        "num_positive": int((labels == 1).sum()),
        "num_negative": int((labels == 0).sum()),
        "horizons": [float(value) for value in horizons],
        "fixed_fprs": [float(value) for value in fixed_fprs],
        "token_checkpoints": token_checkpoints,
        "note": "Training-free baselines. Higher scores mean higher predicted final-error risk.",
        "baselines": baselines,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if out_csv_path is not None:
        _write_external_baseline_csv(result, out_csv_path)
    return result


def _write_external_baseline_csv(result: dict[str, Any], out_csv_path: Path) -> None:
    rows: list[dict[str, Any]] = []
    for name, payload in dict(result.get("baselines", {})).items():
        status = payload.get("status")
        if status != "ok":
            rows.append({
                "baseline": name,
                "status": status,
                "description": payload.get("description"),
                "num_answers": result.get("num_answers"),
                "num_positive": result.get("num_positive"),
                "num_negative": result.get("num_negative"),
            })
            continue
        for horizon, metrics in dict(payload.get("answer_level", {})).items():
            row = {
                "baseline": name,
                "status": status,
                "description": payload.get("description"),
                "horizon": horizon,
                "num_answers": result.get("num_answers"),
                "num_positive": result.get("num_positive"),
                "num_negative": result.get("num_negative"),
            }
            row.update(dict(metrics))
            rows.append(row)
        for horizon, fpr_map in dict(payload.get("fixed_fpr_alerts", {})).items():
            for fpr, metrics in dict(fpr_map).items():
                row = {
                    "baseline": name,
                    "status": status,
                    "description": payload.get("description"),
                    "baseline_type": payload.get("baseline_type"),
                    "horizon": horizon,
                    "fixed_fpr": fpr,
                    "num_answers": result.get("num_answers"),
                    "num_positive": result.get("num_positive"),
                    "num_negative": result.get("num_negative"),
                }
                for key, value in dict(metrics).items():
                    row[f"alert_{key}"] = value
                rows.append(row)
        for checkpoint, metrics in dict(payload.get("token_checkpoint_metrics", {})).items():
            row = {
                "baseline": name,
                "status": status,
                "description": payload.get("description"),
                "baseline_type": payload.get("baseline_type"),
                "token_checkpoint": checkpoint,
                "num_answers": result.get("num_answers"),
            }
            row.update(dict(metrics))
            rows.append(row)
        for checkpoint, fpr_map in dict(payload.get("fixed_token_alerts", {})).items():
            for fpr, metrics in dict(fpr_map).items():
                row = {
                    "baseline": name,
                    "status": status,
                    "description": payload.get("description"),
                    "baseline_type": payload.get("baseline_type"),
                    "token_checkpoint": checkpoint,
                    "fixed_fpr": fpr,
                    "num_answers": result.get("num_answers"),
                }
                for key, value in dict(metrics).items():
                    row[f"alert_{key}"] = value
                rows.append(row)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    columns = sorted({key for row in rows for key in row}) if rows else ["baseline", "status"]
    with out_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


class _Scorer:
    def __init__(self, description: str, required_features: set[str], func: Callable[[dict[str, float]], float]) -> None:
        self.description = description
        self.required_features = required_features
        self.func = func


def _feature(name: str) -> Callable[[dict[str, float]], float]:
    return lambda row: float(row[name])


def _negative_feature(name: str) -> Callable[[dict[str, float]], float]:
    return lambda row: -float(row[name])


def _cumulative_nll(row: dict[str, float]) -> float:
    return float(row["online.mean_token_nll"]) * max(1.0, float(row["online.generated_token_count"]))


_BASELINE_SCORERS: dict[str, _Scorer] = {
    "complete_answer_mean_nll": _Scorer(
        "Mean token negative log-likelihood over the generated prefix/answer.",
        {"online.mean_token_nll"},
        _feature("online.mean_token_nll"),
    ),
    "complete_answer_cumulative_nll": _Scorer(
        "Approximate complete-answer negative log-likelihood: mean NLL multiplied by generated token count.",
        {"online.mean_token_nll", "online.generated_token_count"},
        _cumulative_nll,
    ),
    "complete_answer_max_nll": _Scorer(
        "Maximum token negative log-likelihood observed in the generated prefix/answer.",
        {"online.max_token_nll"},
        _feature("online.max_token_nll"),
    ),
    "complete_answer_mean_entropy": _Scorer(
        "Mean next-token entropy over the generated prefix/answer.",
        {"online.mean_token_entropy"},
        _feature("online.mean_token_entropy"),
    ),
    "complete_answer_max_entropy": _Scorer(
        "Maximum next-token entropy observed in the generated prefix/answer.",
        {"online.max_token_entropy"},
        _feature("online.max_token_entropy"),
    ),
    "complete_answer_min_token_prob": _Scorer(
        "Risk from the least probable generated token; lower probability means higher risk.",
        {"online.min_token_prob"},
        _negative_feature("online.min_token_prob"),
    ),
    "complete_answer_mean_margin": _Scorer(
        "Risk from average top1-top2 probability margin; lower margin means higher risk.",
        {"online.mean_top1_top2_margin"},
        _negative_feature("online.mean_top1_top2_margin"),
    ),
    "complete_answer_min_margin": _Scorer(
        "Risk from minimum top1-top2 probability margin; lower margin means higher risk.",
        {"online.min_top1_top2_margin"},
        _negative_feature("online.min_top1_top2_margin"),
    ),
}


_LOW_CONFIDENCE_TRIGGER_SCORERS: dict[str, _Scorer] = {
    "low_confidence_high_entropy_trigger": _Scorer(
        "A Stitch-style online trigger: risk is the maximum token entropy observed before the horizon.",
        {"online.last_token_entropy"},
        _feature("online.last_token_entropy"),
    ),
    "low_confidence_high_nll_trigger": _Scorer(
        "A Stitch-style online trigger: risk is the maximum token NLL observed before the horizon.",
        {"online.last_token_nll"},
        _feature("online.last_token_nll"),
    ),
    "low_confidence_low_token_prob_trigger": _Scorer(
        "A Stitch-style online trigger: risk is the lowest generated-token probability observed before the horizon.",
        {"online.last_token_prob"},
        _negative_feature("online.last_token_prob"),
    ),
    "low_confidence_margin_collapse_trigger": _Scorer(
        "A Stitch-style online trigger: risk is the lowest top1-top2 margin observed before the horizon.",
        {"online.last_top1_top2_margin"},
        _negative_feature("online.last_top1_top2_margin"),
    ),
}


def _has_required_features(feature_names: list[str], required: set[str]) -> bool:
    available = set(feature_names)
    return required.issubset(available)


def _group_records(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    if not records:
        raise ValueError("Feature file is empty")
    grouped: dict[str, dict[str, Any]] = {}
    for record in records:
        online = dict(record.get("diagnostics", {}).get("online_generation", {}))
        source_id = str(online.get("source_sample_id") or record.get("pair_id") or record["id"])
        question_id = str(online.get("source_question_id") or online.get("source_pair_id") or record.get("pair_id") or source_id)
        feature_names = [str(name) for name in record["feature_names"]]
        row = {name: float(value) for name, value in zip(feature_names, record["feature_vector"])}
        group = grouped.setdefault(
            source_id,
            {"label": int(record["label"]), "question_id": question_id, "steps": []},
        )
        if int(record["label"]) != int(group["label"]):
            raise ValueError(f"Inconsistent labels inside answer group: {source_id}")
        group["steps"].append(
            {
                "step_index": int(online.get("step_index", len(group["steps"]) + 1)),
                "prefix_fraction": float(online.get("scalars", {}).get("prefix_fraction", 1.0)),
                "features": row,
            }
        )
    for group in grouped.values():
        group["steps"].sort(key=lambda step: (step["step_index"], step["prefix_fraction"]))
    return grouped


def _bounded_steps(steps: list[dict[str, Any]], horizon: float) -> list[dict[str, Any]]:
    bounded = [step for step in steps if float(step["prefix_fraction"]) <= horizon + 1e-12]
    return bounded if bounded else [steps[0]]


def _score_groups(
    group_ids: list[str],
    groups: dict[str, dict[str, Any]],
    scorer: Callable[[dict[str, float]], float],
    horizon: float,
) -> np.ndarray:
    scores: list[float] = []
    for group_id in group_ids:
        steps = _bounded_steps(groups[group_id]["steps"], horizon)
        scores.append(float(scorer(steps[-1]["features"])))
    return np.asarray(scores, dtype=np.float64)


def _score_trigger_groups(
    group_ids: list[str],
    groups: dict[str, dict[str, Any]],
    scorer: Callable[[dict[str, float]], float],
    horizon: float,
) -> np.ndarray:
    scores: list[float] = []
    for group_id in group_ids:
        steps = _bounded_steps(groups[group_id]["steps"], horizon)
        scores.append(max(float(scorer(step["features"])) for step in steps))
    return np.asarray(scores, dtype=np.float64)


def _eligible_trigger_groups(groups: dict[str, dict[str, Any]], *, checkpoint: int) -> list[str]:
    return [
        group_id
        for group_id, group in groups.items()
        if max(int(step["step_index"]) for step in group["steps"]) > checkpoint
    ]


def _token_checkpoint_trigger_metrics(
    *,
    groups: dict[str, dict[str, Any]],
    scorer: Callable[[dict[str, float]], float],
    checkpoint: int,
) -> dict[str, Any]:
    eligible = _eligible_trigger_groups(groups, checkpoint=checkpoint)
    labels = np.asarray([int(groups[group_id]["label"]) for group_id in eligible], dtype=np.int64)
    scores = np.asarray(
        [
            max(
                float(scorer(step["features"]))
                for step in groups[group_id]["steps"]
                if int(step["step_index"]) <= checkpoint
            )
            for group_id in eligible
        ],
        dtype=np.float64,
    )
    metrics = _metrics_dict(labels, scores)
    return {
        **metrics,
        "eligible_answers": int(len(eligible)),
        "coverage": float(len(eligible) / max(len(groups), 1)),
        "positive_rate": float(labels.mean()) if labels.size else None,
    }


def _fixed_fpr_token_trigger_metrics(
    *,
    groups: dict[str, dict[str, Any]],
    scorer: Callable[[dict[str, float]], float],
    checkpoint: int,
    target_fpr: float,
    calibration_groups: dict[str, dict[str, Any]] | None,
) -> dict[str, Any]:
    threshold_groups = calibration_groups or groups
    calibration_negative_scores = []
    for group_id in _eligible_trigger_groups(threshold_groups, checkpoint=checkpoint):
        group = threshold_groups[group_id]
        if int(group["label"]) != 0:
            continue
        calibration_negative_scores.append(
            max(
                float(scorer(step["features"]))
                for step in group["steps"]
                if int(step["step_index"]) <= checkpoint
            )
        )
    threshold = _threshold_for_group_fpr(calibration_negative_scores, target_fpr=target_fpr)
    eligible = _eligible_trigger_groups(groups, checkpoint=checkpoint)
    positives = [groups[group_id] for group_id in eligible if int(groups[group_id]["label"]) == 1]
    negatives = [groups[group_id] for group_id in eligible if int(groups[group_id]["label"]) == 0]
    negative_alerts = 0
    for group in negatives:
        if any(
            float(scorer(step["features"])) >= threshold
            for step in group["steps"]
            if int(step["step_index"]) <= checkpoint
        ):
            negative_alerts += 1
    positive_alert_steps: list[int] = []
    positive_leads: list[int] = []
    for group in positives:
        final_step = max(int(step["step_index"]) for step in group["steps"])
        alert_step = next(
            (
                int(step["step_index"])
                for step in group["steps"]
                if int(step["step_index"]) <= checkpoint
                and float(scorer(step["features"])) >= threshold
            ),
            None,
        )
        if alert_step is not None:
            positive_alert_steps.append(alert_step)
            positive_leads.append(final_step - alert_step)
    total_alerts = negative_alerts + len(positive_alert_steps)
    calibration_false_alerts = sum(score >= threshold for score in calibration_negative_scores)
    return {
        "target_fpr": float(target_fpr),
        "threshold": float(threshold),
        "threshold_source": "calibration" if calibration_groups is not None else "evaluation",
        "calibration_empirical_fpr": float(
            calibration_false_alerts / max(len(calibration_negative_scores), 1)
        ),
        "empirical_fpr": float(negative_alerts / max(len(negatives), 1)),
        "alert_recall": float(len(positive_alert_steps) / max(len(positives), 1)),
        "alert_precision": float(len(positive_alert_steps) / max(total_alerts, 1)),
        "avg_alert_step": float(np.mean(positive_alert_steps)) if positive_alert_steps else None,
        "avg_lead_tokens": float(np.mean(positive_leads)) if positive_leads else None,
        "eligible_answers": int(len(eligible)),
        "coverage": float(len(eligible) / max(len(groups), 1)),
        "num_positive": int(len(positives)),
        "num_negative": int(len(negatives)),
    }


def _fixed_fpr_trigger_metrics(
    *,
    groups: dict[str, dict[str, Any]],
    scorer: Callable[[dict[str, float]], float],
    target_fpr: float,
    max_prefix_fraction: float,
    calibration_groups: dict[str, dict[str, Any]] | None = None,
) -> dict[str, float]:
    if not 0.0 <= target_fpr <= 1.0:
        raise ValueError("target_fpr must be between 0 and 1")
    threshold_groups = calibration_groups or groups
    negative_max_scores = _negative_trigger_scores(
        threshold_groups,
        scorer=scorer,
        max_prefix_fraction=max_prefix_fraction,
    )
    threshold = _threshold_for_group_fpr(negative_max_scores, target_fpr=target_fpr)
    calibration_false_alerts = sum(float(score) >= threshold for score in negative_max_scores)

    positives: list[list[dict[str, Any]]] = []
    negatives: list[list[dict[str, Any]]] = []
    for group in groups.values():
        steps = _bounded_steps(group["steps"], max_prefix_fraction)
        if int(group["label"]) == 1:
            positives.append(steps)
        else:
            negatives.append(steps)
    if not positives or not negatives:
        return {
            "target_fpr": float(target_fpr),
            "threshold": float(threshold),
            "threshold_source": "calibration" if calibration_groups is not None else "evaluation",
            "calibration_empirical_fpr": 0.0 if not negative_max_scores else float(calibration_false_alerts / len(negative_max_scores)),
            "calibration_num_negative": float(len(negative_max_scores)),
            "empirical_fpr": 0.0,
            "alert_recall": 0.0,
            "alert_precision": 0.0,
            "avg_alert_prefix_fraction": 1.0,
            "avg_lead_fraction": 0.0,
            "num_alerted_positive": 0.0,
            "num_positive": float(len(positives)),
            "num_negative": float(len(negatives)),
        }

    neg_alerts = sum(any(float(scorer(step["features"])) >= threshold for step in steps) for steps in negatives)
    pos_alert_prefixes: list[float] = []
    for steps in positives:
        prefix = _first_trigger_prefix_fraction(steps, scorer=scorer, threshold=threshold)
        if prefix is not None:
            pos_alert_prefixes.append(prefix)
    all_alerts = neg_alerts + len(pos_alert_prefixes)
    precision = 0.0 if all_alerts == 0 else len(pos_alert_prefixes) / all_alerts
    avg_prefix = float(np.mean(pos_alert_prefixes)) if pos_alert_prefixes else 1.0
    return {
        "target_fpr": float(target_fpr),
        "threshold": float(threshold),
        "threshold_source": "calibration" if calibration_groups is not None else "evaluation",
        "calibration_empirical_fpr": 0.0 if not negative_max_scores else float(calibration_false_alerts / len(negative_max_scores)),
        "calibration_num_negative": float(len(negative_max_scores)),
        "empirical_fpr": float(neg_alerts / len(negatives)),
        "alert_recall": float(len(pos_alert_prefixes) / len(positives)),
        "alert_precision": float(precision),
        "avg_alert_prefix_fraction": avg_prefix,
        "avg_lead_fraction": float(1.0 - avg_prefix),
        "num_alerted_positive": float(len(pos_alert_prefixes)),
        "num_positive": float(len(positives)),
        "num_negative": float(len(negatives)),
    }


def _negative_trigger_scores(
    groups: dict[str, dict[str, Any]],
    *,
    scorer: Callable[[dict[str, float]], float],
    max_prefix_fraction: float,
) -> list[float]:
    scores: list[float] = []
    for group in groups.values():
        if int(group["label"]) == 0:
            steps = _bounded_steps(group["steps"], max_prefix_fraction)
            scores.append(max(float(scorer(step["features"])) for step in steps))
    return scores


def _threshold_for_group_fpr(negative_max_scores: list[float], *, target_fpr: float) -> float:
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
    return float(np.nextafter(descending[allowed_false_alerts], np.inf))


def _first_trigger_prefix_fraction(
    steps: list[dict[str, Any]],
    *,
    scorer: Callable[[dict[str, float]], float],
    threshold: float,
) -> float | None:
    for step in steps:
        if float(scorer(step["features"])) >= threshold:
            return float(step["prefix_fraction"])
    return None


def _metrics_dict(labels: np.ndarray, scores: np.ndarray) -> dict[str, float | None]:
    if len(np.unique(scores)) < 2:
        return {
            "auroc": None,
            "auprc": None,
            "accuracy": None,
            "f1": None,
            "precision": None,
            "recall": None,
            "constant_score": float(scores[0]) if scores.size else None,
        }
    metrics = compute_binary_metrics_from_scores(labels, scores)
    return {
        "auroc": float(metrics.auroc),
        "auprc": float(metrics.auprc),
        "accuracy": float(metrics.accuracy),
        "f1": float(metrics.f1),
        "precision": float(metrics.precision),
        "recall": float(metrics.recall),
    }


def _self_consistency_baseline(
    *,
    group_ids: list[str],
    groups: dict[str, dict[str, Any]],
    labels: np.ndarray,
    generations_path: Path,
) -> dict[str, Any]:
    answer_by_id: dict[str, str] = {}
    question_by_id: dict[str, str] = {}
    with generations_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            source_id = str(payload.get("source_sample_id") or payload.get("id"))
            meta = dict(payload.get("source_meta") or {})
            question_id = str(meta.get("source_question_id") or payload.get("source_pair_id") or source_id)
            answer_by_id[source_id] = _normalize_answer_text(str(payload.get("generated_answer") or ""))
            question_by_id[source_id] = question_id
    by_question: dict[str, list[str]] = {}
    for group_id in group_ids:
        question_id = question_by_id.get(group_id, str(groups[group_id]["question_id"]))
        by_question.setdefault(question_id, []).append(answer_by_id.get(group_id, ""))
    inconsistency_by_group: dict[str, float] = {}
    for group_id in group_ids:
        question_id = question_by_id.get(group_id, str(groups[group_id]["question_id"]))
        answers = by_question.get(question_id, [])
        if len(answers) <= 1:
            inconsistency_by_group[group_id] = 0.0
            continue
        counts: dict[str, int] = {}
        for answer in answers:
            counts[answer] = counts.get(answer, 0) + 1
        inconsistency_by_group[group_id] = 1.0 - max(counts.values()) / len(answers)
    scores = np.asarray([inconsistency_by_group[group_id] for group_id in group_ids], dtype=np.float64)
    return {
        "status": "ok",
        "description": "Answer-text self-consistency risk across multiple generations of the same source question.",
        "num_questions": len(by_question),
        "num_multi_generation_questions": int(sum(len(values) > 1 for values in by_question.values())),
        "answer_level": {"1.00": _metrics_dict(labels, scores)},
    }


def _normalize_answer_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


if __name__ == "__main__":
    raise SystemExit(main())
