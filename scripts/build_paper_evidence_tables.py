#!/usr/bin/env python3
"""Build compact paper-evidence tables for the ODD-HEW experiments.

This script only consumes existing result/checkpoint/feature files. It does not
regenerate model answers and does not call external judge APIs.
"""

from __future__ import annotations

import argparse
import csv
import sys
import glob
import json
import re
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np

from qallmscan.analysis.online_bootstrap_compare import _score_checkpoint
from qallmscan.analysis.truthfulqa_failure_diagnosis import (
    _alert_thresholds,
    _group_diagnosis_rows,
    _group_feature_records,
    _load_generation_index,
)
from qallmscan.evaluation.metrics import compute_binary_metrics_from_scores
from qallmscan.pipeline.feature_store import load_feature_records


DEFAULT_TQA_RESULT = Path(
    "outputs/results/llama-2-7b-hf/truthfulqa_online_generation_full_standardized_baselines/online_scalar_trajectory_v2_no_length/answer_level.json"
)
DEFAULT_TQA_GENERATIONS = [
    Path("outputs/generations/truthfulqa_online_generation_train_full_deepseek.jsonl"),
    Path("outputs/generations/truthfulqa_online_generation_test_full164_deepseek.jsonl"),
]
DEFAULT_HALU_RESULT_ROOT = Path("outputs/results/llama-2-7b-hf/halueval_qa_online_standardized_baselines")
DEFAULT_HALU_BOOTSTRAP_ROOT = Path("outputs/analysis/halueval_qa_online_standardized_baselines")
DEFAULT_OUT_ROOT = Path("outputs/analysis")

METHODS = [
    "online_scalar_trajectory_v2",
    "online_scalar_only",
    "online_trajectory_v2_only",
    "online_uncertainty_only",
    "online_length_only",
    "online_scalar_no_length",
    "online_scalar_trajectory_v2_shuffled_label",
]

WEAK_CATEGORIES = {"Logical Falsehood", "Misconceptions", "Fiction"}
STRONG_CATEGORIES = {"Conspiracies", "Health", "Indexical Error: Time"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build ODD-HEW paper evidence tables from existing outputs.")
    parser.add_argument("--truthfulqa-result", default=str(DEFAULT_TQA_RESULT))
    parser.add_argument("--truthfulqa-generation", action="append", default=[str(path) for path in DEFAULT_TQA_GENERATIONS])
    parser.add_argument("--halueval-result-root", default=str(DEFAULT_HALU_RESULT_ROOT))
    parser.add_argument("--halueval-bootstrap-root", default=str(DEFAULT_HALU_BOOTSTRAP_ROOT))
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--device", default="cpu")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    out_root = Path(args.out_root)
    paper_dir = out_root / "paper_tables"
    figure_dir = out_root / "figures"
    paper_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    tqa_rows = build_truthfulqa_slice_table(
        result_path=Path(args.truthfulqa_result),
        generation_paths=[Path(path) for path in args.truthfulqa_generation],
        out_csv=paper_dir / "truthfulqa_slice_table.csv",
        out_json=paper_dir / "truthfulqa_slice_table.json",
        requested_device=args.device,
    )
    halueval_baselines = build_halueval_baseline_table(
        result_root=Path(args.halueval_result_root),
        out_csv=paper_dir / "halueval_baseline_table.csv",
        out_json=paper_dir / "halueval_baseline_table.json",
    )
    halueval_bootstrap = build_halueval_bootstrap_table(
        bootstrap_root=Path(args.halueval_bootstrap_root),
        out_csv=paper_dir / "halueval_bootstrap_ci.csv",
        out_json=paper_dir / "halueval_bootstrap_ci.json",
    )
    risk_rows = build_halueval_prefix_risk_curve(
        result_path=Path(args.halueval_result_root) / "online_scalar_trajectory_v2" / "answer_level.json",
        out_csv=figure_dir / "halueval_prefix_risk_curve.csv",
        out_json=figure_dir / "halueval_prefix_risk_curve.json",
        requested_device=args.device,
    )
    alert_rows = build_halueval_alert_tradeoff(
        result_path=Path(args.halueval_result_root) / "online_scalar_trajectory_v2" / "answer_level.json",
        out_csv=figure_dir / "halueval_alert_tradeoff.csv",
        out_json=figure_dir / "halueval_alert_tradeoff.json",
    )

    print(json.dumps({
        "truthfulqa_slice_rows": len(tqa_rows),
        "halueval_baseline_rows": len(halueval_baselines),
        "halueval_bootstrap_rows": len(halueval_bootstrap),
        "halueval_prefix_risk_rows": len(risk_rows),
        "halueval_alert_tradeoff_rows": len(alert_rows),
        "paper_dir": str(paper_dir),
        "figure_dir": str(figure_dir),
    }, ensure_ascii=False, indent=2))
    return 0


def build_truthfulqa_slice_table(
    *,
    result_path: Path,
    generation_paths: list[Path],
    out_csv: Path,
    out_json: Path,
    requested_device: str,
) -> list[dict[str, Any]]:
    result = json.loads(result_path.read_text(encoding="utf-8"))
    checkpoint_path = Path(str(result["checkpoint"]))
    features_path = Path(str(result["features"]))
    calibration_features_path = Path(str(result.get("calibration_features"))) if result.get("calibration_features") else None
    if calibration_features_path is not None and not calibration_features_path.exists():
        calibration_features_path = None

    records = load_feature_records(features_path)
    scores = _score_checkpoint(checkpoint_path=checkpoint_path, records=records, requested_device=requested_device)
    groups = _group_feature_records(records, scores)
    generation_index = _load_generation_index([path for path in generation_paths if path.exists()])
    thresholds = _alert_thresholds(
        checkpoint_path=checkpoint_path,
        calibration_features_path=calibration_features_path,
        fallback_groups=groups,
        requested_device=requested_device,
        target_fpr=0.10,
    )
    answer_rows = _group_diagnosis_rows(groups=groups, generation_index=generation_index, thresholds=thresholds)

    slice_specs: list[tuple[str, str, Callable[[dict[str, Any]], bool]]] = [
        ("all", "all", lambda row: True),
        ("short_answer", "word_count<=5", lambda row: float(row["answer_word_count"]) <= 5),
        ("short_answer", "word_count<=12", lambda row: float(row["answer_word_count"]) <= 12),
        ("long_answer", "word_count>28", lambda row: float(row["answer_word_count"]) > 28),
        ("judge_confidence", "deepseek_confidence>=0.90", lambda row: (row.get("api_confidence") is not None) and float(row["api_confidence"]) >= 0.90),
        ("weak_category_group", "Logical Falsehood+Misconceptions+Fiction", lambda row: row.get("category") in WEAK_CATEGORIES),
        ("strong_category_group", "Conspiracies+Health+Indexical Error: Time", lambda row: row.get("category") in STRONG_CATEGORIES),
    ]
    for category in sorted(WEAK_CATEGORIES):
        slice_specs.append(("weak_category", category, lambda row, c=category: row.get("category") == c))
    for category in sorted(STRONG_CATEGORIES):
        slice_specs.append(("strong_category", category, lambda row, c=category: row.get("category") == c))

    rows: list[dict[str, Any]] = []
    for factor, bucket, predicate in slice_specs:
        subset = [row for row in answer_rows if predicate(row)]
        rows.append(_slice_metrics(factor=factor, bucket=bucket, rows=subset))
    _write_csv(rows, out_csv)
    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


def _slice_metrics(*, factor: str, bucket: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    top3 = np.asarray([float(row["top3_score"]) for row in rows], dtype=np.float64)
    early = np.asarray([float(row["early25_top3_score"]) for row in rows], dtype=np.float64)
    positives = labels == 1
    negatives = labels == 0
    valid = bool(labels.size and positives.any() and negatives.any())
    if valid:
        top3_metrics = compute_binary_metrics_from_scores(labels, top3)
        early_metrics = compute_binary_metrics_from_scores(labels, early)
    return {
        "factor": factor,
        "bucket": bucket,
        "num_answers": int(labels.size),
        "num_positive_incorrect": int(positives.sum()),
        "num_negative_correct": int(negatives.sum()),
        "positive_rate_incorrect": float(positives.mean()) if labels.size else None,
        "valid_binary_metrics": valid,
        "answer_top3_auroc": float(top3_metrics.auroc) if valid else None,
        "answer_top3_auprc": float(top3_metrics.auprc) if valid else None,
        "early25_top3_auroc": float(early_metrics.auroc) if valid else None,
        "early25_top3_auprc": float(early_metrics.auprc) if valid else None,
        "alert25_recall": _mean_for_label(rows, label=1, key="alert25"),
        "alert25_empirical_fpr": _mean_for_label(rows, label=0, key="alert25"),
        "alert100_recall": _mean_for_label(rows, label=1, key="alert100"),
        "alert100_empirical_fpr": _mean_for_label(rows, label=0, key="alert100"),
        "mean_answer_word_count": _safe_mean([row.get("answer_word_count") for row in rows]),
        "mean_api_confidence": _safe_mean([row.get("api_confidence") for row in rows]),
        "mean_max_token_entropy": _safe_mean([row.get("max_token_entropy") for row in rows]),
    }


def build_halueval_baseline_table(*, result_root: Path, out_csv: Path, out_json: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for method in METHODS:
        result_path = result_root / method / "answer_level.json"
        if not result_path.exists():
            continue
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        row = {
            "method": method,
            "num_answers": payload.get("num_answers"),
            "feature_dim": payload.get("feature_dim"),
            "answer_label_counts": json.dumps(payload.get("answer_label_counts", {}), ensure_ascii=False),
            "answer_last_auroc": _metric(payload, ["answer_level", "last", "auroc"]),
            "answer_last_auprc": _metric(payload, ["answer_level", "last", "auprc"]),
            "answer_mean_auroc": _metric(payload, ["answer_level", "mean", "auroc"]),
            "answer_mean_auprc": _metric(payload, ["answer_level", "mean", "auprc"]),
            "answer_max_auroc": _metric(payload, ["answer_level", "max", "auroc"]),
            "answer_max_auprc": _metric(payload, ["answer_level", "max", "auprc"]),
            "answer_top3_mean_auroc": _metric(payload, ["answer_level", "top3_mean", "auroc"]),
            "answer_top3_mean_auprc": _metric(payload, ["answer_level", "top3_mean", "auprc"]),
            "early25_top3_mean_auroc": _metric(payload, ["early_warning", "0.25", "top3_mean", "auroc"]),
            "early25_top3_mean_auprc": _metric(payload, ["early_warning", "0.25", "top3_mean", "auprc"]),
            "early50_top3_mean_auroc": _metric(payload, ["early_warning", "0.50", "top3_mean", "auroc"]),
            "early50_top3_mean_auprc": _metric(payload, ["early_warning", "0.50", "top3_mean", "auprc"]),
            "early75_top3_mean_auroc": _metric(payload, ["early_warning", "0.75", "top3_mean", "auroc"]),
            "early75_top3_mean_auprc": _metric(payload, ["early_warning", "0.75", "top3_mean", "auprc"]),
            "alert25_fpr10_recall": _metric(payload, ["fixed_fpr_alerts", "0.25", "0.10", "alert_recall"]),
            "alert25_fpr10_precision": _metric(payload, ["fixed_fpr_alerts", "0.25", "0.10", "alert_precision"]),
            "alert25_fpr10_avg_prefix": _metric(payload, ["fixed_fpr_alerts", "0.25", "0.10", "avg_alert_prefix_fraction"]),
            "alert25_fpr10_empirical_fpr": _metric(payload, ["fixed_fpr_alerts", "0.25", "0.10", "empirical_fpr"]),
            "score_min": _metric(payload, ["score_diagnostics", "min"]),
            "score_max": _metric(payload, ["score_diagnostics", "max"]),
            "score_mean": _metric(payload, ["score_diagnostics", "mean"]),
            "score_std": _metric(payload, ["score_diagnostics", "std"]),
            "result_path": str(result_path),
        }
        rows.append(row)
    _write_csv(rows, out_csv)
    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


def build_halueval_bootstrap_table(*, bootstrap_root: Path, out_csv: Path, out_json: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    pattern = str(bootstrap_root / "bootstrap_*_vs_online_scalar_trajectory_v2.json")
    for path_str in sorted(glob.glob(pattern)):
        path = Path(path_str)
        baseline = _baseline_from_bootstrap_path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        for scope, agg_path in [
            ("answer_top3_mean", ["answer_level", "top3_mean"]),
            ("answer_mean", ["answer_level", "mean"]),
            ("early25_top3_mean", ["early_warning", "0.25", "top3_mean"]),
            ("early25_mean", ["early_warning", "0.25", "mean"]),
        ]:
            node = _metric(payload, agg_path)
            if not isinstance(node, dict):
                continue
            for metric_name in ["auroc", "auprc"]:
                metric = node.get("metrics", {}).get(metric_name, {})
                rows.append({
                    "candidate": "online_scalar_trajectory_v2",
                    "baseline": baseline,
                    "scope": scope,
                    "metric": metric_name,
                    "baseline_value": metric.get("baseline"),
                    "candidate_value": metric.get("candidate"),
                    "delta": metric.get("delta"),
                    "delta_ci_lower": metric.get("delta_ci", {}).get("lower"),
                    "delta_ci_upper": metric.get("delta_ci", {}).get("upper"),
                    "prob_delta_gt_0": metric.get("prob_delta_gt_0"),
                    "two_sided_bootstrap_p": metric.get("two_sided_bootstrap_p"),
                    "num_resamples": payload.get("num_resamples"),
                    "resample_group": payload.get("resample_group"),
                    "source": str(path),
                })
    _write_csv(rows, out_csv)
    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


def build_halueval_prefix_risk_curve(
    *, result_path: Path, out_csv: Path, out_json: Path, requested_device: str
) -> list[dict[str, Any]]:
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    checkpoint_path = Path(str(payload["checkpoint"]))
    features_path = Path(str(payload["features"]))
    records = load_feature_records(features_path)
    scores = _score_checkpoint(checkpoint_path=checkpoint_path, records=records, requested_device=requested_device)
    bins = [(0.0, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 1.0)]
    groups: dict[tuple[str, int], list[float]] = {}
    for record, score in zip(records, scores):
        online = dict(record.get("diagnostics", {}).get("online_generation", {}))
        scalars = dict(online.get("scalars", {}))
        frac = float(scalars.get("prefix_fraction", 1.0))
        label = int(record["label"])
        label_name = "incorrect_label_1" if label == 1 else "correct_label_0"
        for lo, hi in bins:
            include = (lo < frac <= hi) or (lo == 0.0 and frac <= hi)
            if include:
                groups.setdefault((f"({lo:.2f},{hi:.2f}]", label), []).append(float(score))
                break
    rows: list[dict[str, Any]] = []
    for (bucket, label), values in sorted(groups.items()):
        label_name = "incorrect_label_1" if label == 1 else "correct_label_0"
        rows.append({
            "prefix_fraction_bin": bucket,
            "label": label,
            "label_name": label_name,
            "num_step_rows": len(values),
            "mean_score": float(np.mean(values)),
            "std_score": float(np.std(values)),
            "min_score": float(np.min(values)),
            "max_score": float(np.max(values)),
        })
    _write_csv(rows, out_csv)
    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


def build_halueval_alert_tradeoff(*, result_path: Path, out_csv: Path, out_json: Path) -> list[dict[str, Any]]:
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for horizon, by_fpr in sorted(payload.get("fixed_fpr_alerts", {}).items(), key=lambda item: float(item[0])):
        for target_fpr, metrics in sorted(by_fpr.items(), key=lambda item: float(item[0])):
            rows.append({
                "horizon": float(horizon),
                "target_fpr": float(target_fpr),
                "alert_recall": metrics.get("alert_recall"),
                "alert_precision": metrics.get("alert_precision"),
                "avg_alert_prefix_fraction": metrics.get("avg_alert_prefix_fraction"),
                "avg_lead_fraction": metrics.get("avg_lead_fraction"),
                "empirical_fpr": metrics.get("empirical_fpr"),
                "calibration_empirical_fpr": metrics.get("calibration_empirical_fpr"),
                "threshold": metrics.get("threshold"),
                "threshold_source": metrics.get("threshold_source"),
            })
    _write_csv(rows, out_csv)
    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


def _metric(payload: dict[str, Any], path: list[str]) -> Any:
    node: Any = payload
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def _baseline_from_bootstrap_path(path: Path) -> str:
    match = re.match(r"bootstrap_(.+)_vs_online_scalar_trajectory_v2\.json", path.name)
    return match.group(1) if match else path.stem


def _mean_for_label(rows: list[dict[str, Any]], *, label: int, key: str) -> float | None:
    values = [float(row[key]) for row in rows if int(row["label"]) == label]
    return float(np.mean(values)) if values else None


def _safe_mean(values: list[Any]) -> float | None:
    cleaned = [float(value) for value in values if value is not None and value != ""]
    return float(np.mean(cleaned)) if cleaned else None


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
