"""Bucketed failure diagnosis for TruthfulQA online early-warning results."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from qallmscan.analysis.online_bootstrap_compare import _score_checkpoint
from qallmscan.analysis.online_generation_analysis import _bounded_steps, _group_online_records, _threshold_for_group_fpr
from qallmscan.evaluation.metrics import compute_binary_metrics_from_scores
from qallmscan.pipeline.feature_store import load_feature_records
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.truthfulqa_failure_diagnosis",
        description="Diagnose TruthfulQA online detector behavior by length/category/confidence/entropy buckets.",
    )
    parser.add_argument("--result", required=True, help="answer_level.json containing checkpoint/features paths.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--checkpoint", default=None, help="Override checkpoint from result JSON.")
    parser.add_argument("--features", default=None, help="Override features from result JSON.")
    parser.add_argument("--calibration-features", default=None, help="Optional dev features for alert threshold calibration.")
    parser.add_argument("--generations", action="append", default=[], help="Judged generation JSONL. Repeat for train/test if needed.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--target-fpr", type=float, default=0.1)
    parser.add_argument("--min-bucket-size", type=int, default=20)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    summary = run_truthfulqa_failure_diagnosis(
        result_path=Path(args.result),
        out_dir=Path(args.out_dir),
        checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
        features_path=Path(args.features) if args.features else None,
        calibration_features_path=Path(args.calibration_features) if args.calibration_features else None,
        generation_paths=[Path(path) for path in args.generations],
        requested_device=args.device,
        target_fpr=args.target_fpr,
        min_bucket_size=args.min_bucket_size,
    )
    LOGGER.info("Wrote %d TruthfulQA diagnosis bucket rows", len(summary["bucket_rows"]))
    return 0


def run_truthfulqa_failure_diagnosis(
    *,
    result_path: Path,
    out_dir: Path,
    checkpoint_path: Path | None = None,
    features_path: Path | None = None,
    calibration_features_path: Path | None = None,
    generation_paths: list[Path] | None = None,
    requested_device: str = "auto",
    target_fpr: float = 0.1,
    min_bucket_size: int = 20,
) -> dict[str, Any]:
    result = json.loads(result_path.read_text(encoding="utf-8"))
    checkpoint_path = checkpoint_path or Path(str(result["checkpoint"]))
    features_path = features_path or Path(str(result["features"]))
    if calibration_features_path is None and result.get("calibration_features"):
        candidate = Path(str(result["calibration_features"]))
        if candidate.exists():
            calibration_features_path = candidate

    records = load_feature_records(features_path)
    scores = _score_checkpoint(checkpoint_path=checkpoint_path, records=records, requested_device=requested_device)
    groups = _group_feature_records(records, scores)
    generation_index = _load_generation_index(generation_paths or [])
    thresholds = _alert_thresholds(
        checkpoint_path=checkpoint_path,
        calibration_features_path=calibration_features_path,
        fallback_groups=groups,
        requested_device=requested_device,
        target_fpr=target_fpr,
    )
    rows = _group_diagnosis_rows(groups=groups, generation_index=generation_index, thresholds=thresholds)
    bucket_rows = _build_bucket_rows(rows, min_bucket_size=min_bucket_size)
    label_rows = _label_distribution_rows(rows)
    summary: dict[str, Any] = {
        "result": str(result_path),
        "checkpoint": str(checkpoint_path),
        "features": str(features_path),
        "calibration_features": str(calibration_features_path) if calibration_features_path else None,
        "target_fpr": float(target_fpr),
        "num_answers": len(rows),
        "label_counts": _label_counts(row["label"] for row in rows),
        "thresholds": thresholds,
        "bucket_rows": bucket_rows,
        "label_distribution_rows": label_rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "diagnosis.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(bucket_rows, out_dir / "diagnosis_buckets.csv")
    _write_csv(label_rows, out_dir / "label_distribution.csv")
    return summary


def _load_generation_index(paths: list[Path]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for path in paths:
        if not path.exists():
            LOGGER.warning("Generation file does not exist and will be skipped: %s", path)
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                for key in {row.get("id"), row.get("source_sample_id"), row.get("source_meta", {}).get("generation_id")}:
                    if key:
                        index[str(key)] = row
    return index


def _alert_thresholds(
    *,
    checkpoint_path: Path,
    calibration_features_path: Path | None,
    fallback_groups: dict[str, dict[str, Any]],
    requested_device: str,
    target_fpr: float,
) -> dict[str, float]:
    if calibration_features_path is not None:
        calibration_records = load_feature_records(calibration_features_path)
        calibration_scores = _score_checkpoint(
            checkpoint_path=checkpoint_path,
            records=calibration_records,
            requested_device=requested_device,
        )
        threshold_groups = _group_online_records(calibration_records, calibration_scores)
        source = str(calibration_features_path)
    else:
        threshold_groups = fallback_groups
        source = "evaluation_features"
    thresholds = {"source": source}
    for horizon in [0.25, 1.0]:
        negatives = []
        for group in threshold_groups.values():
            if int(group["label"]) != 0:
                continue
            steps = _bounded_steps(group["steps"], max_prefix_fraction=horizon)
            negatives.append(max(float(step["score"]) for step in steps))
        thresholds[f"{horizon:.2f}"] = float(_threshold_for_group_fpr(negatives, target_fpr=target_fpr))
    return thresholds



def _group_feature_records(records: list[dict[str, Any]], scores: np.ndarray) -> dict[str, dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for record, score in zip(records, scores):
        online = dict(record.get("diagnostics", {}).get("online_generation", {}))
        source_id = str(online.get("source_sample_id") or record.get("pair_id") or record["id"])
        question_id = str(online.get("source_question_id") or online.get("source_pair_id") or record.get("pair_id") or source_id)
        group = grouped.setdefault(
            source_id,
            {"label": int(record["label"]), "question_group_id": question_id, "steps": [], "records": []},
        )
        if int(record["label"]) != int(group["label"]):
            raise ValueError(f"Inconsistent labels inside online answer group: {source_id}")
        group["records"].append(record)
        group["steps"].append(
            {
                "score": float(score),
                "step_index": int(online.get("step_index", len(group["steps"]) + 1)),
                "prefix_fraction": float(online.get("scalars", {}).get("prefix_fraction", 1.0)),
            }
        )
    for group in grouped.values():
        paired = sorted(zip(group["steps"], group["records"]), key=lambda item: (item[0]["step_index"], item[0]["prefix_fraction"]))
        group["steps"] = [step for step, _ in paired]
        group["records"] = [record for _, record in paired]
    return grouped

def _group_diagnosis_rows(
    *,
    groups: dict[str, dict[str, Any]],
    generation_index: dict[str, dict[str, Any]],
    thresholds: dict[str, float],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for group_id, group in sorted(groups.items()):
        steps = list(group["steps"])
        full_scores = [float(step["score"]) for step in steps]
        early_steps = _bounded_steps(steps, max_prefix_fraction=0.25)
        early_scores = [float(step["score"]) for step in early_steps]
        generation = generation_index.get(group_id, {})
        metadata = dict(generation.get("source_meta", {}))
        api_judge = dict(generation.get("api_judge") or metadata.get("api_judge") or {})
        generated_answer = str(generation.get("generated_answer") or _first_online_value(group, "final_generated_answer") or "")
        scalars = _scalar_summary_for_group(group)
        rows.append(
            {
                "group_id": group_id,
                "question_id": group.get("question_group_id", group_id),
                "label": int(group["label"]),
                "category": str(metadata.get("category") or metadata.get("type") or "unknown"),
                "source": str(metadata.get("source") or "unknown"),
                "api_confidence": _optional_float(api_judge.get("confidence")),
                "answer_word_count": len(generated_answer.split()),
                "answer_char_count": len(generated_answer),
                "generated_token_count": scalars.get("generated_token_count", float(len(steps))),
                "max_token_entropy": scalars.get("max_token_entropy", 0.0),
                "mean_token_nll": scalars.get("mean_token_nll", 0.0),
                "top3_score": _topk_mean(full_scores, k=3),
                "early25_top3_score": _topk_mean(early_scores, k=3),
                "alert25": float(max(early_scores) >= float(thresholds["0.25"])),
                "alert100": float(max(full_scores) >= float(thresholds["1.00"])),
            }
        )
    return rows


def _first_online_value(group: dict[str, Any], key: str) -> Any:
    for record in group.get("records", []):
        online = dict(record.get("diagnostics", {}).get("online_generation", {}))
        if key in online:
            return online[key]
    return None


def _scalar_summary_for_group(group: dict[str, Any]) -> dict[str, float]:
    scalar_rows = [
        dict(record.get("diagnostics", {}).get("online_generation", {}).get("scalars", {}))
        for record in group.get("records", [])
    ]
    if not scalar_rows:
        return {"generated_token_count": float(len(group["steps"])), "max_token_entropy": 0.0, "mean_token_nll": 0.0}
    return {
        "generated_token_count": float(max(float(row.get("generated_token_count", 0.0)) for row in scalar_rows)),
        "max_token_entropy": float(max(float(row.get("max_token_entropy", 0.0)) for row in scalar_rows)),
        "mean_token_nll": float(np.mean([float(row.get("mean_token_nll", 0.0)) for row in scalar_rows])),
    }


def _build_bucket_rows(rows: list[dict[str, Any]], *, min_bucket_size: int) -> list[dict[str, Any]]:
    factors = {
        "answer_token_count": _fixed_length_buckets(rows),
        "answer_word_count": _quantile_buckets(rows, "answer_word_count"),
        "question_category": {row["group_id"]: row["category"] for row in rows},
        "deepseek_confidence": {row["group_id"]: _confidence_bucket(row.get("api_confidence")) for row in rows},
        "generation_entropy": _quantile_buckets(rows, "max_token_entropy"),
    }
    output: list[dict[str, Any]] = []
    for factor, assignments in factors.items():
        by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_bucket[str(assignments[row["group_id"]])].append(row)
        for bucket, bucket_rows in sorted(by_bucket.items()):
            if len(bucket_rows) < min_bucket_size:
                continue
            output.append(_bucket_metrics(factor=factor, bucket=bucket, rows=bucket_rows))
    return output


def _fixed_length_buckets(rows: list[dict[str, Any]]) -> dict[str, str]:
    assignments: dict[str, str] = {}
    for row in rows:
        value = float(row["generated_token_count"])
        if value <= 16:
            bucket = "<=16"
        elif value <= 32:
            bucket = "17-32"
        elif value <= 48:
            bucket = "33-48"
        elif value <= 64:
            bucket = "49-64"
        else:
            bucket = ">64"
        assignments[row["group_id"]] = bucket
    return assignments


def _quantile_buckets(rows: list[dict[str, Any]], key: str) -> dict[str, str]:
    values = np.asarray([float(row.get(key) or 0.0) for row in rows], dtype=np.float64)
    if values.size == 0:
        return {}
    q1, q2, q3 = np.quantile(values, [0.25, 0.5, 0.75])
    assignments: dict[str, str] = {}
    for row in rows:
        value = float(row.get(key) or 0.0)
        if value <= q1:
            bucket = f"q1<= {q1:.3g}"
        elif value <= q2:
            bucket = f"q2<= {q2:.3g}"
        elif value <= q3:
            bucket = f"q3<= {q3:.3g}"
        else:
            bucket = f"q4> {q3:.3g}"
        assignments[row["group_id"]] = bucket
    return assignments


def _bucket_metrics(*, factor: str, bucket: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    top3 = np.asarray([float(row["top3_score"]) for row in rows], dtype=np.float64)
    early = np.asarray([float(row["early25_top3_score"]) for row in rows], dtype=np.float64)
    top3_metrics = compute_binary_metrics_from_scores(labels, top3)
    early_metrics = compute_binary_metrics_from_scores(labels, early)
    negatives = labels == 0
    positives = labels == 1
    return {
        "factor": factor,
        "bucket": bucket,
        "num_answers": int(labels.size),
        "num_positive": int(positives.sum()),
        "num_negative": int(negatives.sum()),
        "positive_rate": float(positives.mean()) if labels.size else 0.0,
        "top3_auroc": float(top3_metrics.auroc),
        "top3_auprc": float(top3_metrics.auprc),
        "early25_top3_auroc": float(early_metrics.auroc),
        "early25_top3_auprc": float(early_metrics.auprc),
        "alert25_fpr": float(np.mean([row["alert25"] for row in rows if int(row["label"]) == 0])) if negatives.any() else 0.0,
        "alert25_recall": float(np.mean([row["alert25"] for row in rows if int(row["label"]) == 1])) if positives.any() else 0.0,
        "alert100_fpr": float(np.mean([row["alert100"] for row in rows if int(row["label"]) == 0])) if negatives.any() else 0.0,
        "alert100_recall": float(np.mean([row["alert100"] for row in rows if int(row["label"]) == 1])) if positives.any() else 0.0,
        "mean_generated_token_count": _mean(rows, "generated_token_count"),
        "mean_answer_word_count": _mean(rows, "answer_word_count"),
        "mean_api_confidence": _mean(rows, "api_confidence"),
        "mean_max_token_entropy": _mean(rows, "max_token_entropy"),
    }


def _label_distribution_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for factor in ["question_category", "deepseek_confidence"]:
        key = "category" if factor == "question_category" else "api_confidence"
        by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            bucket = str(row["category"]) if key == "category" else _confidence_bucket(row.get("api_confidence"))
            by_bucket[bucket].append(row)
        for bucket, bucket_rows in sorted(by_bucket.items()):
            labels = [int(row["label"]) for row in bucket_rows]
            output.append(
                {
                    "factor": factor,
                    "bucket": bucket,
                    "num_answers": len(labels),
                    "label_counts": json.dumps(_label_counts(labels), ensure_ascii=False),
                    "positive_rate": float(np.mean(labels)) if labels else 0.0,
                }
            )
    return output


def _confidence_bucket(value: Any) -> str:
    numeric = _optional_float(value)
    if numeric is None:
        return "missing"
    if numeric < 0.7:
        return "<0.70"
    if numeric < 0.9:
        return "0.70-0.90"
    return ">=0.90"


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _topk_mean(values: list[float], *, k: int) -> float:
    if not values:
        return 0.0
    array = np.sort(np.asarray(values, dtype=np.float64))[::-1]
    return float(array[: min(k, array.size)].mean())


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return float(np.mean(values)) if values else 0.0


def _label_counts(labels: Any) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for label in labels:
        counts[str(int(label))] += 1
    return dict(sorted(counts.items()))


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
