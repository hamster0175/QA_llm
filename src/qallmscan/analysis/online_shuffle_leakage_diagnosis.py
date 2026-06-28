"""Diagnostics for unexpectedly strong shuffled-label online baselines."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from qallmscan.pipeline.feature_store import load_feature_records
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.online_shuffle_leakage_diagnosis",
        description="Diagnose shuffled-label baselines for leakage, overlap, and label-shuffle effectiveness.",
    )
    parser.add_argument("--train-features", required=True, help="Original train feature file.")
    parser.add_argument("--shuffled-train-features", required=True, help="Train feature file after answer-level label shuffle.")
    parser.add_argument("--test-features", required=True, help="Original test feature file.")
    parser.add_argument("--shuffled-result", default=None, help="Optional shuffled-label answer_level.json.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)
    result = run_shuffle_leakage_diagnosis(
        train_features_path=Path(args.train_features),
        shuffled_train_features_path=Path(args.shuffled_train_features),
        test_features_path=Path(args.test_features),
        shuffled_result_path=Path(args.shuffled_result) if args.shuffled_result else None,
        out_path=Path(args.out),
    )
    LOGGER.info("Shuffle diagnosis complete: %s", result["verdict"])
    return 0


def run_shuffle_leakage_diagnosis(
    *,
    train_features_path: Path,
    shuffled_train_features_path: Path,
    test_features_path: Path,
    out_path: Path,
    shuffled_result_path: Path | None = None,
) -> dict[str, Any]:
    train = _group_records(load_feature_records(train_features_path))
    shuffled = _group_records(load_feature_records(shuffled_train_features_path))
    test = _group_records(load_feature_records(test_features_path))
    if sorted(train) != sorted(shuffled):
        raise ValueError("Original and shuffled train answer groups do not match")

    original_labels = np.asarray([train[group_id]["label"] for group_id in sorted(train)], dtype=np.int64)
    shuffled_labels = np.asarray([shuffled[group_id]["label"] for group_id in sorted(shuffled)], dtype=np.int64)
    unchanged = original_labels == shuffled_labels
    expected_unchanged = _expected_unchanged_fraction(original_labels)

    train_questions = {group["question_id"] for group in train.values()}
    test_questions = {group["question_id"] for group in test.values()}
    overlap_questions = sorted(train_questions & test_questions)

    train_hashes = _feature_hash_counts(train)
    test_hashes = _feature_hash_counts(test)
    duplicate_hashes = sorted(set(train_hashes) & set(test_hashes))

    shuffled_metrics = _extract_shuffled_metrics(shuffled_result_path) if shuffled_result_path else {}
    warnings = []
    top3 = shuffled_metrics.get("answer_top3_mean_auroc")
    early25 = shuffled_metrics.get("early25_top3_mean_auroc")
    if top3 is not None and float(top3) > 0.60:
        warnings.append("shuffled-label answer top3 AUROC is above 0.60; treat as a potential leakage or instability warning.")
    if early25 is not None and float(early25) > 0.60:
        warnings.append("shuffled-label early-25 top3 AUROC is above 0.60; inspect split/label/feature artifacts.")
    if overlap_questions:
        warnings.append("train/test source_question_id overlap is non-empty.")
    if duplicate_hashes:
        warnings.append("exact duplicate final-step feature vectors appear in both train and test.")
    if float(np.mean(unchanged)) > expected_unchanged + 0.10:
        warnings.append("shuffle left more labels unchanged than expected from class balance.")

    result = {
        "train_features": str(train_features_path),
        "shuffled_train_features": str(shuffled_train_features_path),
        "test_features": str(test_features_path),
        "shuffled_result": str(shuffled_result_path) if shuffled_result_path else None,
        "train": _group_summary(train),
        "shuffled_train": _group_summary(shuffled),
        "test": _group_summary(test),
        "label_shuffle": {
            "num_answers": int(original_labels.size),
            "original_label_counts": _label_counts(original_labels),
            "shuffled_label_counts": _label_counts(shuffled_labels),
            "unchanged_count": int(unchanged.sum()),
            "unchanged_fraction": float(np.mean(unchanged)),
            "expected_unchanged_fraction_from_class_balance": float(expected_unchanged),
            "changed_count": int((~unchanged).sum()),
            "changed_fraction": float(np.mean(~unchanged)),
        },
        "split_overlap": {
            "num_train_questions": len(train_questions),
            "num_test_questions": len(test_questions),
            "num_overlapping_questions": len(overlap_questions),
            "overlapping_question_examples": overlap_questions[:20],
        },
        "feature_duplicate_check": {
            "num_train_final_step_hashes": len(train_hashes),
            "num_test_final_step_hashes": len(test_hashes),
            "num_shared_final_step_hashes": len(duplicate_hashes),
            "shared_hash_examples": duplicate_hashes[:20],
        },
        "shuffled_result_metrics": shuffled_metrics,
        "warnings": warnings,
        "verdict": "needs_investigation" if warnings else "no_obvious_leakage_found",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _group_records(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for record in records:
        online = dict(record.get("diagnostics", {}).get("online_generation", {}))
        source_id = str(online.get("source_sample_id") or record.get("pair_id") or record["id"])
        question_id = str(online.get("source_question_id") or online.get("source_pair_id") or record.get("pair_id") or source_id)
        group = grouped.setdefault(source_id, {"label": int(record["label"]), "question_id": question_id, "steps": []})
        if int(record["label"]) != int(group["label"]):
            raise ValueError(f"Inconsistent labels inside answer group: {source_id}")
        group["steps"].append(
            {
                "step_index": int(online.get("step_index", len(group["steps"]) + 1)),
                "feature_vector": np.asarray(record["feature_vector"], dtype=np.float64),
            }
        )
    for group in grouped.values():
        group["steps"].sort(key=lambda step: step["step_index"])
    return grouped


def _group_summary(groups: dict[str, dict[str, Any]]) -> dict[str, Any]:
    labels = np.asarray([group["label"] for group in groups.values()], dtype=np.int64)
    questions = [group["question_id"] for group in groups.values()]
    step_counts = [len(group["steps"]) for group in groups.values()]
    return {
        "num_answers": len(groups),
        "num_questions": len(set(questions)),
        "label_counts": _label_counts(labels),
        "answers_per_question": dict(sorted(Counter(questions).items())[:5]),
        "step_count_min": int(min(step_counts)) if step_counts else 0,
        "step_count_median": float(np.median(step_counts)) if step_counts else 0.0,
        "step_count_max": int(max(step_counts)) if step_counts else 0,
    }


def _label_counts(labels: np.ndarray) -> dict[str, int]:
    return {str(int(label)): int(count) for label, count in sorted(Counter(int(x) for x in labels).items())}


def _expected_unchanged_fraction(labels: np.ndarray) -> float:
    counts = Counter(int(label) for label in labels)
    total = float(labels.size)
    if total == 0:
        return 0.0
    return float(sum((count / total) ** 2 for count in counts.values()))


def _feature_hash_counts(groups: dict[str, dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for group in groups.values():
        vector = np.asarray(group["steps"][-1]["feature_vector"], dtype=np.float64)
        digest = hashlib.sha1(np.round(vector, decimals=10).tobytes()).hexdigest()
        counts[digest] = counts.get(digest, 0) + 1
    return counts


def _extract_shuffled_metrics(path: Path | None) -> dict[str, float]:
    if path is None or not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics: dict[str, float] = {}
    try:
        metrics["answer_top3_mean_auroc"] = float(payload["answer_level"]["top3_mean"]["auroc"])
        metrics["answer_last_auroc"] = float(payload["answer_level"]["last"]["auroc"])
        metrics["early25_top3_mean_auroc"] = float(payload["early_warning"]["0.25"]["top3_mean"]["auroc"])
    except KeyError:
        pass
    return metrics


if __name__ == "__main__":
    raise SystemExit(main())
