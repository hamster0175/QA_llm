#!/usr/bin/env python
"""Build compact paper-facing tables for ODD-HEW evidence."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


RESULTS = {
    "sciq": Path("outputs/results/llama-2-7b-hf/sciq_online_standardized_baselines"),
    "sciq_non_empty": Path("outputs/results/llama-2-7b-hf/sciq_online_non_empty_strict"),
    "halueval": Path("outputs/results/llama-2-7b-hf/halueval_qa_online_standardized_baselines"),
    "halueval_non_empty": Path("outputs/results/llama-2-7b-hf/halueval_qa_online_non_empty_strict"),
    "truthfulqa_5x": Path("outputs/results/llama-2-7b-hf/truthfulqa_online_5x"),
    "triviaqa": Path("outputs/results/llama-2-7b-hf/triviaqa_online_standardized_baselines"),
    "triviaqa_non_empty": Path("outputs/results/llama-2-7b-hf/triviaqa_online_non_empty_strict"),
}

BOOTSTRAP_ROOTS = {
    "sciq": Path("outputs/analysis/sciq_online_standardized_baselines"),
    "sciq_non_empty": Path("outputs/analysis/sciq_online_non_empty_strict"),
    "halueval": Path("outputs/analysis/halueval_qa_online_standardized_baselines"),
    "halueval_non_empty": Path("outputs/analysis/halueval_qa_online_non_empty_strict"),
    "truthfulqa_5x": Path("outputs/analysis/truthfulqa_online_5x"),
    "triviaqa": Path("outputs/analysis/triviaqa_online_standardized_baselines"),
    "triviaqa_non_empty": Path("outputs/analysis/triviaqa_online_non_empty_strict"),
}

STRICT_DATASETS = {
    "sciq": {
        "full": Path("outputs/results/llama-2-7b-hf/sciq_online_standardized_baselines"),
        "non_empty_strict": Path("outputs/results/llama-2-7b-hf/sciq_online_non_empty_strict"),
    },
    "halueval": {
        "full": Path("outputs/results/llama-2-7b-hf/halueval_qa_online_standardized_baselines"),
        "non_empty_strict": Path("outputs/results/llama-2-7b-hf/halueval_qa_online_non_empty_strict"),
    },
    "triviaqa": {
        "full": Path("outputs/results/llama-2-7b-hf/triviaqa_online_standardized_baselines"),
        "non_empty_strict": Path("outputs/results/llama-2-7b-hf/triviaqa_online_non_empty_strict"),
    },
}

STRICT_BOOTSTRAP_ROOTS = {
    "sciq": {
        "full": Path("outputs/analysis/sciq_online_standardized_baselines"),
        "non_empty_strict": Path("outputs/analysis/sciq_online_non_empty_strict"),
    },
    "halueval": {
        "full": Path("outputs/analysis/halueval_qa_online_standardized_baselines"),
        "non_empty_strict": Path("outputs/analysis/halueval_qa_online_non_empty_strict"),
    },
    "triviaqa": {
        "full": Path("outputs/analysis/triviaqa_online_standardized_baselines"),
        "non_empty_strict": Path("outputs/analysis/triviaqa_online_non_empty_strict"),
    },
}

EMPTY_DIAGNOSTICS = {
    "sciq": {
        "full": Path("outputs/analysis/sciq_online_non_empty_strict/generation_failure_oracle_baselines.json"),
    },
    "halueval": {
        "full": Path("outputs/analysis/halueval_qa_online_non_empty_strict/generation_failure_oracle_baselines.json"),
    },
    "triviaqa": {
        "full": Path("outputs/analysis/triviaqa_online_non_empty_strict/generation_failure_oracle_baselines.json"),
    },
}

STRICT_METHODS = {
    "online_length_only": "only length/progress: generated token count, step position, prefix fraction, max generation length",
    "online_uncertainty_only": "only current uncertainty: token NLL, entropy, top1 probability, top1-top2 margin",
    "online_scalar_only": "current uncertainty plus length/progress scalar features",
    "online_trajectory_v2_only": "only dynamic trajectory changes: slopes, recent-window stats, spikes, confidence drops, early aggregates",
    "online_scalar_no_length": "current uncertainty with length/progress variables removed",
    "online_scalar_trajectory_v2": "current uncertainty plus dynamic trajectory changes",
    "online_scalar_trajectory_v2_no_length": "current uncertainty plus dynamic trajectory changes with length/progress variables removed",
    "online_scalar_trajectory_v2_shuffled_label": "shuffled training labels with the same full feature set",
}

OUT_ROOT = Path("outputs/analysis/paper_tables")


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    main_rows = []
    for dataset, root in RESULTS.items():
        main_rows.extend(_collect_result_rows(dataset, root))
    _write_json_csv(OUT_ROOT / "odd_hew_main_results", main_rows)

    bootstrap_rows = []
    for dataset, root in BOOTSTRAP_ROOTS.items():
        bootstrap_rows.extend(_collect_bootstrap_rows(dataset, root))
    _write_json_csv(OUT_ROOT / "odd_hew_bootstrap_deltas", bootstrap_rows)

    importance_rows = []
    for dataset in ["sciq_online", "halueval_qa_online"]:
        path = Path("outputs/analysis/feature_importance") / dataset / "online_scalar_trajectory_v2" / "group_importance.json"
        if path.exists():
            for row in json.loads(path.read_text(encoding="utf-8")):
                payload = dict(row)
                payload["dataset"] = dataset
                payload["method"] = "online_scalar_trajectory_v2"
                importance_rows.append(payload)
    _write_json_csv(OUT_ROOT / "odd_hew_group_importance", importance_rows)

    strict_rows = []
    for dataset, settings in STRICT_DATASETS.items():
        for setting, root in settings.items():
            strict_rows.extend(_collect_strict_result_rows(dataset=dataset, setting=setting, root=root))
    _write_json_csv(OUT_ROOT / "strict_main_results", strict_rows)

    strict_bootstrap_rows = []
    for dataset, settings in STRICT_BOOTSTRAP_ROOTS.items():
        for setting, root in settings.items():
            strict_bootstrap_rows.extend(_collect_strict_bootstrap_rows(dataset=dataset, setting=setting, root=root))
    _write_json_csv(OUT_ROOT / "strict_bootstrap_deltas", strict_bootstrap_rows)

    empty_rows = []
    for dataset, settings in EMPTY_DIAGNOSTICS.items():
        for setting, path in settings.items():
            empty_rows.extend(_collect_empty_diagnostic_rows(dataset=dataset, setting=setting, path=path))
    _write_json_csv(OUT_ROOT / "empty_output_diagnostics", empty_rows)
    return 0


def _collect_result_rows(dataset: str, root: Path) -> list[dict[str, Any]]:
    rows = []
    if not root.exists():
        return rows
    for result_path in sorted(root.glob("*/answer_level.json")):
        method = result_path.parent.name
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        row = {
            "dataset": dataset,
            "method": method,
            "num_answers": payload.get("num_answers"),
            "feature_dim": payload.get("feature_dim"),
            "answer_last_auroc": _metric(payload, ["answer_level", "last", "auroc"]),
            "answer_last_auprc": _metric(payload, ["answer_level", "last", "auprc"]),
            "answer_mean_auroc": _metric(payload, ["answer_level", "mean", "auroc"]),
            "answer_top3_auroc": _metric(payload, ["answer_level", "top3_mean", "auroc"]),
            "answer_top3_auprc": _metric(payload, ["answer_level", "top3_mean", "auprc"]),
            "early25_top3_auroc": _metric(payload, ["early_warning", "0.25", "top3_mean", "auroc"]),
            "early25_top3_auprc": _metric(payload, ["early_warning", "0.25", "top3_mean", "auprc"]),
            "early50_top3_auroc": _metric(payload, ["early_warning", "0.50", "top3_mean", "auroc"]),
            "early75_top3_auroc": _metric(payload, ["early_warning", "0.75", "top3_mean", "auroc"]),
            "alert25_fpr10_recall": _metric(payload, ["fixed_fpr_alerts", "0.25", "0.10", "alert_recall"]),
            "alert25_fpr10_precision": _metric(payload, ["fixed_fpr_alerts", "0.25", "0.10", "alert_precision"]),
            "alert25_fpr10_empirical_fpr": _metric(payload, ["fixed_fpr_alerts", "0.25", "0.10", "empirical_fpr"]),
            "alert25_fpr10_avg_prefix": _metric(payload, ["fixed_fpr_alerts", "0.25", "0.10", "avg_alert_prefix_fraction"]),
        }
        rows.append(row)
    return rows


def _collect_strict_result_rows(*, dataset: str, setting: str, root: Path) -> list[dict[str, Any]]:
    rows_by_method = {row["method"]: row for row in _collect_result_rows(dataset, root)}
    rows: list[dict[str, Any]] = []
    for method, description in STRICT_METHODS.items():
        base = rows_by_method.get(method)
        if base is None:
            rows.append(
                {
                    "dataset": dataset,
                    "setting": setting,
                    "method": method,
                    "method_description": description,
                    "status": "missing",
                }
            )
            continue
        payload = dict(base)
        payload["setting"] = setting
        payload["method_description"] = description
        payload["status"] = "available"
        payload["positive_rate"] = _positive_rate(root / method / "answer_level.json")
        rows.append(payload)
    return rows


def _collect_bootstrap_rows(dataset: str, root: Path) -> list[dict[str, Any]]:
    rows = []
    if not root.exists():
        return rows
    for path in sorted(root.glob("bootstrap_*_vs_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        comparison = path.stem.removeprefix("bootstrap_")
        rows.append(
            {
                "dataset": dataset,
                "comparison": comparison,
                "num_answers": payload.get("num_answers"),
                "resample_group": payload.get("resample_group"),
                "answer_top3_delta_auroc": _metric(payload, ["answer_level", "top3_mean", "metrics", "auroc", "delta"]),
                "answer_top3_delta_ci_low": _metric(payload, ["answer_level", "top3_mean", "metrics", "auroc", "delta_ci", "lower"]),
                "answer_top3_delta_ci_high": _metric(payload, ["answer_level", "top3_mean", "metrics", "auroc", "delta_ci", "upper"]),
                "early25_top3_delta_auroc": _metric(payload, ["early_warning", "0.25", "top3_mean", "metrics", "auroc", "delta"]),
                "early25_top3_delta_ci_low": _metric(payload, ["early_warning", "0.25", "top3_mean", "metrics", "auroc", "delta_ci", "lower"]),
                "early25_top3_delta_ci_high": _metric(payload, ["early_warning", "0.25", "top3_mean", "metrics", "auroc", "delta_ci", "upper"]),
            }
        )
    return rows


def _collect_strict_bootstrap_rows(*, dataset: str, setting: str, root: Path) -> list[dict[str, Any]]:
    rows = _collect_bootstrap_rows(dataset, root)
    for row in rows:
        row["setting"] = setting
    return rows


def _collect_empty_diagnostic_rows(*, dataset: str, setting: str, path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return [
            {
                "dataset": dataset,
                "setting": setting,
                "status": "missing",
                "diagnostic_only": True,
                "online_eligible": False,
            }
        ]
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for name, metrics in dict(payload.get("baselines", {})).items():
        rows.append(
            {
                "dataset": dataset,
                "setting": setting,
                "baseline": name,
                "status": "available",
                "diagnostic_only": bool(payload.get("diagnostic_only", True)),
                "online_eligible": bool(payload.get("online_eligible", False)),
                "num_answers": payload.get("num_answers"),
                "num_positive": payload.get("num_positive"),
                "num_negative": payload.get("num_negative"),
                "empty_answers": _metric(payload, ["answer_length_counts", "empty"]),
                "length_le_2_answers": _metric(payload, ["answer_length_counts", "length_le_2"]),
                "length_le_5_answers": _metric(payload, ["answer_length_counts", "length_le_5"]),
                "auroc": metrics.get("auroc"),
                "auprc": metrics.get("auprc"),
                "accuracy": metrics.get("accuracy"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "f1": metrics.get("f1"),
            }
        )
    return rows


def _positive_rate(result_path: Path) -> Any:
    if not result_path.exists():
        return None
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    counts = payload.get("answer_label_counts")
    if not isinstance(counts, dict):
        return None
    positive = counts.get("1", counts.get(1, counts.get("positive")))
    negative = counts.get("0", counts.get(0, counts.get("negative")))
    if positive is None or negative is None:
        return None
    total = float(positive) + float(negative)
    if total <= 0:
        return None
    return float(positive) / total


def _metric(payload: dict[str, Any], path: list[str]) -> Any:
    node: Any = payload
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def _write_json_csv(prefix: Path, rows: list[dict[str, Any]]) -> None:
    prefix.with_suffix(".json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    if not rows:
        prefix.with_suffix(".csv").write_text("", encoding="utf-8")
        return
    columns = sorted({key for row in rows for key in row})
    with prefix.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
