#!/usr/bin/env python3
"""Build strict effective-time ODD-HEW paper tables without legacy metrics."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


MODELS = ["qwen2-7b-instruct", "mistral-7b-instruct-v0.3"]
DATASETS = ["halueval_qa_online", "triviaqa_online"]
METHODS = {
    "online_uncertainty_only": "Current uncertainty only",
    "online_scalar_no_length": "Current decoding state, no length/progress",
    "online_trajectory_v2_only": "Causal trajectory dynamics only",
    "online_scalar_trajectory_v2_no_length": "ODD-HEW-Lite",
    "online_hidden_plus_trajectory_no_length": "Hidden summaries plus causal trajectory, no current uncertainty",
    "online_hidden_plus_odd_hew_no_length": "ODD-HEW-Probe",
    "online_scalar_trajectory_v2_shuffled_label": "Shuffled-label control",
}
CHECKPOINTS = [1, 2, 4, 8, 16]
OUT = Path("outputs/analysis/paper_tables/effective_v3")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    main_rows = _main_rows()
    trigger_rows = _trigger_rows()
    bootstrap_rows = _bootstrap_rows()
    mind_rows = _mind_rows()
    transfer_rows = _cross_model_rows()
    shuffle_rows = _shuffle_rows()
    _write("main_fixed_token_results", main_rows)
    _write("low_confidence_fixed_token_results", trigger_rows)
    _write("paired_bootstrap_deltas", bootstrap_rows)
    _write("exact_mind_results", mind_rows)
    _write("cross_model_results", transfer_rows)
    _write("shuffle_control_stability", shuffle_rows)
    readiness = {
        "protocol": "strict_effective_time_fixed_token_v3",
        "expected_main_rows": len(MODELS) * len(DATASETS) * len(METHODS),
        "available_main_rows": sum(row["status"] == "available" for row in main_rows),
        "missing_main": [
            {"model": row["model"], "dataset": row["dataset"], "method": row["method"]}
            for row in main_rows
            if row["status"] != "available"
        ],
        "exact_mind_available": sum(row["status"] == "available" for row in mind_rows),
        "cross_model_available": sum(row["status"] == "available" for row in transfer_rows),
    }
    (OUT / "readiness.json").write_text(json.dumps(readiness, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(readiness, ensure_ascii=False))
    return 0


def _main_rows() -> list[dict[str, Any]]:
    rows = []
    for model in MODELS:
        for dataset in DATASETS:
            for method, description in METHODS.items():
                path = Path(f"outputs/results/{model}/{dataset}_effective_v3/{method}/answer_level.json")
                row: dict[str, Any] = {
                    "model": model,
                    "dataset": dataset,
                    "method": method,
                    "method_description": description,
                    "status": "available" if path.exists() else "missing",
                    "result": str(path),
                }
                if path.exists():
                    payload = _read(path)
                    row.update(
                        {
                            "num_answers": payload.get("num_answers"),
                            "positive_answers": payload.get("answer_label_counts", {}).get("1"),
                            "final_top3_auroc": _get(payload, "answer_level", "top3_mean", "auroc"),
                            "final_top3_auprc": _get(payload, "answer_level", "top3_mean", "auprc"),
                            "final_last_auroc": _get(payload, "answer_level", "last", "auroc"),
                            "final_last_auprc": _get(payload, "answer_level", "last", "auprc"),
                            "final_mean_auroc": _get(payload, "answer_level", "mean", "auroc"),
                            "final_mean_auprc": _get(payload, "answer_level", "mean", "auprc"),
                        }
                    )
                    for checkpoint in CHECKPOINTS:
                        metric = payload.get("token_checkpoint_metrics", {}).get(str(checkpoint), {}).get("top3_mean", {})
                        alert = payload.get("fixed_token_alerts", {}).get(str(checkpoint), {}).get("0.10", {})
                        prefix = f"token_{checkpoint}"
                        row[f"{prefix}_auroc"] = metric.get("auroc")
                        row[f"{prefix}_auprc"] = metric.get("auprc")
                        row[f"{prefix}_coverage"] = metric.get("coverage")
                        row[f"{prefix}_alert_recall_at_10pct_fpr"] = alert.get("alert_recall")
                        row[f"{prefix}_alert_precision_at_10pct_fpr"] = alert.get("alert_precision")
                        row[f"{prefix}_empirical_fpr"] = alert.get("empirical_fpr")
                        row[f"{prefix}_avg_lead_tokens"] = alert.get("avg_lead_tokens")
                rows.append(row)
    return rows


def _trigger_rows() -> list[dict[str, Any]]:
    rows = []
    for model in MODELS:
        for dataset in DATASETS:
            path = Path(f"outputs/analysis/{model}/{dataset}_effective_v3/strict_low_confidence_triggers.json")
            if not path.exists():
                rows.append({"model": model, "dataset": dataset, "status": "missing", "result": str(path)})
                continue
            payload = _read(path)
            for method, baseline in payload.get("baselines", {}).items():
                if baseline.get("baseline_type") != "low_confidence_trigger":
                    continue
                row = {"model": model, "dataset": dataset, "method": method, "status": baseline.get("status")}
                for checkpoint in CHECKPOINTS:
                    metric = baseline.get("token_checkpoint_metrics", {}).get(str(checkpoint), {})
                    alert = baseline.get("fixed_token_alerts", {}).get(str(checkpoint), {}).get("0.10", {})
                    row[f"token_{checkpoint}_auroc"] = metric.get("auroc")
                    row[f"token_{checkpoint}_coverage"] = metric.get("coverage")
                    row[f"token_{checkpoint}_alert_recall_at_10pct_fpr"] = alert.get("alert_recall")
                    row[f"token_{checkpoint}_empirical_fpr"] = alert.get("empirical_fpr")
                rows.append(row)
    return rows


def _bootstrap_rows() -> list[dict[str, Any]]:
    rows = []
    for model in MODELS:
        for dataset in DATASETS:
            root = Path(f"outputs/analysis/{model}/{dataset}_effective_v3")
            specs = {
                "Probe minus Lite": root / "bootstrap_probe_vs_lite_fixed_token.json",
                "Lite minus max-entropy trigger": root / "bootstrap_online_scalar_trajectory_v2_no_length_vs_high_entropy_fixed_token.json",
                "Probe minus max-entropy trigger": root / "bootstrap_online_hidden_plus_odd_hew_no_length_vs_high_entropy_fixed_token.json",
                "Probe minus current-token uncertainty": root / "bootstrap_probe_vs_current_uncertainty_fixed_token.json",
                "Probe minus current decoding state": root / "bootstrap_probe_vs_current_state_fixed_token.json",
                "Probe minus causal trajectory only": root / "bootstrap_probe_vs_trajectory_only_fixed_token.json",
                "Lite minus current-token uncertainty": root / "bootstrap_lite_vs_current_uncertainty_fixed_token.json",
                "Lite minus causal trajectory only": root / "bootstrap_lite_vs_trajectory_only_fixed_token.json",
                "Hidden plus trajectory minus Probe": root / "bootstrap_hidden_trajectory_vs_probe_fixed_token.json",
                "Hidden plus trajectory minus causal trajectory only": root / "bootstrap_hidden_trajectory_vs_trajectory_only_fixed_token.json",
                "Probe minus exact MIND": root / "bootstrap_probe_vs_exact_mind_fixed_token.json",
            }
            for comparison, path in specs.items():
                if not path.exists():
                    rows.append(
                        {"model": model, "dataset": dataset, "comparison": comparison, "status": "missing"}
                    )
                    continue
                payload = _read(path)
                for aggregator in ("last", "mean", "top3_mean"):
                    answer_metric = _get(payload, "answer_level", aggregator, "metrics", "auroc")
                    if isinstance(answer_metric, dict):
                        ci = answer_metric.get("delta_ci", {})
                        rows.append(
                            {
                                "model": model,
                                "dataset": dataset,
                                "comparison": comparison,
                                "status": "available",
                                "token_checkpoint": "final",
                                "answer_aggregator": aggregator,
                                "baseline_auroc": answer_metric.get("baseline"),
                                "candidate_auroc": answer_metric.get("candidate"),
                                "delta_auroc": answer_metric.get("delta"),
                                "ci_lower": ci.get("lower"),
                                "ci_upper": ci.get("upper"),
                                "bootstrap_p": answer_metric.get("two_sided_bootstrap_p"),
                            }
                        )
                for checkpoint in CHECKPOINTS:
                    item = payload.get("token_checkpoints", {}).get(str(checkpoint), {})
                    if "aggregators" in item:
                        metric = _get(item, "aggregators", "top3_mean", "metrics", "auroc") or {}
                    else:
                        metric = _get(item, "comparison", "metrics", "auroc") or {}
                    ci = metric.get("delta_ci", {}) if isinstance(metric, dict) else {}
                    rows.append(
                        {
                            "model": model,
                            "dataset": dataset,
                            "comparison": comparison,
                            "status": "available",
                            "token_checkpoint": checkpoint,
                            "answer_aggregator": "top3_mean_fixed_prefix",
                            "baseline_auroc": metric.get("baseline") if isinstance(metric, dict) else None,
                            "candidate_auroc": metric.get("candidate") if isinstance(metric, dict) else None,
                            "delta_auroc": metric.get("delta") if isinstance(metric, dict) else None,
                            "ci_lower": ci.get("lower"),
                            "ci_upper": ci.get("upper"),
                            "bootstrap_p": metric.get("two_sided_bootstrap_p") if isinstance(metric, dict) else None,
                        }
                    )
    return rows


def _mind_rows() -> list[dict[str, Any]]:
    rows = []
    for model in MODELS:
        pair_root = Path(f"outputs/baselines/exact_mind/{model}/pairs")
        pair_counts = {
            split: _jsonl_row_count(pair_root / f"{split}.jsonl")
            for split in ("train", "valid", "test")
        }
        for dataset in DATASETS:
            path = Path(f"outputs/baselines/exact_mind/{model}/results/{dataset}_test.json")
            row: dict[str, Any] = {
                "model": model,
                "dataset": dataset,
                "method": "Exact MIND adaptation",
                "status": "available" if path.exists() else "missing",
                "result": str(path),
                "pseudo_train_pairs": pair_counts["train"],
                "pseudo_valid_pairs": pair_counts["valid"],
                "pseudo_test_pairs": pair_counts["test"],
                "pseudo_pair_root": str(pair_root),
                "official_repo_commit": "3573342d20db0feb6658a26347337ea8a4217526",
                "adaptation": "official pseudo-data and MLP architecture adapted to fixed-token QA prefixes",
            }
            if path.exists():
                payload = _read(path)
                row["final_top3_auroc"] = _get(payload, "answer_level", "top3_mean", "auroc")
                row["final_last_auroc"] = _get(payload, "answer_level", "last", "auroc")
                row["final_mean_auroc"] = _get(payload, "answer_level", "mean", "auroc")
                for checkpoint in CHECKPOINTS:
                    metric = payload.get("token_checkpoint_metrics", {}).get(str(checkpoint), {}).get("top3_mean", {})
                    alert = payload.get("fixed_token_alerts", {}).get(str(checkpoint), {}).get("0.10", {})
                    row[f"token_{checkpoint}_auroc"] = metric.get("auroc")
                    row[f"token_{checkpoint}_coverage"] = metric.get("coverage")
                    row[f"token_{checkpoint}_alert_recall_at_10pct_fpr"] = alert.get("alert_recall")
                    row[f"token_{checkpoint}_alert_precision_at_10pct_fpr"] = alert.get("alert_precision")
                    row[f"token_{checkpoint}_empirical_fpr"] = alert.get("empirical_fpr")
                    row[f"token_{checkpoint}_avg_lead_tokens"] = alert.get("avg_lead_tokens")
            rows.append(row)
    return rows


def _shuffle_rows() -> list[dict[str, Any]]:
    rows = []
    for model in MODELS:
        for dataset in DATASETS:
            path = Path(
                f"outputs/analysis/{model}/{dataset}_effective_v3_shuffle_seed_sweep/summary.json"
            )
            if not path.exists():
                rows.append(
                    {
                        "model": model,
                        "dataset": dataset,
                        "status": "missing",
                        "result": str(path),
                    }
                )
                continue
            payload = _read(path)
            for item in payload.get("rows", []):
                rows.append(
                    {
                        "model": model,
                        "dataset": dataset,
                        "status": "available",
                        "seed": item.get("seed"),
                        "final_last_auroc": item.get("final_last_auroc"),
                        "final_mean_auroc": item.get("final_mean_auroc"),
                        "final_top3_auroc": item.get("final_top3_auroc"),
                        "token_1_auroc": item.get("token_1_auroc"),
                        "token_2_auroc": item.get("token_2_auroc"),
                        "unchanged_label_fraction": item.get("unchanged_label_fraction"),
                        "shared_final_step_hashes": item.get("shared_final_step_hashes"),
                        "mean_final_top3_auroc": payload.get("mean_final_top3_auroc"),
                        "mean_final_last_auroc": payload.get("mean_final_last_auroc"),
                        "mean_final_mean_auroc": payload.get("mean_final_mean_auroc"),
                        "mean_token_1_auroc": payload.get("mean_token_1_auroc"),
                        "mean_instability_warning": payload.get("mean_instability_warning"),
                        "result": str(path),
                    }
                )
    return rows


def _jsonl_row_count(path: Path) -> int | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _cross_model_rows() -> list[dict[str, Any]]:
    rows = []
    pairs = [(MODELS[0], MODELS[1]), (MODELS[1], MODELS[0])]
    for source, target in pairs:
        for dataset in DATASETS:
            for calibration in ["source_dev_calibrated", "target_dev_calibrated"]:
                path = Path(
                    f"outputs/analysis/cross_model_effective_v3/{source}_to_{target}/{dataset}/{calibration}.json"
                )
                row: dict[str, Any] = {
                    "source_model": source,
                    "target_model": target,
                    "dataset": dataset,
                    "calibration": calibration,
                    "status": "available" if path.exists() else "missing",
                }
                if path.exists():
                    payload = _read(path)
                    row["final_top3_auroc"] = _get(payload, "answer_level", "top3_mean", "auroc")
                    row["final_last_auroc"] = _get(payload, "answer_level", "last", "auroc")
                    row["final_mean_auroc"] = _get(payload, "answer_level", "mean", "auroc")
                    for checkpoint in [1, 2, 4]:
                        metric = payload.get("token_checkpoint_metrics", {}).get(str(checkpoint), {}).get("top3_mean", {})
                        alert = payload.get("fixed_token_alerts", {}).get(str(checkpoint), {}).get("0.10", {})
                        row[f"token_{checkpoint}_auroc"] = metric.get("auroc")
                        row[f"token_{checkpoint}_alert_recall"] = alert.get("alert_recall")
                        row[f"token_{checkpoint}_alert_precision"] = alert.get("alert_precision")
                        row[f"token_{checkpoint}_empirical_fpr"] = alert.get("empirical_fpr")
                        row[f"token_{checkpoint}_avg_lead_tokens"] = alert.get("avg_lead_tokens")
                rows.append(row)
    return rows


def _get(payload: Any, *keys: str) -> Any:
    current = payload
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(name: str, rows: list[dict[str, Any]]) -> None:
    (OUT / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    columns = sorted({key for row in rows for key in row}) if rows else ["status"]
    with (OUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
