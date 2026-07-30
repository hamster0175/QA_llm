#!/usr/bin/env python3
"""Build paper-ready fixed-token early-warning tables and figures."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


METHOD_LABELS = {
    "online_scalar_trajectory_v2_no_length": "ODD-HEW-Lite",
    "online_hidden_plus_trajectory_no_length": "Hidden + trajectory",
    "online_hidden_plus_odd_hew_no_length": "ODD-HEW-Probe",
    "low_confidence_high_entropy_trigger": "Max-entropy trigger",
    "exact_mind": "MIND (official adaptation)",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default="outputs/results")
    parser.add_argument("--analysis-root", default="outputs/analysis")
    parser.add_argument("--out-dir", default="outputs/analysis/fixed_token_early_warning_v3")
    parser.add_argument("--target-fpr", type=float, default=0.1)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    rows = collect_rows(
        Path(args.results_root),
        analysis_root=Path(args.analysis_root),
        target_fpr=float(args.target_fpr),
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "fixed_token_metrics.csv", rows)
    (out_dir / "fixed_token_metrics.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _plot(rows, out_dir=out_dir, target_fpr=float(args.target_fpr))
    print(f"Wrote {len(rows)} fixed-token rows to {out_dir}")
    return 0


def collect_rows(results_root: Path, *, analysis_root: Path, target_fpr: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    alert_key = f"{target_fpr:.2f}"
    for path in sorted(results_root.glob("*/*_effective_v3/*/answer_level.json")):
        method = path.parent.name
        if method not in METHOD_LABELS:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        model = path.parents[2].name
        dataset = path.parents[1].name.removesuffix("_effective_v3")
        for checkpoint, aggregators in payload.get("token_checkpoint_metrics", {}).items():
            metric = aggregators.get("top3_mean", {})
            alert = payload.get("fixed_token_alerts", {}).get(checkpoint, {}).get(alert_key, {})
            rows.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "token_checkpoint": int(checkpoint),
                    "eligible_answers": int(metric.get("eligible_answers", 0)),
                    "coverage": float(metric.get("coverage", 0.0)),
                    "auroc": _optional_float(metric.get("auroc")),
                    "auprc": _optional_float(metric.get("auprc")),
                    "target_fpr": float(target_fpr),
                    "empirical_fpr": _optional_float(alert.get("empirical_fpr")),
                    "alert_recall": _optional_float(alert.get("alert_recall")),
                    "alert_precision": _optional_float(alert.get("alert_precision")),
                    "avg_alert_step": _optional_float(alert.get("avg_alert_step")),
                    "avg_lead_tokens": _optional_float(alert.get("avg_lead_tokens")),
                }
            )
    for path in sorted(analysis_root.glob("*/*_effective_v3/strict_low_confidence_triggers.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        method = "low_confidence_high_entropy_trigger"
        baseline = payload.get("baselines", {}).get(method, {})
        model = path.parents[1].name
        dataset = path.parent.name.removesuffix("_effective_v3")
        for checkpoint, metric in baseline.get("token_checkpoint_metrics", {}).items():
            alert = baseline.get("fixed_token_alerts", {}).get(checkpoint, {}).get(alert_key, {})
            rows.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "token_checkpoint": int(checkpoint),
                    "eligible_answers": int(metric.get("eligible_answers", 0)),
                    "coverage": float(metric.get("coverage", 0.0)),
                    "auroc": _optional_float(metric.get("auroc")),
                    "auprc": _optional_float(metric.get("auprc")),
                    "target_fpr": float(target_fpr),
                    "empirical_fpr": _optional_float(alert.get("empirical_fpr")),
                    "alert_recall": _optional_float(alert.get("alert_recall")),
                    "alert_precision": _optional_float(alert.get("alert_precision")),
                    "avg_alert_step": _optional_float(alert.get("avg_alert_step")),
                    "avg_lead_tokens": _optional_float(alert.get("avg_lead_tokens")),
                }
            )
    mind_root = results_root.parent / "baselines" / "exact_mind"
    for path in sorted(mind_root.glob("*/results/*_test.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        model = path.parents[1].name
        dataset = path.name.removesuffix("_test.json")
        for checkpoint, aggregators in payload.get("token_checkpoint_metrics", {}).items():
            metric = aggregators.get("top3_mean", {})
            alert = payload.get("fixed_token_alerts", {}).get(checkpoint, {}).get(alert_key, {})
            rows.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "method": "exact_mind",
                    "method_label": METHOD_LABELS["exact_mind"],
                    "token_checkpoint": int(checkpoint),
                    "eligible_answers": int(metric.get("eligible_answers", 0)),
                    "coverage": float(metric.get("coverage", 0.0)),
                    "auroc": _optional_float(metric.get("auroc")),
                    "auprc": _optional_float(metric.get("auprc")),
                    "target_fpr": float(target_fpr),
                    "empirical_fpr": _optional_float(alert.get("empirical_fpr")),
                    "alert_recall": _optional_float(alert.get("alert_recall")),
                    "alert_precision": _optional_float(alert.get("alert_precision")),
                    "avg_alert_step": _optional_float(alert.get("avg_alert_step")),
                    "avg_lead_tokens": _optional_float(alert.get("avg_lead_tokens")),
                }
            )
    return rows


def _plot(rows: list[dict[str, Any]], *, out_dir: Path, target_fpr: float) -> None:
    if not rows:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    settings = sorted({(str(row["model"]), str(row["dataset"])) for row in rows})
    for model, dataset in settings:
        selected = [row for row in rows if row["model"] == model and row["dataset"] == dataset]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        for method in METHOD_LABELS:
            method_rows = sorted(
                (row for row in selected if row["method"] == method),
                key=lambda row: row["token_checkpoint"],
            )
            if not method_rows:
                continue
            x = [row["token_checkpoint"] for row in method_rows]
            axes[0].plot(x, [row["auroc"] for row in method_rows], marker="o", label=METHOD_LABELS[method])
            axes[1].plot(
                x,
                [row["alert_recall"] for row in method_rows],
                marker="o",
                label=METHOD_LABELS[method],
            )
        coverage_rows = sorted(
            (row for row in selected if row["method"] == "online_scalar_trajectory_v2_no_length"),
            key=lambda row: row["token_checkpoint"],
        )
        if coverage_rows:
            axes[1].plot(
                [row["token_checkpoint"] for row in coverage_rows],
                [row["coverage"] for row in coverage_rows],
                color="0.45",
                marker="x",
                linestyle="--",
                label="Unfinished-answer coverage",
            )
        axes[0].axhline(0.5, color="0.7", linestyle=":", linewidth=1)
        axes[0].set(title="Strict unfinished-answer ranking", xlabel="Generated token checkpoint", ylabel="AUROC")
        axes[1].set(
            title=f"Dev-calibrated alert at {target_fpr:.0%} FPR",
            xlabel="Generated token checkpoint",
            ylabel="Recall / coverage",
        )
        for axis in axes:
            axis.set_xticks([1, 2, 4, 8, 16])
            axis.set_ylim(0.0, 1.0)
            axis.grid(alpha=0.2)
            axis.legend(fontsize=8)
        fig.suptitle(f"{model} | {dataset}")
        fig.savefig(out_dir / f"{model}__{dataset}.png", dpi=180)
        plt.close(fig)


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
