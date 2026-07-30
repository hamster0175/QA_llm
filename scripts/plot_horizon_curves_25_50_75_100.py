#!/usr/bin/env python
"""Plot 25/50/75/100% early-warning horizon curves from existing answer_level.json files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


HORIZONS = ["0.25", "0.50", "0.75", "1.00"]
HORIZON_LABELS = [25, 50, 75, 100]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default="outputs/results")
    parser.add_argument("--out-dir", default="outputs/analysis/horizon_curves_25_50_75_100")
    parser.add_argument(
        "--metric",
        choices=["auroc", "accuracy", "auprc"],
        default="auroc",
        help="Metric to emphasize in the main plot.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    results_root = Path(args.results_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = collect_rows(results_root)
    write_tables(rows, out_dir)
    plot_curves(rows, out_dir, metric=args.metric)
    return 0


def collect_rows(results_root: Path) -> list[dict[str, Any]]:
    specs = []
    for model_dir in sorted(results_root.iterdir()):
        if not model_dir.is_dir():
            continue
        model = model_dir.name
        specs.extend(_method_specs(model_dir, model))

    rows: list[dict[str, Any]] = []
    for spec in specs:
        path = spec["path"]
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        early_warning = payload.get("early_warning", {})
        for horizon, percent in zip(HORIZONS, HORIZON_LABELS):
            metrics = early_warning.get(horizon, {}).get("top3_mean", {})
            if not metrics:
                continue
            rows.append(
                {
                    "model": spec["model"],
                    "dataset": spec["dataset"],
                    "method": spec["method"],
                    "method_description": spec["method_description"],
                    "horizon": horizon,
                    "horizon_percent": percent,
                    "top3_auroc": metrics.get("auroc"),
                    "top3_auprc": metrics.get("auprc"),
                    "top3_accuracy": metrics.get("accuracy"),
                    "top3_f1": metrics.get("f1"),
                    "num_answers": payload.get("num_answers"),
                    "answer_level_path": str(path),
                }
            )
    return rows


def _method_specs(model_dir: Path, model: str) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for result_dir in sorted(model_dir.iterdir()):
        if not result_dir.is_dir():
            continue
        dataset = _dataset_from_result_dir(result_dir.name)
        if dataset is None:
            continue
        lite = result_dir / "online_scalar_trajectory_v2_no_length" / "answer_level.json"
        if lite.exists():
            specs.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "method": "ODD-HEW-Lite",
                    "method_description": "current decoding state + trajectory dynamics, no length/progress",
                    "path": lite,
                }
            )
        full = result_dir / "online_scalar_trajectory_v2" / "answer_level.json"
        if full.exists() and not lite.exists():
            specs.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "method": "ODD-HEW-Lite-with-length",
                    "method_description": "current decoding state + trajectory dynamics, with length/progress",
                    "path": full,
                }
            )
        probe = result_dir / "online_hidden_plus_odd_hew" / "answer_level.json"
        if probe.exists():
            specs.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "method": "ODD-HEW-Probe",
                    "method_description": "hidden summaries + current decoding state + trajectory dynamics",
                    "path": probe,
                }
            )
    return specs


def _dataset_from_result_dir(name: str) -> str | None:
    suffixes = [
        ("halueval_qa_online_standardized_baselines", "HaluEval"),
        ("halueval_qa_online_mind_hidden_baselines", "HaluEval"),
        ("triviaqa_online_standardized_baselines", "TriviaQA"),
        ("triviaqa_online_mind_hidden_baselines", "TriviaQA"),
        ("sciq_online_standardized_baselines", "SciQ"),
        ("sciq_online_mind_hidden_baselines", "SciQ"),
        ("truthfulqa_online_generation_full_standardized_baselines", "TruthfulQA"),
    ]
    for suffix, dataset in suffixes:
        if name == suffix:
            return dataset
    return None


def write_tables(rows: list[dict[str, Any]], out_dir: Path) -> None:
    json_path = out_dir / "horizon_curves_25_50_75_100.json"
    csv_path = out_dir / "horizon_curves_25_50_75_100.csv"
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    if not rows:
        csv_path.write_text("", encoding="utf-8")
        return
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_curves(rows: list[dict[str, Any]], out_dir: Path, *, metric: str) -> None:
    if not rows:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metric_key = {"auroc": "top3_auroc", "accuracy": "top3_accuracy", "auprc": "top3_auprc"}[metric]
    metric_label = {"auroc": "Top3 AUROC", "accuracy": "Top3 Accuracy", "auprc": "Top3 AUPRC"}[metric]

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row["model"]), str(row["dataset"])), []).append(row)

    for (model, dataset), group_rows in grouped.items():
        fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=180)
        for method in sorted({str(row["method"]) for row in group_rows}):
            method_rows = sorted(
                [row for row in group_rows if row["method"] == method],
                key=lambda row: int(row["horizon_percent"]),
            )
            ys = [float(row[metric_key]) for row in method_rows if row.get(metric_key) is not None]
            xs = [int(row["horizon_percent"]) for row in method_rows if row.get(metric_key) is not None]
            if not xs:
                continue
            ax.plot(xs, ys, marker="o", linewidth=2, label=method)
        ax.set_title(f"{model} / {dataset}: early-warning horizon curve")
        ax.set_xlabel("Generated prefix used (%)")
        ax.set_ylabel(metric_label)
        ax.set_xticks(HORIZON_LABELS)
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        safe_model = model.replace("/", "_")
        safe_dataset = dataset.lower().replace("-", "_")
        fig.savefig(out_dir / f"{safe_model}__{safe_dataset}__{metric}.png")
        plt.close(fig)

    # Combined figure for all ODD-HEW-Probe curves.
    probe_rows = [row for row in rows if row["method"] == "ODD-HEW-Probe"]
    if probe_rows:
        fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=180)
        for key in sorted({(row["model"], row["dataset"]) for row in probe_rows}):
            model, dataset = key
            method_rows = sorted(
                [row for row in probe_rows if row["model"] == model and row["dataset"] == dataset],
                key=lambda row: int(row["horizon_percent"]),
            )
            xs = [int(row["horizon_percent"]) for row in method_rows if row.get(metric_key) is not None]
            ys = [float(row[metric_key]) for row in method_rows if row.get(metric_key) is not None]
            if xs:
                ax.plot(xs, ys, marker="o", linewidth=2, label=f"{model} / {dataset}")
        ax.set_title("ODD-HEW-Probe early-warning horizon curves")
        ax.set_xlabel("Generated prefix used (%)")
        ax.set_ylabel(metric_label)
        ax.set_xticks(HORIZON_LABELS)
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / f"combined_probe__{metric}.png")
        plt.close(fig)

    # Also write accuracy and AUPRC plots if the requested metric was AUROC.
    if metric == "auroc":
        for extra_metric in ["accuracy", "auprc"]:
            plot_curves(rows, out_dir, metric=extra_metric)


if __name__ == "__main__":
    raise SystemExit(main())
