"""Summarize online answer-level analysis JSON files into paper-table rows."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.online_result_table",
        description="Collect online early-warning metrics from per-method answer_level.json files.",
    )
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-csv", default=None)
    parser.add_argument("--filename", default="answer_level.json")
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    rows = summarize_online_result_table(
        results_root=Path(args.results_root),
        out_json_path=Path(args.out_json),
        out_csv_path=Path(args.out_csv) if args.out_csv else None,
        filename=args.filename,
        methods=args.methods,
    )
    LOGGER.info("Wrote %d online result rows", len(rows))
    return 0


def summarize_online_result_table(
    *,
    results_root: Path,
    out_json_path: Path,
    out_csv_path: Path | None = None,
    filename: str = "answer_level.json",
    methods: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Create one flat metric row per method under a result root."""
    result_files = _resolve_result_files(results_root=results_root, filename=filename, methods=methods)
    rows: list[dict[str, Any]] = []
    for method, path in result_files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.append(_flatten_result(method=method, payload=payload))
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    if out_csv_path is not None:
        _write_csv(rows, out_csv_path)
    return rows


def _resolve_result_files(*, results_root: Path, filename: str, methods: list[str] | None) -> list[tuple[str, Path]]:
    if methods:
        resolved: list[tuple[str, Path]] = []
        for method in methods:
            candidates = [
                results_root / method / filename,
                results_root / f"{method}_answer_level.json",
                results_root / f"{method}.json",
            ]
            for candidate in candidates:
                if candidate.is_file():
                    resolved.append((method, candidate))
                    break
            else:
                LOGGER.warning("Skipping missing result for method %s under %s", method, results_root)
        return resolved

    resolved = sorted(
        (path.name, path)
        for path in results_root.iterdir()
        if path.is_dir() and (path / filename).is_file()
    )
    if resolved:
        return [(method, path / filename) for method, path in resolved]
    flat_files = sorted(results_root.glob("*answer_level.json"))
    if flat_files:
        return [(_method_from_flat_filename(path), path) for path in flat_files]
    direct = results_root / filename
    if direct.is_file():
        return [(results_root.name, direct)]
    return []


def _method_from_flat_filename(path: Path) -> str:
    stem = path.stem
    suffix = "_answer_level"
    if stem.endswith(suffix):
        return stem[: -len(suffix)]
    return stem


def _flatten_result(*, method: str, payload: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "method": method,
        "features": payload.get("features"),
        "calibration_features": payload.get("calibration_features"),
        "num_answers": payload.get("num_answers"),
        "num_step_rows": payload.get("num_step_rows"),
        "feature_dim": payload.get("feature_dim"),
        "answer_label_counts": json.dumps(payload.get("answer_label_counts", {}), sort_keys=True),
    }
    for name, metrics in dict(payload.get("answer_level", {})).items():
        _add_metric_prefix(row, f"answer_{name}", metrics)
    for horizon, aggregators in dict(payload.get("early_warning", {})).items():
        horizon_key = horizon.replace(".", "_")
        for name, metrics in dict(aggregators).items():
            _add_metric_prefix(row, f"early_{horizon_key}_{name}", metrics)
    for horizon, fpr_map in dict(payload.get("fixed_fpr_alerts", {})).items():
        horizon_key = horizon.replace(".", "_")
        for fpr, metrics in dict(fpr_map).items():
            fpr_key = fpr.replace(".", "_")
            prefix = f"alert_{horizon_key}_fpr_{fpr_key}"
            for key in (
                "alert_recall",
                "alert_precision",
                "avg_alert_prefix_fraction",
                "avg_lead_fraction",
                "empirical_fpr",
                "calibration_empirical_fpr",
                "threshold",
            ):
                if key in metrics:
                    row[f"{prefix}_{key}"] = metrics[key]
            row[f"{prefix}_threshold_source"] = metrics.get("threshold_source")
    diagnostics = dict(payload.get("score_diagnostics", {}))
    for key in ("min", "max", "mean", "std", "unique_rounded_6", "all_scores_ge_0_5", "all_scores_le_0_5"):
        if key in diagnostics:
            row[f"score_{key}"] = diagnostics[key]
    return row


def _add_metric_prefix(row: dict[str, Any], prefix: str, metrics: dict[str, Any]) -> None:
    for key in ("auroc", "auprc", "accuracy", "f1", "precision", "recall"):
        if key in metrics:
            row[f"{prefix}_{key}"] = metrics[key]


def _write_csv(rows: list[dict[str, Any]], out_csv_path: Path) -> None:
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with out_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
