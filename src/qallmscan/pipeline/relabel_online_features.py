"""Relabel online generation feature rows from API-judged final answers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from qallmscan.pipeline.feature_store import load_feature_records, save_feature_records
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for online feature relabeling."""
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.relabel_online_features",
        description="Apply API labels from final generated answers to every online prefix feature row.",
    )
    parser.add_argument("--features", required=True, help="Input online feature .npz/.parquet file.")
    parser.add_argument("--judged-generations", required=True, help="API-judged generation JSONL.")
    parser.add_argument("--out", required=True, help="Output relabeled feature .npz/.parquet file.")
    parser.add_argument("--require-all", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run online feature relabeling from the command line."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    summary = run_online_feature_relabeling(
        features_path=Path(args.features),
        judged_generations_path=Path(args.judged_generations),
        out_path=Path(args.out),
        require_all=args.require_all,
    )
    LOGGER.info("Relabeled online features: %s", summary)
    return 0


def run_online_feature_relabeling(
    *,
    features_path: Path,
    judged_generations_path: Path,
    out_path: Path,
    require_all: bool = False,
) -> dict[str, Any]:
    """Relabel feature records and write the result to disk."""
    records = load_feature_records(features_path)
    labels_by_id = load_api_labels_by_generation_id(judged_generations_path)
    relabeled: list[dict[str, Any]] = []
    missing_ids: set[str] = set()
    changed = 0
    for record in records:
        source_id = _source_sample_id(record)
        if source_id not in labels_by_id:
            missing_ids.add(source_id)
            if require_all:
                continue
            relabeled.append(record)
            continue
        new_label = labels_by_id[source_id]
        updated = dict(record)
        if int(updated["label"]) != new_label:
            changed += 1
        updated["label"] = new_label
        diagnostics = dict(updated.get("diagnostics", {}))
        online = dict(diagnostics.get("online_generation", {}))
        online["api_label_source"] = str(judged_generations_path)
        online["api_correct"] = new_label == 0
        online["api_label"] = new_label
        diagnostics["online_generation"] = online
        updated["diagnostics"] = diagnostics
        relabeled.append(updated)

    if require_all and missing_ids:
        missing_preview = ", ".join(sorted(missing_ids)[:10])
        raise ValueError(f"Missing API judgments for {len(missing_ids)} source ids: {missing_preview}")
    save_feature_records(relabeled, out_path)
    label_counts = {
        "correct_0": sum(1 for record in relabeled if int(record["label"]) == 0),
        "incorrect_1": sum(1 for record in relabeled if int(record["label"]) == 1),
    }
    return {
        "input_rows": len(records),
        "output_rows": len(relabeled),
        "changed_rows": changed,
        "missing_source_ids": len(missing_ids),
        "label_counts": label_counts,
        "output_path": str(out_path),
    }


def load_api_labels_by_generation_id(path: Path) -> dict[str, int]:
    """Load final-answer correctness labels from API-judged generation rows."""
    labels: dict[str, int] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} in {path}") from exc
            api_judge = row.get("api_judge")
            if not isinstance(api_judge, dict) or "correct" not in api_judge:
                raise ValueError(f"Missing api_judge.correct on line {line_number} in {path}")
            labels[str(row["id"])] = 0 if _coerce_bool(api_judge["correct"]) else 1
    return labels


def _source_sample_id(record: dict[str, Any]) -> str:
    online = dict(record.get("diagnostics", {}).get("online_generation", {}))
    source_id = online.get("source_sample_id")
    if source_id is None:
        raise ValueError(f"Online feature record {record.get('id', '')!r} is missing source_sample_id")
    return str(source_id)


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "1"}:
            return True
        if normalized in {"false", "no", "0"}:
            return False
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    raise ValueError(f"api_judge.correct must be boolean-like, got {value!r}")
