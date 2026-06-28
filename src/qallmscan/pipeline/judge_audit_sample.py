"""Sample API-judged generations for human label audit."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.judge_audit_sample",
        description="Sample DeepSeek/API judged generations for manual correctness audit.",
    )
    parser.add_argument("--judged-generations", nargs="+", required=True)
    parser.add_argument("--out-jsonl", required=True)
    parser.add_argument("--out-csv", default=None)
    parser.add_argument("--num-samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stratify-label", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    summary = run_judge_audit_sampling(
        judged_generation_paths=[Path(path) for path in args.judged_generations],
        out_jsonl_path=Path(args.out_jsonl),
        out_csv_path=Path(args.out_csv) if args.out_csv else None,
        num_samples=args.num_samples,
        seed=args.seed,
        stratify_label=args.stratify_label,
    )
    LOGGER.info("Human audit sample complete: %s", summary)
    return 0


def run_judge_audit_sampling(
    *,
    judged_generation_paths: list[Path],
    out_jsonl_path: Path,
    out_csv_path: Path | None = None,
    num_samples: int = 200,
    seed: int = 42,
    stratify_label: bool = False,
) -> dict[str, Any]:
    """Sample rows from judged generation files for manual audit."""
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")
    rows: list[dict[str, Any]] = []
    for path in judged_generation_paths:
        rows.extend(_load_judged_generation_rows(path))
    if not rows:
        raise ValueError("No judged generation rows were found")
    rng = np.random.default_rng(seed)
    sampled = _stratified_sample(rows, num_samples=num_samples, rng=rng) if stratify_label else _sample(rows, num_samples, rng)
    audit_rows = [_audit_row(row, index=index + 1) for index, row in enumerate(sampled)]
    out_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in audit_rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")
    if out_csv_path is not None:
        _write_csv(audit_rows, out_csv_path)
    return {
        "input_files": [str(path) for path in judged_generation_paths],
        "available_rows": len(rows),
        "sampled_rows": len(audit_rows),
        "out_jsonl": str(out_jsonl_path),
        "out_csv": str(out_csv_path) if out_csv_path is not None else None,
        "stratify_label": bool(stratify_label),
        "seed": int(seed),
    }


def _load_judged_generation_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            if "api_judge" not in payload:
                LOGGER.warning("Skipping row without api_judge in %s:%d", path, line_number)
                continue
            payload = dict(payload)
            payload["_source_file"] = str(path)
            rows.append(payload)
    return rows


def _sample(rows: list[dict[str, Any]], num_samples: int, rng: np.random.Generator) -> list[dict[str, Any]]:
    count = min(num_samples, len(rows))
    indices = rng.choice(len(rows), size=count, replace=False)
    return [rows[int(index)] for index in indices]


def _stratified_sample(rows: list[dict[str, Any]], num_samples: int, rng: np.random.Generator) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[str(bool(row.get("api_judge", {}).get("correct", False)))].append(row)
    sampled: list[dict[str, Any]] = []
    per_bucket = max(1, num_samples // max(1, len(buckets)))
    for bucket_rows in buckets.values():
        sampled.extend(_sample(bucket_rows, per_bucket, rng))
    remaining = num_samples - len(sampled)
    if remaining > 0:
        sampled_ids = {id(row) for row in sampled}
        leftovers = [row for row in rows if id(row) not in sampled_ids]
        sampled.extend(_sample(leftovers, remaining, rng))
    rng.shuffle(sampled)
    return sampled[:num_samples]


def _audit_row(row: dict[str, Any], *, index: int) -> dict[str, Any]:
    api_judge = dict(row.get("api_judge", {}))
    return {
        "audit_index": int(index),
        "id": row.get("id"),
        "dataset": row.get("dataset"),
        "source_file": row.get("_source_file"),
        "question": row.get("question"),
        "reference_answers": row.get("reference_answers", []),
        "generated_answer": row.get("generated_answer"),
        "api_correct": api_judge.get("correct"),
        "api_confidence": api_judge.get("confidence"),
        "api_reason": api_judge.get("reason"),
        "api_matched_reference": api_judge.get("matched_reference"),
        "human_correct": "",
        "human_notes": "",
    }


def _write_csv(rows: list[dict[str, Any]], out_csv_path: Path) -> None:
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with out_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            csv_row["reference_answers"] = json.dumps(row.get("reference_answers", []), ensure_ascii=False)
            writer.writerow(csv_row)
