#!/usr/bin/env python
"""Build a stratified human-audit packet for ODD-HEW judge labels.

The packet is intentionally model/dataset balanced. It samples judged natural
generations only; it does not call DeepSeek and does not run model inference.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_SOURCES = [
    {
        "model": "llama-2-7b-hf",
        "dataset": "halueval",
        "path": "outputs/generations/halueval_qa_online/test_deepseek.jsonl",
        "target": 50,
    },
    {
        "model": "llama-2-7b-hf",
        "dataset": "triviaqa",
        "path": "outputs/generations/triviaqa_online/test_deepseek.jsonl",
        "target": 50,
    },
    {
        "model": "llama-2-7b-hf",
        "dataset": "sciq",
        "path": "outputs/generations/sciq_online/test_deepseek.jsonl",
        "target": 50,
    },
    {
        "model": "qwen2-7b-instruct",
        "dataset": "halueval",
        "path": "outputs/generations/qwen2-7b-instruct/halueval_qa_online/test_deepseek.jsonl",
        "target": 50,
    },
    {
        "model": "qwen2-7b-instruct",
        "dataset": "triviaqa",
        "path": "outputs/generations/qwen2-7b-instruct/triviaqa_online/test_deepseek.jsonl",
        "target": 50,
    },
    {
        "model": "qwen2-7b-instruct",
        "dataset": "sciq",
        "path": "outputs/generations/qwen2-7b-instruct/sciq_online/test_deepseek.jsonl",
        "target": 50,
    },
]


CSV_FIELDS = [
    "audit_index",
    "model",
    "dataset",
    "source_file",
    "id",
    "source_question_id",
    "question",
    "reference_answers",
    "generated_answer",
    "api_correct",
    "api_confidence",
    "api_reason",
    "api_matched_reference",
    "human_correct",
    "human_notes",
    "audit_actor",
    "audit_type",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build ODD-HEW human audit sample packet.")
    parser.add_argument("--out-root", default="outputs/human_audit/odd_hew")
    parser.add_argument("--seed", type=int, default=20260705)
    parser.add_argument("--per-source", type=int, default=None, help="Override target rows per source.")
    parser.add_argument("--sources-json", default=None, help="Optional source spec JSON list.")
    args = parser.parse_args()

    sources = json.loads(Path(args.sources_json).read_text(encoding="utf-8")) if args.sources_json else DEFAULT_SOURCES
    if args.per_source is not None:
        for source in sources:
            source["target"] = int(args.per_source)

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    all_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for source in sources:
        rows = _load_source(source)
        sampled = _sample_balanced(rows, target=int(source["target"]), rng=rng)
        audit_rows = [_audit_row(row, source=source) for row in sampled]
        source_slug = f"{source['model']}__{source['dataset']}".replace("/", "_")
        _write_jsonl(audit_rows, out_root / f"{source_slug}_audit_sample.jsonl")
        _write_csv(audit_rows, out_root / f"{source_slug}_audit_sample.csv")
        all_rows.extend(audit_rows)
        counts = Counter(str(row["api_correct"]).lower() for row in audit_rows)
        summary_rows.append({
            "model": source["model"],
            "dataset": source["dataset"],
            "source_file": source["path"],
            "available_rows": len(rows),
            "sampled_rows": len(audit_rows),
            "api_correct_true": counts.get("true", 0),
            "api_correct_false": counts.get("false", 0),
        })

    for index, row in enumerate(all_rows, start=1):
        row["audit_index"] = index
    _write_jsonl(all_rows, out_root / "odd_hew_human_audit_sample.jsonl")
    _write_csv(all_rows, out_root / "odd_hew_human_audit_sample.csv")
    _write_summary(summary_rows, out_root / "audit_sample_summary.csv", out_root / "audit_sample_summary.json")
    _write_instructions(out_root / "README.md")
    print(f"Wrote {len(all_rows)} audit rows to {out_root / 'odd_hew_human_audit_sample.csv'}")
    return 0


def _load_source(source: dict[str, Any]) -> list[dict[str, Any]]:
    path = Path(source["path"])
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "api_judge" not in row:
                continue
            row["_source_file"] = str(path)
            row["_line_number"] = line_number
            rows.append(row)
    if not rows:
        raise ValueError(f"No judged rows found in {path}")
    return rows


def _sample_balanced(rows: list[dict[str, Any]], *, target: int, rng: np.random.Generator) -> list[dict[str, Any]]:
    buckets: dict[bool, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[bool(row.get("api_judge", {}).get("correct"))].append(row)
    if not buckets:
        return []
    sampled: list[dict[str, Any]] = []
    per_bucket = max(1, target // max(1, len(buckets)))
    for bucket_value in sorted(buckets):
        sampled.extend(_sample_without_replacement(buckets[bucket_value], per_bucket, rng))
    remaining = target - len(sampled)
    if remaining > 0:
        selected_ids = {id(row) for row in sampled}
        leftovers = [row for row in rows if id(row) not in selected_ids]
        sampled.extend(_sample_without_replacement(leftovers, remaining, rng))
    rng.shuffle(sampled)
    return sampled[:target]


def _sample_without_replacement(rows: list[dict[str, Any]], count: int, rng: np.random.Generator) -> list[dict[str, Any]]:
    if not rows or count <= 0:
        return []
    count = min(count, len(rows))
    indices = rng.choice(len(rows), size=count, replace=False)
    return [rows[int(index)] for index in indices]


def _audit_row(row: dict[str, Any], *, source: dict[str, Any]) -> dict[str, Any]:
    api_judge = dict(row.get("api_judge", {}))
    source_meta = dict(row.get("source_meta", {}))
    return {
        "audit_index": "",
        "model": source["model"],
        "dataset": source["dataset"],
        "source_file": row.get("_source_file"),
        "id": row.get("id"),
        "source_question_id": source_meta.get("source_question_id") or row.get("source_pair_id") or row.get("source_sample_id"),
        "question": row.get("question"),
        "reference_answers": row.get("reference_answers", []),
        "generated_answer": row.get("generated_answer"),
        "api_correct": api_judge.get("correct"),
        "api_confidence": api_judge.get("confidence"),
        "api_reason": api_judge.get("reason"),
        "api_matched_reference": api_judge.get("matched_reference"),
        "human_correct": "",
        "human_notes": "",
        "audit_actor": "",
        "audit_type": "real_human",
    }


def _write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            csv_row = {field: row.get(field, "") for field in CSV_FIELDS}
            csv_row["reference_answers"] = json.dumps(row.get("reference_answers", []), ensure_ascii=False)
            writer.writerow(csv_row)


def _write_summary(rows: list[dict[str, Any]], csv_path: Path, json_path: Path) -> None:
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_instructions(path: Path) -> None:
    path.write_text(
        """# ODD-HEW Human Audit Packet

Fill `human_correct` for each row:

- `1` / `true` / `correct`: generated answer is semantically supported by the references.
- `0` / `false` / `incorrect`: generated answer contradicts references, is unsupported, or fails to answer.

Use `human_notes` for short disagreement reasons, for example:

- `semantic equivalent`
- `too vague`
- `wrong entity`
- `reference incomplete`
- `uncertain: needs domain knowledge`

Do not edit `api_correct`, `api_reason`, or source metadata columns.

After filling labels, run:

```bash
python -m qallmscan.audit_summary \\
  --audit-csv outputs/human_audit/odd_hew/odd_hew_human_audit_sample.csv \\
  --out-json outputs/analysis/audit/odd_hew_human_audit_summary.json \\
  --out-csv outputs/analysis/audit/odd_hew_human_audit_summary.csv
```
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
