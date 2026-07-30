"""Summarize human audit labels for LLM-judge correctness annotations."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


TRUE_VALUES = {"1", "true", "t", "yes", "y", "correct", "right", "是", "正确", "对"}
FALSE_VALUES = {"0", "false", "f", "no", "n", "incorrect", "wrong", "否", "错误", "错"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.audit_summary",
        description="Summarize human audit agreement with DeepSeek/API judge labels.",
    )
    parser.add_argument("--audit-csv", required=True, help="CSV created by sample_human_audit.sh.")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-csv", default=None)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    summary = summarize_audit_csv(
        audit_csv_path=Path(args.audit_csv),
        out_json_path=Path(args.out_json),
        out_csv_path=Path(args.out_csv) if args.out_csv else None,
    )
    if summary["labeled_rows"] == 0:
        LOGGER.warning("No human_correct values were filled; agreement was not computed.")
    else:
        LOGGER.info("Overall human/API agreement: %.4f", summary["overall"]["agreement"])
    return 0


def summarize_audit_csv(
    *,
    audit_csv_path: Path,
    out_json_path: Path,
    out_csv_path: Path | None = None,
) -> dict[str, Any]:
    rows = _read_csv(audit_csv_path)
    total_rows = len(rows)
    labeled_rows = [row for row in rows if _parse_bool(row.get("human_correct")) is not None]
    unlabeled_rows = total_rows - len(labeled_rows)
    summary: dict[str, Any] = {
        "audit_csv": str(audit_csv_path),
        "total_rows": total_rows,
        "labeled_rows": len(labeled_rows),
        "unlabeled_rows": unlabeled_rows,
        "status": "needs_human_labels" if not labeled_rows else "ok",
        "audit_metadata": _audit_metadata(rows),
        "overall": _summarize_rows(labeled_rows),
        "by_dataset": {},
        "by_model_dataset": {},
        "disagreement_examples": [],
    }

    by_dataset: dict[str, list[dict[str, str]]] = defaultdict(list)
    by_model_dataset: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in labeled_rows:
        dataset = _normalize_dataset(row.get("dataset", ""))
        model = _normalize_model(row.get("model", ""))
        by_dataset[dataset].append(row)
        by_model_dataset[f"{model}::{dataset}"].append(row)
    summary["by_dataset"] = {dataset: _summarize_rows(dataset_rows) for dataset, dataset_rows in sorted(by_dataset.items())}
    summary["by_model_dataset"] = {
        key: _summarize_rows(group_rows)
        for key, group_rows in sorted(by_model_dataset.items())
    }
    summary["disagreement_examples"] = _disagreement_examples(labeled_rows)

    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if out_csv_path is not None:
        _write_group_csv(summary, out_csv_path)
    return summary



def _audit_metadata(rows: list[dict[str, str]]) -> dict[str, Any]:
    actor_counts: Counter[str] = Counter()
    type_counts: Counter[str] = Counter()
    for row in rows:
        actor = str(row.get("audit_actor") or "unspecified").strip() or "unspecified"
        audit_type = str(row.get("audit_type") or "unspecified").strip() or "unspecified"
        actor_counts[actor] += 1
        type_counts[audit_type] += 1
    return {
        "audit_actor_counts": dict(sorted(actor_counts.items())),
        "audit_type_counts": dict(sorted(type_counts.items())),
    }

def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _parse_bool(value: Any) -> bool | None:
    if value is None:
        return None
    normalized = str(value).strip().lower()
    if not normalized:
        return None
    if normalized in TRUE_VALUES:
        return True
    if normalized in FALSE_VALUES:
        return False
    raise ValueError(f"Cannot parse boolean audit value: {value!r}")


def _normalize_dataset(value: str) -> str:
    text = str(value or "").strip().lower()
    if "truthfulqa" in text:
        return "truthfulqa"
    if "halueval" in text:
        return "halueval"
    if "triviaqa" in text or "trivia_qa" in text:
        return "triviaqa"
    if "sciq" in text:
        return "sciq"
    return text or "unknown"


def _normalize_model(value: str) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return "unknown_model"
    if "llama" in text and "2" in text:
        return "llama2"
    if "qwen" in text:
        return "qwen2"
    return text


def _summarize_rows(rows: list[dict[str, str]]) -> dict[str, Any]:
    if not rows:
        return {
            "labeled_rows": 0,
            "agreement": None,
            "num_agree": 0,
            "num_disagree": 0,
            "api_positive_rate": None,
            "human_positive_rate": None,
            "disagreement_note_counts": {},
        }
    api_values = [_parse_bool(row.get("api_correct")) for row in rows]
    human_values = [_parse_bool(row.get("human_correct")) for row in rows]
    valid_pairs = [(api, human, row) for api, human, row in zip(api_values, human_values, rows) if api is not None and human is not None]
    agree = sum(1 for api, human, _ in valid_pairs if api == human)
    disagree_rows = [row for api, human, row in valid_pairs if api != human]
    return {
        "labeled_rows": len(valid_pairs),
        "agreement": None if not valid_pairs else float(agree / len(valid_pairs)),
        "num_agree": int(agree),
        "num_disagree": int(len(disagree_rows)),
        "api_positive_rate": None if not valid_pairs else float(sum(bool(api) for api, _, _ in valid_pairs) / len(valid_pairs)),
        "human_positive_rate": None if not valid_pairs else float(sum(bool(human) for _, human, _ in valid_pairs) / len(valid_pairs)),
        "disagreement_note_counts": dict(_note_counts(disagree_rows)),
    }


def _note_counts(rows: list[dict[str, str]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in rows:
        note = str(row.get("human_notes") or "").strip()
        counts[note if note else "no_human_note"] += 1
    return counts


def _disagreement_examples(rows: list[dict[str, str]], limit: int = 25) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for row in rows:
        api = _parse_bool(row.get("api_correct"))
        human = _parse_bool(row.get("human_correct"))
        if api is None or human is None or api == human:
            continue
        examples.append(
            {
                "id": row.get("id"),
                "dataset": _normalize_dataset(row.get("dataset", "")),
                "api_correct": api,
                "human_correct": human,
                "question": row.get("question"),
                "generated_answer": row.get("generated_answer"),
                "api_reason": row.get("api_reason"),
                "human_notes": row.get("human_notes"),
            }
        )
        if len(examples) >= limit:
            break
    return examples


def _write_group_csv(summary: dict[str, Any], out_csv_path: Path) -> None:
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"group_type": "overall", "group": "overall", **summary["overall"]}]
    rows.extend({"group_type": "dataset", "group": dataset, **payload} for dataset, payload in summary["by_dataset"].items())
    rows.extend(
        {"group_type": "model_dataset", "group": key, **payload}
        for key, payload in summary.get("by_model_dataset", {}).items()
    )
    fieldnames = [
        "group_type",
        "group",
        "labeled_rows",
        "agreement",
        "num_agree",
        "num_disagree",
        "api_positive_rate",
        "human_positive_rate",
        "disagreement_note_counts",
    ]
    with out_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            serializable = dict(row)
            serializable["disagreement_note_counts"] = json.dumps(
                serializable.get("disagreement_note_counts", {}),
                ensure_ascii=False,
            )
            writer.writerow(serializable)
