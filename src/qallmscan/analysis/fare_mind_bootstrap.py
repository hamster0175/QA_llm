"""Paired grouped bootstrap for FARE-Current versus an Exact-MIND replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from qallmscan.analysis.online_bootstrap_compare import _resample_units, paired_bootstrap_metric_differences


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare FARE-Current and Exact-MIND at matched visible tokens.")
    parser.add_argument("--fare-scores", required=True)
    parser.add_argument("--mind-scores", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--token-checkpoints", nargs="*", type=int, default=[1, 2, 4, 8, 16])
    parser.add_argument("--num-resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = compare_fare_to_mind(
        fare_scores_path=Path(args.fare_scores),
        mind_scores_path=Path(args.mind_scores),
        out_path=Path(args.out),
        token_checkpoints=[int(value) for value in args.token_checkpoints],
        num_resamples=args.num_resamples,
        seed=args.seed,
    )
    print(json.dumps({"token_checkpoints": list(result["token_checkpoints"])}, ensure_ascii=False))
    return 0


def compare_fare_to_mind(
    *,
    fare_scores_path: Path,
    mind_scores_path: Path,
    out_path: Path,
    token_checkpoints: list[int],
    num_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare scores for identical answers at each exact visible-token budget."""
    fare = _load_fare_scores(fare_scores_path)
    mind = _load_mind_scores(mind_scores_path)
    common = sorted(set(fare) & set(mind))
    if not common:
        raise ValueError("FARE and Exact-MIND score files have no common answer ids")
    result: dict[str, Any] = {
        "candidate": "fare_current",
        "baseline": "exact_mind",
        "fare_scores": str(fare_scores_path),
        "mind_scores": str(mind_scores_path),
        "resample_group": "question",
        "num_resamples": int(num_resamples),
        "matched_answers": int(len(common)),
        "token_checkpoints": {},
    }
    for checkpoint in sorted(set(token_checkpoints)):
        ids = [answer_id for answer_id in common if checkpoint in fare[answer_id]["steps"] and checkpoint in mind[answer_id]["steps"]]
        if not ids:
            continue
        labels = np.asarray([fare[answer_id]["label"] for answer_id in ids], dtype=np.int64)
        if any(int(fare[answer_id]["label"]) != int(mind[answer_id]["label"]) for answer_id in ids):
            raise ValueError(f"Label mismatch between FARE and MIND at token {checkpoint}")
        groups = {answer_id: {"question_group_id": fare[answer_id]["question_group_id"]} for answer_id in ids}
        result["token_checkpoints"][str(checkpoint)] = {
            "eligible_answers": int(len(ids)),
            "coverage_of_matched_answers": float(len(ids) / len(common)),
            "comparison": paired_bootstrap_metric_differences(
                labels=labels,
                baseline_scores=np.asarray([mind[answer_id]["steps"][checkpoint] for answer_id in ids], dtype=np.float64),
                candidate_scores=np.asarray([fare[answer_id]["steps"][checkpoint] for answer_id in ids], dtype=np.float64),
                num_resamples=num_resamples,
                seed=seed,
                resample_units=_resample_units(ids, groups, resample_group="question"),
            ),
        }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def _load_fare_scores(path: Path) -> dict[str, dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    for row in _load_jsonl(path):
        answer_id = str(row["id"])
        group = groups.setdefault(
            answer_id,
            {"label": int(row["label"]), "question_group_id": str(row["source_question_id"]), "steps": {}},
        )
        if group["label"] != int(row["label"]):
            raise ValueError(f"Inconsistent FARE label for {answer_id}")
        group["steps"][int(row["step_index"])] = float(row["score"])
    return groups


def _load_mind_scores(path: Path) -> dict[str, dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    for row in _load_jsonl(path):
        answer_id = str(row["id"])
        group = groups.setdefault(
            answer_id,
            {"label": int(row["label"]), "question_group_id": str(row["source_question_id"]), "steps": {}},
        )
        if group["label"] != int(row["label"]):
            raise ValueError(f"Inconsistent Exact-MIND label for {answer_id}")
        for step in row.get("steps", []):
            group["steps"][int(step["step_index"])] = float(step["score"])
    return groups


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


if __name__ == "__main__":
    raise SystemExit(main())
