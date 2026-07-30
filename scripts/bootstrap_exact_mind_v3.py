#!/usr/bin/env python3
"""Paired question-group bootstrap of ODD-HEW-Probe against exact MIND."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from qallmscan.analysis.online_bootstrap_compare import (  # noqa: E402
    _group_online_records,
    _resample_units,
    _score_checkpoint,
    paired_bootstrap_metric_differences,
)
from qallmscan.pipeline.feature_store import load_feature_records  # noqa: E402
from qallmscan.pipeline.mind_baseline import _load_jsonl, _mind_score_groups  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-checkpoint", required=True)
    parser.add_argument("--candidate-features", required=True)
    parser.add_argument("--mind-scores", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--token-checkpoints", nargs="*", type=int, default=[1, 2, 4, 8, 16])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    candidate_records = load_feature_records(Path(args.candidate_features))
    candidate_scores = _score_checkpoint(
        checkpoint_path=Path(args.candidate_checkpoint),
        records=candidate_records,
        requested_device=args.device,
    )
    candidate_groups = _group_online_records(candidate_records, candidate_scores)
    mind_groups = _mind_score_groups(_load_jsonl(Path(args.mind_scores)))
    group_ids = sorted(candidate_groups)
    if group_ids != sorted(mind_groups):
        missing_candidate = sorted(set(mind_groups) - set(candidate_groups))
        missing_mind = sorted(set(candidate_groups) - set(mind_groups))
        raise ValueError(
            "Candidate and exact MIND answer groups do not match: "
            f"candidate_missing={missing_candidate[:1]}, mind_missing={missing_mind[:1]}"
        )
    for group_id in group_ids:
        if int(candidate_groups[group_id]["label"]) != int(mind_groups[group_id]["label"]):
            raise ValueError(f"Mismatched label for answer group {group_id}")

    labels = np.asarray([candidate_groups[group_id]["label"] for group_id in group_ids], dtype=np.int64)
    units = _resample_units(group_ids, candidate_groups, resample_group="question")
    result = {
        "baseline": "Exact MIND adaptation",
        "candidate": "ODD-HEW-Probe",
        "candidate_checkpoint": args.candidate_checkpoint,
        "candidate_features": args.candidate_features,
        "mind_scores": args.mind_scores,
        "num_answers": len(group_ids),
        "num_resamples": int(args.num_resamples),
        "resample_group": "question",
        "answer_level": {
            aggregator: paired_bootstrap_metric_differences(
                labels=labels,
                baseline_scores=_aggregate_group_scores(group_ids, mind_groups, aggregator),
                candidate_scores=_aggregate_group_scores(group_ids, candidate_groups, aggregator),
                num_resamples=args.num_resamples,
                seed=args.seed,
                resample_units=units,
            )
            for aggregator in ("last", "mean", "top3_mean")
        },
        "token_checkpoints": {},
    }
    for checkpoint in sorted(set(args.token_checkpoints)):
        eligible_ids = [
            group_id
            for group_id in group_ids
            if _final_step(candidate_groups[group_id]) > checkpoint
            and _final_step(mind_groups[group_id]) > checkpoint
        ]
        eligible_labels = np.asarray(
            [candidate_groups[group_id]["label"] for group_id in eligible_ids], dtype=np.int64
        )
        eligible_units = _resample_units(eligible_ids, candidate_groups, resample_group="question")
        comparison = paired_bootstrap_metric_differences(
            labels=eligible_labels,
            baseline_scores=_top3_group_scores(eligible_ids, mind_groups, checkpoint=checkpoint),
            candidate_scores=_top3_group_scores(eligible_ids, candidate_groups, checkpoint=checkpoint),
            num_resamples=args.num_resamples,
            seed=args.seed,
            resample_units=eligible_units,
        )
        result["token_checkpoints"][str(checkpoint)] = {
            "eligible_answers": len(eligible_ids),
            "coverage": len(eligible_ids) / max(len(group_ids), 1),
            "aggregators": {"top3_mean": comparison},
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def _final_step(group: dict) -> int:
    return max(int(step["step_index"]) for step in group["steps"])


def _top3_group_scores(group_ids: list[str], groups: dict, checkpoint: int | None = None) -> np.ndarray:
    scores = []
    for group_id in group_ids:
        values = [
            float(step["score"])
            for step in groups[group_id]["steps"]
            if checkpoint is None or int(step["step_index"]) <= checkpoint
        ]
        scores.append(float(np.mean(sorted(values, reverse=True)[:3])))
    return np.asarray(scores, dtype=np.float64)


def _aggregate_group_scores(group_ids: list[str], groups: dict, aggregator: str) -> np.ndarray:
    scores = []
    for group_id in group_ids:
        steps = sorted(groups[group_id]["steps"], key=lambda item: int(item["step_index"]))
        values = [float(step["score"]) for step in steps]
        if aggregator == "last":
            score = values[-1]
        elif aggregator == "mean":
            score = float(np.mean(values))
        elif aggregator == "top3_mean":
            score = float(np.mean(sorted(values, reverse=True)[:3]))
        else:  # pragma: no cover - callers use the fixed tuple above.
            raise ValueError(f"Unsupported answer aggregator: {aggregator}")
        scores.append(score)
    return np.asarray(scores, dtype=np.float64)


if __name__ == "__main__":
    raise SystemExit(main())
