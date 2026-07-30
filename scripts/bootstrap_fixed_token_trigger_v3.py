#!/usr/bin/env python3
"""Paired question-group bootstrap against a fixed-token low-confidence trigger."""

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
from qallmscan.analysis.online_external_baselines import (  # noqa: E402
    _LOW_CONFIDENCE_TRIGGER_SCORERS,
    _group_records,
)
from qallmscan.pipeline.feature_store import load_feature_records  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-checkpoint", required=True)
    parser.add_argument("--candidate-features", required=True)
    parser.add_argument("--trigger-features", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--trigger", default="low_confidence_high_entropy_trigger")
    parser.add_argument("--token-checkpoints", nargs="*", type=int, default=[1, 2, 4, 8, 16])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.trigger not in _LOW_CONFIDENCE_TRIGGER_SCORERS:
        raise ValueError(f"Unknown low-confidence trigger: {args.trigger}")
    candidate_records = load_feature_records(Path(args.candidate_features))
    candidate_scores = _score_checkpoint(
        checkpoint_path=Path(args.candidate_checkpoint),
        records=candidate_records,
        requested_device=args.device,
    )
    candidate_groups = _group_online_records(candidate_records, candidate_scores)
    trigger_groups = _group_records(load_feature_records(Path(args.trigger_features)))
    if sorted(candidate_groups) != sorted(trigger_groups):
        raise ValueError("Candidate and trigger answer groups do not match")
    scorer = _LOW_CONFIDENCE_TRIGGER_SCORERS[args.trigger].func
    result = {
        "candidate_checkpoint": args.candidate_checkpoint,
        "candidate_features": args.candidate_features,
        "trigger_features": args.trigger_features,
        "trigger": args.trigger,
        "resample_group": "question",
        "num_resamples": int(args.num_resamples),
        "token_checkpoints": {},
    }
    all_ids = sorted(candidate_groups)
    for checkpoint in sorted(set(args.token_checkpoints)):
        group_ids = [
            group_id
            for group_id in all_ids
            if max(step["step_index"] for step in candidate_groups[group_id]["steps"]) > checkpoint
            and max(step["step_index"] for step in trigger_groups[group_id]["steps"]) > checkpoint
        ]
        labels = np.asarray([candidate_groups[group_id]["label"] for group_id in group_ids], dtype=np.int64)
        candidate = np.asarray(
            [
                _top3(
                    [step["score"] for step in candidate_groups[group_id]["steps"] if step["step_index"] <= checkpoint]
                )
                for group_id in group_ids
            ],
            dtype=np.float64,
        )
        baseline = np.asarray(
            [
                max(
                    scorer(step["features"])
                    for step in trigger_groups[group_id]["steps"]
                    if step["step_index"] <= checkpoint
                )
                for group_id in group_ids
            ],
            dtype=np.float64,
        )
        units = _resample_units(group_ids, candidate_groups, resample_group="question")
        result["token_checkpoints"][str(checkpoint)] = {
            "eligible_answers": len(group_ids),
            "coverage": len(group_ids) / max(len(all_ids), 1),
            "comparison": paired_bootstrap_metric_differences(
                labels=labels,
                baseline_scores=baseline,
                candidate_scores=candidate,
                num_resamples=args.num_resamples,
                seed=args.seed,
                resample_units=units,
            ),
        }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def _top3(values: list[float]) -> float:
    return float(np.mean(sorted((float(value) for value in values), reverse=True)[:3]))


if __name__ == "__main__":
    raise SystemExit(main())
