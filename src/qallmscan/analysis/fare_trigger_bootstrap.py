"""Paired fixed-token bootstrap: FARE-Current versus simple uncertainty triggers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from qallmscan.analysis.online_bootstrap_compare import _resample_units, _score_checkpoint, paired_bootstrap_metric_differences
from qallmscan.pipeline.feature_store import load_feature_records


TRIGGERS = {
    "max_entropy": ("online.last_token_entropy", "max", 1.0),
    "single_nll": ("online.last_token_nll", "last", 1.0),
    "min_top1_probability": ("online.last_top1_prob", "min", -1.0),
    "margin_collapse": ("online.last_top1_top2_margin", "min", -1.0),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare FARE-Current to fixed-token uncertainty triggers.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--token-checkpoints", nargs="*", type=int, default=[1, 2, 4, 8, 16])
    parser.add_argument("--num-resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_fare_trigger_bootstrap(
        checkpoint_path=Path(args.checkpoint),
        features_path=Path(args.features),
        out_path=Path(args.out),
        requested_device=args.device,
        token_checkpoints=[int(value) for value in args.token_checkpoints],
        num_resamples=args.num_resamples,
        seed=args.seed,
    )
    print(json.dumps({"token_checkpoints": list(result["token_checkpoints"]), "triggers": list(TRIGGERS)}, indent=2))
    return 0


def run_fare_trigger_bootstrap(
    *,
    checkpoint_path: Path,
    features_path: Path,
    out_path: Path,
    requested_device: str = "auto",
    token_checkpoints: list[int] | None = None,
    num_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare learned FARE scores to four non-learned triggers at exact k."""
    records = load_feature_records(features_path)
    if not records:
        raise ValueError("Feature records cannot be empty")
    names = [str(name) for name in records[0]["feature_names"]]
    missing = [name for name, _, _ in TRIGGERS.values() if name not in names]
    if missing:
        raise ValueError(f"Required current-state features missing: {missing}")
    fares = _score_checkpoint(checkpoint_path=checkpoint_path, records=records, requested_device=requested_device)
    groups = _group_records(records, fares, names)
    checkpoints = sorted({int(value) for value in (token_checkpoints or [1, 2, 4, 8, 16])})
    result: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "features": str(features_path),
        "resample_group": "question",
        "num_resamples": int(num_resamples),
        "candidate": "fare_current",
        "trigger_definitions": {
            key: {"feature": feature, "reducer": reducer, "risk_sign": sign}
            for key, (feature, reducer, sign) in TRIGGERS.items()
        },
        "token_checkpoints": {},
    }
    for checkpoint in checkpoints:
        eligible_ids = sorted(group_id for group_id, group in groups.items() if checkpoint in group["steps"])
        if not eligible_ids:
            continue
        labels = np.asarray([int(groups[group_id]["label"]) for group_id in eligible_ids], dtype=np.int64)
        units = _resample_units(eligible_ids, groups, resample_group="question")
        entry: dict[str, Any] = {
            "eligible_answers": int(len(eligible_ids)),
            "coverage": float(len(eligible_ids) / max(len(groups), 1)),
            "comparisons": {},
        }
        candidate = np.asarray([float(groups[group_id]["steps"][checkpoint]["fare"]) for group_id in eligible_ids], dtype=np.float64)
        for trigger_name, (feature_name, reducer, sign) in TRIGGERS.items():
            trigger = np.asarray(
                [float(sign * _reduce([step[feature_name] for step in groups[group_id]["steps"].values() if int(step["step"]) <= checkpoint], reducer)) for group_id in eligible_ids],
                dtype=np.float64,
            )
            entry["comparisons"][trigger_name] = paired_bootstrap_metric_differences(
                labels=labels,
                baseline_scores=trigger,
                candidate_scores=candidate,
                num_resamples=num_resamples,
                seed=seed,
                resample_units=units,
            )
        result["token_checkpoints"][str(checkpoint)] = entry
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def _group_records(records: list[dict[str, Any]], fares: np.ndarray, names: list[str]) -> dict[str, dict[str, Any]]:
    indices = {name: position for position, name in enumerate(names)}
    groups: dict[str, dict[str, Any]] = {}
    for record, fare in zip(records, fares):
        online = dict(record.get("diagnostics", {}).get("online_generation", {}))
        answer_id = str(online.get("source_sample_id") or record.get("pair_id") or record["id"])
        question_id = str(online.get("source_question_id") or online.get("source_pair_id") or record.get("pair_id") or answer_id)
        step = int(online.get("step_index", 0))
        if step <= 0:
            raise ValueError(f"Missing positive step index in {answer_id}")
        group = groups.setdefault(answer_id, {"label": int(record["label"]), "question_group_id": question_id, "steps": {}})
        if int(group["label"]) != int(record["label"]):
            raise ValueError(f"Inconsistent label in group {answer_id}")
        vector = np.asarray(record["feature_vector"], dtype=np.float64)
        group["steps"][step] = {
            "step": step,
            "fare": float(fare),
            **{feature: float(vector[indices[feature]]) for feature, _, _ in TRIGGERS.values()},
        }
    return groups


def _reduce(values: list[float], reducer: str) -> float:
    if not values:
        raise ValueError("A fixed-token trigger received no visible values")
    if reducer == "last":
        return float(values[-1])
    if reducer == "max":
        return float(np.max(values))
    if reducer == "min":
        return float(np.min(values))
    raise ValueError(f"Unsupported trigger reducer: {reducer}")


if __name__ == "__main__":
    raise SystemExit(main())
