#!/usr/bin/env python
"""Paired bootstrap for ODD-HEW detectors against low-confidence triggers."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from qallmscan.analysis.online_bootstrap_compare import (  # noqa: E402
    _group_online_records,
    _group_scores,
    _resample_units,
    _score_checkpoint,
    paired_bootstrap_metric_differences,
)
from qallmscan.analysis.online_external_baselines import (  # noqa: E402
    _LOW_CONFIDENCE_TRIGGER_SCORERS,
    _group_records,
    _score_trigger_groups,
)
from qallmscan.pipeline.feature_store import load_feature_records  # noqa: E402


OUT_ROOT = Path("outputs/analysis/paper_tables")
BOOTSTRAP_ROOT = OUT_ROOT / "low_confidence_trigger_bootstrap"


@dataclass(frozen=True)
class DetectorSpec:
    model: str
    dataset: str
    method: str
    method_key: str
    checkpoint: Path
    features: Path
    low_confidence_result: Path


DETECTORS: tuple[DetectorSpec, ...] = (
    DetectorSpec(
        model="llama-2-7b-hf",
        dataset="halueval",
        method="ODD-HEW-Lite",
        method_key="online_scalar_trajectory_v2_no_length",
        checkpoint=Path("outputs/checkpoints/llama-2-7b-hf/halueval_qa_online_standardized_baselines/online_scalar_trajectory_v2_no_length/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/llama-2-7b-hf/halueval_qa_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz"),
        low_confidence_result=Path("outputs/analysis/llama-2-7b-hf/halueval_qa_online_standardized_baselines/low_confidence_triggers.json"),
    ),
    DetectorSpec(
        model="llama-2-7b-hf",
        dataset="halueval",
        method="ODD-HEW-Probe",
        method_key="online_hidden_plus_odd_hew",
        checkpoint=Path("outputs/checkpoints/llama-2-7b-hf/halueval_qa_online_mind_hidden_baselines/online_hidden_plus_odd_hew/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/llama-2-7b-hf/halueval_qa_online_hidden_replay/mind_hidden_work/selected/online_hidden_plus_odd_hew/test.npz"),
        low_confidence_result=Path("outputs/analysis/llama-2-7b-hf/halueval_qa_online_standardized_baselines/low_confidence_triggers.json"),
    ),
    DetectorSpec(
        model="llama-2-7b-hf",
        dataset="triviaqa",
        method="ODD-HEW-Lite",
        method_key="online_scalar_trajectory_v2_no_length",
        checkpoint=Path("outputs/checkpoints/llama-2-7b-hf/triviaqa_online_standardized_baselines/online_scalar_trajectory_v2_no_length/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/llama-2-7b-hf/triviaqa_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz"),
        low_confidence_result=Path("outputs/analysis/llama-2-7b-hf/triviaqa_online_standardized_baselines/low_confidence_triggers.json"),
    ),
    DetectorSpec(
        model="llama-2-7b-hf",
        dataset="triviaqa",
        method="ODD-HEW-Probe",
        method_key="online_hidden_plus_odd_hew",
        checkpoint=Path("outputs/checkpoints/llama-2-7b-hf/triviaqa_online_mind_hidden_baselines/online_hidden_plus_odd_hew/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/llama-2-7b-hf/triviaqa_online_hidden_replay/mind_hidden_work/selected/online_hidden_plus_odd_hew/test.npz"),
        low_confidence_result=Path("outputs/analysis/llama-2-7b-hf/triviaqa_online_standardized_baselines/low_confidence_triggers.json"),
    ),
    DetectorSpec(
        model="llama-2-7b-hf",
        dataset="sciq",
        method="ODD-HEW-Lite",
        method_key="online_scalar_trajectory_v2_no_length",
        checkpoint=Path("outputs/checkpoints/llama-2-7b-hf/sciq_online_standardized_baselines/online_scalar_trajectory_v2_no_length/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/llama-2-7b-hf/sciq_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz"),
        low_confidence_result=Path("outputs/analysis/llama-2-7b-hf/sciq_online_standardized_baselines/low_confidence_triggers.json"),
    ),
    DetectorSpec(
        model="llama-2-7b-hf",
        dataset="truthfulqa",
        method="ODD-HEW-Lite",
        method_key="online_scalar_trajectory_v2_no_length",
        checkpoint=Path("outputs/checkpoints/llama-2-7b-hf/truthfulqa_online_generation_full_standardized_baselines/online_scalar_trajectory_v2_no_length/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/llama-2-7b-hf/truthfulqa_online_generation_full_standardized/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz"),
        low_confidence_result=Path("outputs/analysis/llama-2-7b-hf/truthfulqa_online_generation_full_standardized_baselines/external_baselines.json"),
    ),
    DetectorSpec(
        model="llama-2-7b-hf",
        dataset="truthfulqa",
        method="ODD-HEW-Probe",
        method_key="online_hidden_plus_odd_hew",
        checkpoint=Path("outputs/checkpoints/llama-2-7b-hf/truthfulqa_online_generation_full_standardized_baselines/online_hidden_plus_odd_hew/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/llama-2-7b-hf/truthfulqa_online_generation_full_standardized/selected_standardized_baselines/online_hidden_plus_odd_hew/test.npz"),
        low_confidence_result=Path("outputs/analysis/llama-2-7b-hf/truthfulqa_online_generation_full_standardized_baselines/external_baselines.json"),
    ),
    DetectorSpec(
        model="qwen2-7b-instruct",
        dataset="halueval",
        method="ODD-HEW-Lite",
        method_key="online_scalar_trajectory_v2_no_length",
        checkpoint=Path("outputs/checkpoints/qwen2-7b-instruct/halueval_qa_online_standardized_baselines/online_scalar_trajectory_v2_no_length/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/qwen2-7b-instruct/halueval_qa_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz"),
        low_confidence_result=Path("outputs/analysis/qwen2-7b-instruct/halueval_qa_online_standardized_baselines/low_confidence_triggers.json"),
    ),
    DetectorSpec(
        model="qwen2-7b-instruct",
        dataset="halueval",
        method="ODD-HEW-Probe",
        method_key="online_hidden_plus_odd_hew",
        checkpoint=Path("outputs/checkpoints/qwen2-7b-instruct/halueval_qa_online_mind_hidden_baselines/online_hidden_plus_odd_hew/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/qwen2-7b-instruct/halueval_qa_online/mind_hidden_work/selected/online_hidden_plus_odd_hew/test.npz"),
        low_confidence_result=Path("outputs/analysis/qwen2-7b-instruct/halueval_qa_online_standardized_baselines/low_confidence_triggers.json"),
    ),
    DetectorSpec(
        model="qwen2-7b-instruct",
        dataset="triviaqa",
        method="ODD-HEW-Lite",
        method_key="online_scalar_trajectory_v2_no_length",
        checkpoint=Path("outputs/checkpoints/qwen2-7b-instruct/triviaqa_online_standardized_baselines/online_scalar_trajectory_v2_no_length/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/qwen2-7b-instruct/triviaqa_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz"),
        low_confidence_result=Path("outputs/analysis/qwen2-7b-instruct/triviaqa_online_standardized_baselines/low_confidence_triggers.json"),
    ),
    DetectorSpec(
        model="qwen2-7b-instruct",
        dataset="triviaqa",
        method="ODD-HEW-Probe",
        method_key="online_hidden_plus_odd_hew",
        checkpoint=Path("outputs/checkpoints/qwen2-7b-instruct/triviaqa_online_mind_hidden_baselines/online_hidden_plus_odd_hew/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/qwen2-7b-instruct/triviaqa_online/mind_hidden_work/selected/online_hidden_plus_odd_hew/test.npz"),
        low_confidence_result=Path("outputs/analysis/qwen2-7b-instruct/triviaqa_online_standardized_baselines/low_confidence_triggers.json"),
    ),
    DetectorSpec(
        model="mistral-7b-instruct-v0.3",
        dataset="halueval",
        method="ODD-HEW-Lite",
        method_key="online_scalar_trajectory_v2_no_length",
        checkpoint=Path("outputs/checkpoints/mistral-7b-instruct-v0.3/halueval_qa_online_standardized_baselines/online_scalar_trajectory_v2_no_length/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/mistral-7b-instruct-v0.3/halueval_qa_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz"),
        low_confidence_result=Path("outputs/analysis/mistral-7b-instruct-v0.3/halueval_qa_online_standardized_baselines/low_confidence_triggers.json"),
    ),
    DetectorSpec(
        model="mistral-7b-instruct-v0.3",
        dataset="halueval",
        method="ODD-HEW-Probe",
        method_key="online_hidden_plus_odd_hew",
        checkpoint=Path("outputs/checkpoints/mistral-7b-instruct-v0.3/halueval_qa_online_mind_hidden_baselines/online_hidden_plus_odd_hew/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/mistral-7b-instruct-v0.3/halueval_qa_online/mind_hidden_work/selected/online_hidden_plus_odd_hew/test.npz"),
        low_confidence_result=Path("outputs/analysis/mistral-7b-instruct-v0.3/halueval_qa_online_standardized_baselines/low_confidence_triggers.json"),
    ),
    DetectorSpec(
        model="mistral-7b-instruct-v0.3",
        dataset="triviaqa",
        method="ODD-HEW-Lite",
        method_key="online_scalar_trajectory_v2_no_length",
        checkpoint=Path("outputs/checkpoints/mistral-7b-instruct-v0.3/triviaqa_online_standardized_baselines/online_scalar_trajectory_v2_no_length/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/mistral-7b-instruct-v0.3/triviaqa_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz"),
        low_confidence_result=Path("outputs/analysis/mistral-7b-instruct-v0.3/triviaqa_online_standardized_baselines/low_confidence_triggers.json"),
    ),
    DetectorSpec(
        model="mistral-7b-instruct-v0.3",
        dataset="triviaqa",
        method="ODD-HEW-Probe",
        method_key="online_hidden_plus_odd_hew",
        checkpoint=Path("outputs/checkpoints/mistral-7b-instruct-v0.3/triviaqa_online_mind_hidden_baselines/online_hidden_plus_odd_hew/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/mistral-7b-instruct-v0.3/triviaqa_online/mind_hidden_work/selected/online_hidden_plus_odd_hew/test.npz"),
        low_confidence_result=Path("outputs/analysis/mistral-7b-instruct-v0.3/triviaqa_online_standardized_baselines/low_confidence_triggers.json"),
    ),
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", default=str(OUT_ROOT))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-resamples", type=int, default=2000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--horizon", type=float, default=0.25)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    out_root = Path(args.out_root)
    bootstrap_root = out_root / "low_confidence_trigger_bootstrap"
    bootstrap_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for spec in DETECTORS:
        if args.models and spec.model not in set(args.models):
            continue
        if args.datasets and spec.dataset not in set(args.datasets):
            continue
        result = _run_one(
            spec=spec,
            bootstrap_root=bootstrap_root,
            requested_device=args.device,
            num_resamples=args.num_resamples,
            confidence=args.confidence,
            seed=args.seed,
            force=args.force,
            horizon=args.horizon,
        )
        rows.append(_summary_row(result))
        print(
            f"{result['model']}/{result['dataset']}/{result['method']}: "
            f"early25 vs {result.get('low_confidence_trigger')} "
            f"delta={_metric(result, ['early_horizon_comparison', 'metrics', 'auroc', 'delta'])}"
        )
    _write_json_csv(out_root / "low_confidence_trigger_bootstrap_deltas", rows)
    return 0


def _run_one(
    *,
    spec: DetectorSpec,
    bootstrap_root: Path,
    requested_device: str,
    num_resamples: int,
    confidence: float,
    seed: int,
    force: bool,
    horizon: float,
) -> dict[str, Any]:
    out_path = bootstrap_root / f"{spec.model}__{spec.dataset}__{spec.method_key}.json"
    if out_path.exists() and not force:
        return json.loads(out_path.read_text(encoding="utf-8"))
    missing = [str(path) for path in [spec.checkpoint, spec.features, spec.low_confidence_result] if not path.exists()]
    if missing:
        result = {
            "model": spec.model,
            "dataset": spec.dataset,
            "method": spec.method,
            "method_key": spec.method_key,
            "status": "missing_inputs",
            "missing": missing,
        }
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result

    low_confidence_payload = json.loads(spec.low_confidence_result.read_text(encoding="utf-8"))
    trigger_name = _best_low_confidence_trigger(low_confidence_payload, horizon=horizon)
    if trigger_name is None:
        result = {
            "model": spec.model,
            "dataset": spec.dataset,
            "method": spec.method,
            "method_key": spec.method_key,
            "status": "missing_low_confidence_trigger",
            "low_confidence_result": str(spec.low_confidence_result),
        }
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result
    trigger_features_path = Path(str(low_confidence_payload.get("features") or ""))
    if not trigger_features_path.exists():
        result = {
            "model": spec.model,
            "dataset": spec.dataset,
            "method": spec.method,
            "method_key": spec.method_key,
            "status": "missing_trigger_features",
            "low_confidence_result": str(spec.low_confidence_result),
            "trigger_features": str(trigger_features_path),
        }
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result

    records = load_feature_records(spec.features)
    detector_scores = _score_checkpoint(checkpoint_path=spec.checkpoint, records=records, requested_device=requested_device)
    detector_groups = _group_online_records(records, detector_scores)
    trigger_records = load_feature_records(trigger_features_path)
    trigger_groups = _group_records(trigger_records)
    group_ids = sorted(detector_groups)
    if group_ids != sorted(trigger_groups):
        detector_only = sorted(set(group_ids) - set(trigger_groups))[:10]
        trigger_only = sorted(set(trigger_groups) - set(group_ids))[:10]
        raise ValueError(
            f"Detector and low-confidence groups do not match for {spec.model}/{spec.dataset}; "
            f"detector_only={detector_only}, trigger_only={trigger_only}"
        )
    labels = np.asarray([int(detector_groups[group_id]["label"]) for group_id in group_ids], dtype=np.int64)
    for group_id in group_ids:
        if int(trigger_groups[group_id]["label"]) != int(detector_groups[group_id]["label"]):
            raise ValueError(f"Mismatched label for answer group {group_id}")
    scorer = _LOW_CONFIDENCE_TRIGGER_SCORERS[trigger_name]
    baseline_scores = _score_trigger_groups(group_ids, trigger_groups, scorer.func, horizon)
    candidate_answer_scores = _group_scores(group_ids, detector_groups, reducer=_top3_mean)
    candidate_early_scores = _group_scores(group_ids, detector_groups, reducer=_top3_mean, max_prefix_fraction=horizon)
    resample_units = _resample_units(group_ids, detector_groups, resample_group="question")

    answer_comparison = paired_bootstrap_metric_differences(
        labels=labels,
        baseline_scores=baseline_scores,
        candidate_scores=candidate_answer_scores,
        num_resamples=num_resamples,
        confidence=confidence,
        seed=seed,
        resample_units=resample_units,
    )
    early_comparison = paired_bootstrap_metric_differences(
        labels=labels,
        baseline_scores=baseline_scores,
        candidate_scores=candidate_early_scores,
        num_resamples=num_resamples,
        confidence=confidence,
        seed=seed,
        resample_units=resample_units,
    )
    result = {
        "model": spec.model,
        "dataset": spec.dataset,
        "method": spec.method,
        "method_key": spec.method_key,
        "status": "available",
        "checkpoint": str(spec.checkpoint),
        "features": str(spec.features),
        "low_confidence_result": str(spec.low_confidence_result),
        "trigger_features": str(trigger_features_path),
        "low_confidence_trigger": trigger_name,
        "low_confidence_description": scorer.description,
        "horizon": f"{horizon:.2f}",
        "num_answers": int(labels.size),
        "num_positive": int((labels == 1).sum()),
        "num_negative": int((labels == 0).sum()),
        "num_resamples": int(num_resamples),
        "confidence": float(confidence),
        "seed": int(seed),
        "resample_group": "question",
        "num_resample_units": len(resample_units),
        "answer_top3_comparison": answer_comparison,
        "early_horizon_comparison": early_comparison,
        "note": "Baseline is the strongest low-confidence trigger at the same horizon; candidate is detector Top3 risk.",
    }
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _best_low_confidence_trigger(payload: dict[str, Any], *, horizon: float) -> str | None:
    horizon_key = f"{horizon:.2f}"
    best_name = None
    best_auroc = None
    for name, baseline in dict(payload.get("baselines", {})).items():
        if not str(name).startswith("low_confidence_") or baseline.get("status") != "ok":
            continue
        auroc = _metric(baseline, ["answer_level", horizon_key, "auroc"])
        if auroc is None:
            continue
        value = float(auroc)
        if best_auroc is None or value > best_auroc:
            best_name = str(name)
            best_auroc = value
    return best_name


def _top3_mean(steps: list[dict[str, float]]) -> float:
    scores = sorted((float(step["score"]) for step in steps), reverse=True)
    return float(np.mean(scores[: min(3, len(scores))]))


def _summary_row(result: dict[str, Any]) -> dict[str, Any]:
    if result.get("status") != "available":
        return {
            "model": result.get("model"),
            "dataset": result.get("dataset"),
            "method": result.get("method"),
            "method_key": result.get("method_key"),
            "status": result.get("status"),
            "missing": json.dumps(result.get("missing", []), ensure_ascii=False),
        }
    early_auroc = _metric(result, ["early_horizon_comparison", "metrics", "auroc"])
    answer_auroc = _metric(result, ["answer_top3_comparison", "metrics", "auroc"])
    return {
        "model": result.get("model"),
        "dataset": result.get("dataset"),
        "method": result.get("method"),
        "method_key": result.get("method_key"),
        "status": result.get("status"),
        "low_confidence_trigger": result.get("low_confidence_trigger"),
        "horizon": result.get("horizon"),
        "num_answers": result.get("num_answers"),
        "num_positive": result.get("num_positive"),
        "num_negative": result.get("num_negative"),
        "num_resamples": result.get("num_resamples"),
        "resample_group": result.get("resample_group"),
        "early_horizon_baseline_auroc": _metric(early_auroc, ["baseline"]),
        "early_horizon_candidate_auroc": _metric(early_auroc, ["candidate"]),
        "early_horizon_delta_auroc": _metric(early_auroc, ["delta"]),
        "early_horizon_delta_ci_low": _metric(early_auroc, ["delta_ci", "lower"]),
        "early_horizon_delta_ci_high": _metric(early_auroc, ["delta_ci", "upper"]),
        "early_horizon_prob_delta_gt_0": _metric(early_auroc, ["prob_delta_gt_0"]),
        "early_horizon_two_sided_bootstrap_p": _metric(early_auroc, ["two_sided_bootstrap_p"]),
        "answer_top3_baseline_auroc": _metric(answer_auroc, ["baseline"]),
        "answer_top3_candidate_auroc": _metric(answer_auroc, ["candidate"]),
        "answer_top3_delta_auroc": _metric(answer_auroc, ["delta"]),
        "answer_top3_delta_ci_low": _metric(answer_auroc, ["delta_ci", "lower"]),
        "answer_top3_delta_ci_high": _metric(answer_auroc, ["delta_ci", "upper"]),
        "comparison_note": result.get("note"),
    }


def _write_json_csv(base_path: Path, rows: list[dict[str, Any]]) -> None:
    base_path.parent.mkdir(parents=True, exist_ok=True)
    base_path.with_suffix(".json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    columns = sorted({key for row in rows for key in row}) if rows else ["status"]
    with base_path.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _metric(payload: Any, path: list[str]) -> Any:
    current = payload
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


if __name__ == "__main__":
    raise SystemExit(main())
