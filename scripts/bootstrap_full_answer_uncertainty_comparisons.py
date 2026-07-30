#!/usr/bin/env python
"""Paired bootstrap for ODD-HEW detectors against full-answer uncertainty baselines.

The full-answer baselines are intentionally post-hoc: they can inspect the whole
generated answer. This script compares those strong baselines with online
detector scores on the same answer groups.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from qallmscan.analysis.online_bootstrap_compare import (
    _group_online_records,
    _group_scores,
    _resample_units,
    _score_checkpoint,
    paired_bootstrap_metric_differences,
)
from qallmscan.analysis.online_external_baselines import (
    _BASELINE_SCORERS,
    _group_records,
    _score_groups,
)
from qallmscan.pipeline.feature_store import load_feature_records


OUT_ROOT = Path("outputs/analysis/paper_tables")
BOOTSTRAP_ROOT = OUT_ROOT / "full_answer_uncertainty_bootstrap"


@dataclass(frozen=True)
class DetectorSpec:
    model: str
    dataset: str
    method: str
    method_key: str
    checkpoint: Path
    features: Path
    external_result: Path
    external_features: Path


DETECTORS: tuple[DetectorSpec, ...] = (
    DetectorSpec(
        model="llama-2-7b-hf",
        dataset="halueval",
        method="ODD-HEW-Lite",
        method_key="online_scalar_trajectory_v2_no_length",
        checkpoint=Path("outputs/checkpoints/llama-2-7b-hf/halueval_qa_online_standardized_baselines/online_scalar_trajectory_v2_no_length/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/llama-2-7b-hf/halueval_qa_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz"),
        external_result=Path("outputs/analysis/llama-2-7b-hf/halueval_standardized_baselines/full_answer_uncertainty_baselines.json"),
        external_features=Path("outputs/features/llama-2-7b-hf/halueval_qa_online/trajectory_v2/test.npz"),
    ),
    DetectorSpec(
        model="llama-2-7b-hf",
        dataset="halueval",
        method="ODD-HEW-Probe",
        method_key="online_hidden_plus_odd_hew",
        checkpoint=Path("outputs/checkpoints/llama-2-7b-hf/halueval_qa_online_mind_hidden_baselines/online_hidden_plus_odd_hew/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/llama-2-7b-hf/halueval_qa_online_hidden_replay/mind_hidden_work/selected/online_hidden_plus_odd_hew/test.npz"),
        external_result=Path("outputs/analysis/llama-2-7b-hf/halueval_standardized_baselines/full_answer_uncertainty_baselines.json"),
        external_features=Path("outputs/features/llama-2-7b-hf/halueval_qa_online/trajectory_v2/test.npz"),
    ),
    DetectorSpec(
        model="llama-2-7b-hf",
        dataset="triviaqa",
        method="ODD-HEW-Lite",
        method_key="online_scalar_trajectory_v2_no_length",
        checkpoint=Path("outputs/checkpoints/llama-2-7b-hf/triviaqa_online_standardized_baselines/online_scalar_trajectory_v2_no_length/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/llama-2-7b-hf/triviaqa_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz"),
        external_result=Path("outputs/analysis/llama-2-7b-hf/triviaqa_standardized_baselines/full_answer_uncertainty_baselines.json"),
        external_features=Path("outputs/features/llama-2-7b-hf/triviaqa_online_hidden_replay/trajectory_v2/test.npz"),
    ),
    DetectorSpec(
        model="llama-2-7b-hf",
        dataset="triviaqa",
        method="ODD-HEW-Probe",
        method_key="online_hidden_plus_odd_hew",
        checkpoint=Path("outputs/checkpoints/llama-2-7b-hf/triviaqa_online_mind_hidden_baselines/online_hidden_plus_odd_hew/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/llama-2-7b-hf/triviaqa_online_hidden_replay/mind_hidden_work/selected/online_hidden_plus_odd_hew/test.npz"),
        external_result=Path("outputs/analysis/llama-2-7b-hf/triviaqa_standardized_baselines/full_answer_uncertainty_baselines.json"),
        external_features=Path("outputs/features/llama-2-7b-hf/triviaqa_online_hidden_replay/trajectory_v2/test.npz"),
    ),
    DetectorSpec(
        model="llama-2-7b-hf",
        dataset="sciq",
        method="ODD-HEW-Lite",
        method_key="online_scalar_trajectory_v2_no_length",
        checkpoint=Path("outputs/checkpoints/llama-2-7b-hf/sciq_online_standardized_baselines/online_scalar_trajectory_v2_no_length/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/llama-2-7b-hf/sciq_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz"),
        external_result=Path("outputs/analysis/llama-2-7b-hf/sciq_standardized_baselines/full_answer_uncertainty_baselines.json"),
        external_features=Path("outputs/features/llama-2-7b-hf/sciq_online/trajectory_v2/test.npz"),
    ),
    DetectorSpec(
        model="llama-2-7b-hf",
        dataset="truthfulqa",
        method="ODD-HEW-Lite",
        method_key="online_scalar_trajectory_v2_no_length",
        checkpoint=Path("outputs/checkpoints/llama-2-7b-hf/truthfulqa_online_generation_full_standardized_baselines/online_scalar_trajectory_v2_no_length/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/llama-2-7b-hf/truthfulqa_online_generation_full_standardized/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz"),
        external_result=Path("outputs/analysis/llama-2-7b-hf/truthfulqa_online_generation_full_standardized_baselines/external_baselines.json"),
        external_features=Path("outputs/features/llama-2-7b-hf/truthfulqa_online_generation_full_standardized/compact/all/test.npz"),
    ),
    DetectorSpec(
        model="llama-2-7b-hf",
        dataset="truthfulqa",
        method="ODD-HEW-Probe",
        method_key="online_hidden_plus_odd_hew",
        checkpoint=Path("outputs/checkpoints/llama-2-7b-hf/truthfulqa_online_generation_full_standardized_baselines/online_hidden_plus_odd_hew/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/llama-2-7b-hf/truthfulqa_online_generation_full_standardized/selected_standardized_baselines/online_hidden_plus_odd_hew/test.npz"),
        external_result=Path("outputs/analysis/llama-2-7b-hf/truthfulqa_online_generation_full_standardized_baselines/external_baselines.json"),
        external_features=Path("outputs/features/llama-2-7b-hf/truthfulqa_online_generation_full_standardized/compact/all/test.npz"),
    ),
    DetectorSpec(
        model="qwen2-7b-instruct",
        dataset="halueval",
        method="ODD-HEW-Lite",
        method_key="online_scalar_trajectory_v2_no_length",
        checkpoint=Path("outputs/checkpoints/qwen2-7b-instruct/halueval_qa_online_standardized_baselines/online_scalar_trajectory_v2_no_length/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/qwen2-7b-instruct/halueval_qa_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz"),
        external_result=Path("outputs/analysis/qwen2-7b-instruct/halueval_standardized_baselines/full_answer_uncertainty_baselines.json"),
        external_features=Path("outputs/features/qwen2-7b-instruct/halueval_qa_online/trajectory_v2/test.npz"),
    ),
    DetectorSpec(
        model="qwen2-7b-instruct",
        dataset="halueval",
        method="ODD-HEW-Probe",
        method_key="online_hidden_plus_odd_hew",
        checkpoint=Path("outputs/checkpoints/qwen2-7b-instruct/halueval_qa_online_mind_hidden_baselines/online_hidden_plus_odd_hew/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/qwen2-7b-instruct/halueval_qa_online/mind_hidden_work/selected/online_hidden_plus_odd_hew/test.npz"),
        external_result=Path("outputs/analysis/qwen2-7b-instruct/halueval_standardized_baselines/full_answer_uncertainty_baselines.json"),
        external_features=Path("outputs/features/qwen2-7b-instruct/halueval_qa_online/trajectory_v2/test.npz"),
    ),
    DetectorSpec(
        model="qwen2-7b-instruct",
        dataset="triviaqa",
        method="ODD-HEW-Lite",
        method_key="online_scalar_trajectory_v2_no_length",
        checkpoint=Path("outputs/checkpoints/qwen2-7b-instruct/triviaqa_online_standardized_baselines/online_scalar_trajectory_v2_no_length/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/qwen2-7b-instruct/triviaqa_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz"),
        external_result=Path("outputs/analysis/qwen2-7b-instruct/triviaqa_standardized_baselines/full_answer_uncertainty_baselines.json"),
        external_features=Path("outputs/features/qwen2-7b-instruct/triviaqa_online/trajectory_v2/test.npz"),
    ),
    DetectorSpec(
        model="qwen2-7b-instruct",
        dataset="triviaqa",
        method="ODD-HEW-Probe",
        method_key="online_hidden_plus_odd_hew",
        checkpoint=Path("outputs/checkpoints/qwen2-7b-instruct/triviaqa_online_mind_hidden_baselines/online_hidden_plus_odd_hew/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/qwen2-7b-instruct/triviaqa_online/mind_hidden_work/selected/online_hidden_plus_odd_hew/test.npz"),
        external_result=Path("outputs/analysis/qwen2-7b-instruct/triviaqa_standardized_baselines/full_answer_uncertainty_baselines.json"),
        external_features=Path("outputs/features/qwen2-7b-instruct/triviaqa_online/trajectory_v2/test.npz"),
    ),
    DetectorSpec(
        model="mistral-7b-instruct-v0.3",
        dataset="halueval",
        method="ODD-HEW-Lite",
        method_key="online_scalar_trajectory_v2_no_length",
        checkpoint=Path("outputs/checkpoints/mistral-7b-instruct-v0.3/halueval_qa_online_standardized_baselines/online_scalar_trajectory_v2_no_length/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/mistral-7b-instruct-v0.3/halueval_qa_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz"),
        external_result=Path("outputs/analysis/mistral-7b-instruct-v0.3/halueval_standardized_baselines/full_answer_uncertainty_baselines.json"),
        external_features=Path("outputs/features/mistral-7b-instruct-v0.3/halueval_qa_online/trajectory_v2/test.npz"),
    ),
    DetectorSpec(
        model="mistral-7b-instruct-v0.3",
        dataset="halueval",
        method="ODD-HEW-Probe",
        method_key="online_hidden_plus_odd_hew",
        checkpoint=Path("outputs/checkpoints/mistral-7b-instruct-v0.3/halueval_qa_online_mind_hidden_baselines/online_hidden_plus_odd_hew/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/mistral-7b-instruct-v0.3/halueval_qa_online/mind_hidden_work/selected/online_hidden_plus_odd_hew/test.npz"),
        external_result=Path("outputs/analysis/mistral-7b-instruct-v0.3/halueval_standardized_baselines/full_answer_uncertainty_baselines.json"),
        external_features=Path("outputs/features/mistral-7b-instruct-v0.3/halueval_qa_online/trajectory_v2/test.npz"),
    ),
    DetectorSpec(
        model="mistral-7b-instruct-v0.3",
        dataset="triviaqa",
        method="ODD-HEW-Lite",
        method_key="online_scalar_trajectory_v2_no_length",
        checkpoint=Path("outputs/checkpoints/mistral-7b-instruct-v0.3/triviaqa_online_standardized_baselines/online_scalar_trajectory_v2_no_length/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/mistral-7b-instruct-v0.3/triviaqa_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz"),
        external_result=Path("outputs/analysis/mistral-7b-instruct-v0.3/triviaqa_standardized_baselines/full_answer_uncertainty_baselines.json"),
        external_features=Path("outputs/features/mistral-7b-instruct-v0.3/triviaqa_online/trajectory_v2/test.npz"),
    ),
    DetectorSpec(
        model="mistral-7b-instruct-v0.3",
        dataset="triviaqa",
        method="ODD-HEW-Probe",
        method_key="online_hidden_plus_odd_hew",
        checkpoint=Path("outputs/checkpoints/mistral-7b-instruct-v0.3/triviaqa_online_mind_hidden_baselines/online_hidden_plus_odd_hew/horizon_logreg_standardized.pt"),
        features=Path("outputs/features/mistral-7b-instruct-v0.3/triviaqa_online/mind_hidden_work/selected/online_hidden_plus_odd_hew/test.npz"),
        external_result=Path("outputs/analysis/mistral-7b-instruct-v0.3/triviaqa_standardized_baselines/full_answer_uncertainty_baselines.json"),
        external_features=Path("outputs/features/mistral-7b-instruct-v0.3/triviaqa_online/trajectory_v2/test.npz"),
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
    return parser


def main() -> int:
    args = build_parser().parse_args()
    out_root = Path(args.out_root)
    bootstrap_root = out_root / "full_answer_uncertainty_bootstrap"
    bootstrap_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for spec in DETECTORS:
        if args.models and spec.model not in set(args.models):
            continue
        if args.datasets and spec.dataset not in set(args.datasets):
            continue
        row = _run_one(
            spec=spec,
            bootstrap_root=bootstrap_root,
            requested_device=args.device,
            num_resamples=args.num_resamples,
            confidence=args.confidence,
            seed=args.seed,
            force=args.force,
        )
        rows.append(_summary_row(row))
        if row.get("status") == "available":
            print(
                f"{row['model']}/{row['dataset']}/{row['method']}: "
                f"{row['candidate_aggregator']} vs {row['external_baseline']} "
                f"delta={_metric(row, ['comparison', 'metrics', 'auroc', 'delta'])}"
            )
        else:
            print(
                f"{row['model']}/{row['dataset']}/{row['method']}: "
                f"status={row.get('status')} missing={row.get('missing')}"
            )
    _write_json_csv(out_root / "full_answer_uncertainty_bootstrap_deltas", rows)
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
) -> dict[str, Any]:
    out_path = bootstrap_root / f"{spec.model}__{spec.dataset}__{spec.method_key}.json"
    if out_path.exists() and not force:
        return json.loads(out_path.read_text(encoding="utf-8"))
    missing = [str(path) for path in [spec.checkpoint, spec.features, spec.external_result, spec.external_features] if not path.exists()]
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

    external_baseline = _best_complete_answer_baseline(spec.external_result)
    if external_baseline is None:
        result = {
            "model": spec.model,
            "dataset": spec.dataset,
            "method": spec.method,
            "method_key": spec.method_key,
            "status": "missing_external_baseline",
            "external_result": str(spec.external_result),
        }
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result

    detector_records = load_feature_records(spec.features)
    detector_scores = _score_checkpoint(
        checkpoint_path=spec.checkpoint,
        records=detector_records,
        requested_device=requested_device,
    )
    detector_groups = _group_online_records(detector_records, detector_scores)

    external_records = load_feature_records(spec.external_features)
    external_groups = _group_records(external_records)
    group_ids = sorted(detector_groups)
    if group_ids != sorted(external_groups):
        detector_only = sorted(set(group_ids) - set(external_groups))[:10]
        external_only = sorted(set(external_groups) - set(group_ids))[:10]
        raise ValueError(
            f"Detector and external answer groups do not match for {spec.model}/{spec.dataset}/{spec.method_key}; "
            f"detector_only={detector_only}, external_only={external_only}"
        )
    labels = np.asarray([int(detector_groups[group_id]["label"]) for group_id in group_ids], dtype=np.int64)
    for group_id in group_ids:
        if int(external_groups[group_id]["label"]) != int(detector_groups[group_id]["label"]):
            raise ValueError(f"Mismatched label for answer group {group_id}")

    baseline_scorer = _BASELINE_SCORERS[external_baseline]
    baseline_scores = _score_groups(group_ids, external_groups, baseline_scorer.func, 1.0)
    candidate_scores = _group_scores(group_ids, detector_groups, reducer=_top3_mean)
    resample_units = _question_resample_units(group_ids, detector_groups)
    comparison = paired_bootstrap_metric_differences(
        labels=labels,
        baseline_scores=baseline_scores,
        candidate_scores=candidate_scores,
        num_resamples=num_resamples,
        confidence=confidence,
        seed=seed,
        resample_units=resample_units,
    )

    early25_scores = _group_scores(group_ids, detector_groups, reducer=_top3_mean, max_prefix_fraction=0.25)
    early25_comparison = paired_bootstrap_metric_differences(
        labels=labels,
        baseline_scores=baseline_scores,
        candidate_scores=early25_scores,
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
        "detector_features": str(spec.features),
        "external_result": str(spec.external_result),
        "external_features": str(spec.external_features),
        "external_baseline": external_baseline,
        "external_description": baseline_scorer.description,
        "candidate_aggregator": "answer_top3_mean",
        "num_answers": int(labels.size),
        "num_positive": int((labels == 1).sum()),
        "num_negative": int((labels == 0).sum()),
        "num_resamples": int(num_resamples),
        "confidence": float(confidence),
        "seed": int(seed),
        "resample_group": "question",
        "num_resample_units": len(resample_units),
        "comparison": comparison,
        "early25_candidate_vs_complete_answer": early25_comparison,
        "note": "Candidate is an online detector score; external baseline is a post-hoc complete-answer uncertainty score.",
    }
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _best_complete_answer_baseline(path: Path) -> str | None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    best_name = None
    best_auroc = None
    for name, baseline in dict(payload.get("baselines", {})).items():
        if not str(name).startswith("complete_answer_") or baseline.get("status") != "ok":
            continue
        auroc = _metric(baseline, ["answer_level", "1.00", "auroc"])
        if auroc is None:
            continue
        value = float(auroc)
        if best_auroc is None or value > best_auroc:
            best_name = str(name)
            best_auroc = value
    return best_name


def _question_resample_units(group_ids: list[str], groups: dict[str, dict[str, Any]]) -> list[np.ndarray]:
    return _resample_units(group_ids, groups, resample_group="question")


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
    auroc = _metric(result, ["comparison", "metrics", "auroc"])
    early_auroc = _metric(result, ["early25_candidate_vs_complete_answer", "metrics", "auroc"])
    return {
        "model": result.get("model"),
        "dataset": result.get("dataset"),
        "method": result.get("method"),
        "method_key": result.get("method_key"),
        "status": result.get("status"),
        "external_baseline": result.get("external_baseline"),
        "num_answers": result.get("num_answers"),
        "num_positive": result.get("num_positive"),
        "num_negative": result.get("num_negative"),
        "num_resamples": result.get("num_resamples"),
        "resample_group": result.get("resample_group"),
        "answer_top3_baseline_auroc": _metric(auroc, ["baseline"]),
        "answer_top3_candidate_auroc": _metric(auroc, ["candidate"]),
        "answer_top3_delta_auroc": _metric(auroc, ["delta"]),
        "answer_top3_delta_ci_low": _metric(auroc, ["delta_ci", "lower"]),
        "answer_top3_delta_ci_high": _metric(auroc, ["delta_ci", "upper"]),
        "answer_top3_prob_delta_gt_0": _metric(auroc, ["prob_delta_gt_0"]),
        "answer_top3_two_sided_bootstrap_p": _metric(auroc, ["two_sided_bootstrap_p"]),
        "early25_top3_candidate_auroc": _metric(early_auroc, ["candidate"]),
        "early25_vs_complete_answer_delta_auroc": _metric(early_auroc, ["delta"]),
        "early25_vs_complete_answer_delta_ci_low": _metric(early_auroc, ["delta_ci", "lower"]),
        "early25_vs_complete_answer_delta_ci_high": _metric(early_auroc, ["delta_ci", "upper"]),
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
