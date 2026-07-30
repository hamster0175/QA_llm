#!/usr/bin/env python3
"""Late/gated fusion experiment for Qwen2-TriviaQA online detectors.

This script reuses existing detector checkpoints and feature caches. It does not
generate answers and does not call the API judge.
"""

from __future__ import annotations

import json
import math
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from qallmscan.evaluation.metrics import compute_binary_metrics_from_scores
from qallmscan.pipeline.evaluate_detector import _build_checkpoint_detector, _predict_scores
from qallmscan.pipeline.feature_store import load_feature_records, select_feature_groups
from qallmscan.pipeline.train_detector import _records_to_tensors, _require_torch
from qallmscan.pipeline.train_horizon_detector import (
    _horizon_answer_loss,
    group_online_answer_records,
)
from qallmscan.analysis.online_generation_analysis import (
    _AGGREGATORS,
    _EARLY_AGGREGATORS,
    _fixed_fpr_alert_metrics,
    _group_online_records,
    _label_counts,
    _metrics_for_groups,
    _score_diagnostics,
)
from qallmscan.analysis.online_bootstrap_compare import (
    _group_scores,
    _resample_units,
    paired_bootstrap_metric_differences,
)
from qallmscan.analysis.online_external_baselines import (
    _BASELINE_SCORERS,
    _group_records,
    _score_groups,
)


@dataclass(frozen=True)
class BaseDetector:
    name: str
    checkpoint: Path
    selection: Path


def main() -> int:
    args = _parse_args()
    torch = _require_torch()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_root = Path(args.out_root)
    analysis_root = Path(args.analysis_root)
    out_root.mkdir(parents=True, exist_ok=True)
    analysis_root.mkdir(parents=True, exist_ok=True)
    train_features = Path(args.train_features)
    dev_features = Path(args.dev_features)
    test_features = Path(args.test_features)
    base_detectors = _build_base_detectors(
        standard_checkpoint_root=Path(args.standard_checkpoint_root),
        hidden_checkpoint_root=Path(args.hidden_checkpoint_root),
    )

    split_scores: dict[str, dict[str, np.ndarray]] = {}
    split_records: dict[str, list[dict[str, Any]]] = {}
    for split, feature_path in [("train", train_features), ("dev", dev_features), ("test", test_features)]:
        records = load_feature_records(feature_path)
        split_records[split] = records
        split_scores[split] = {}
        for detector in base_detectors:
            split_scores[split][detector.name] = _score_base_detector(detector, records, device=device, torch=torch)

    meta_names = [detector.name for detector in base_detectors]
    train_x = _meta_matrix(split_scores["train"], meta_names)
    dev_x = _meta_matrix(split_scores["dev"], meta_names)
    test_x = _meta_matrix(split_scores["test"], meta_names)
    train_labels = np.asarray([int(record["label"]) for record in split_records["train"]], dtype=np.float32)

    scaler = _fit_scaler(train_x)
    train_x_scaled = _apply_scaler(train_x, scaler)
    dev_x_scaled = _apply_scaler(dev_x, scaler)
    test_x_scaled = _apply_scaler(test_x, scaler)

    variants = {
        "late_fusion_logistic": LateFusionLogistic(input_dim=train_x_scaled.shape[1]),
        "gated_fusion": GatedFusion(input_dim=train_x_scaled.shape[1]),
    }
    summaries = []
    for name, model in variants.items():
        model = model.to(device)
        _train_fusion_model(
            model=model,
            torch=torch,
            device=device,
            train_x=train_x_scaled,
            train_labels=train_labels,
            epochs=1200,
            lr=0.02 if name == "late_fusion_logistic" else 0.01,
            l2=1e-3,
        )
        test_scores = _predict_fusion(model, torch=torch, device=device, x=test_x_scaled)
        result = _evaluate_fusion(
            model=model,
            torch=torch,
            device=device,
            meta_names=meta_names,
            scaler=scaler,
            features=test_x_scaled,
            records=split_records["test"],
            calibration_features=dev_x_scaled,
            calibration_records=split_records["dev"],
            out_path=out_root / name / "answer_level.json",
            precomputed_scores=test_scores,
        )
        bootstrap = _bootstrap_against_full_answer(
            method=name,
            records=split_records["test"],
            candidate_scores=test_scores,
            full_answer_baselines_path=Path(args.full_answer_baselines),
            full_answer_features_path=Path(args.full_answer_features),
            out_path=analysis_root / f"bootstrap_{name}_vs_full_answer_uncertainty.json",
        )
        summaries.append(_summary_row(name, result))
        summaries[-1]["full_answer_baseline"] = bootstrap.get("external_baseline")
        summaries[-1]["delta_vs_full_answer_top3_auroc"] = _metric(bootstrap, ["comparison", "metrics", "auroc", "delta"])
        summaries[-1]["delta_vs_full_answer_top3_ci_low"] = _metric(bootstrap, ["comparison", "metrics", "auroc", "delta_ci", "lower"])
        summaries[-1]["delta_vs_full_answer_top3_ci_high"] = _metric(bootstrap, ["comparison", "metrics", "auroc", "delta_ci", "upper"])
        summaries[-1]["delta_vs_full_answer_early25_auroc"] = _metric(
            bootstrap, ["early25_candidate_vs_complete_answer", "metrics", "auroc", "delta"]
        )
        checkpoint = {
            "fusion_type": name,
            "base_detectors": [detector.__dict__ for detector in base_detectors],
            "meta_feature_names": meta_names + [f"logit_{name}" for name in meta_names],
            "scaler": scaler,
            "model_state_dict": model.state_dict(),
        }
        (out_root / name).mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, out_root / name / "fusion_checkpoint.pt")

    _write_summary(summaries, analysis_root=analysis_root)
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-slug", default="qwen2-7b-instruct")
    parser.add_argument("--dataset-slug", default="triviaqa_online")
    parser.add_argument("--feature-root", default=None)
    parser.add_argument("--train-features", default=None)
    parser.add_argument("--dev-features", default=None)
    parser.add_argument("--test-features", default=None)
    parser.add_argument("--standard-checkpoint-root", default=None)
    parser.add_argument("--hidden-checkpoint-root", default=None)
    parser.add_argument("--out-root", default=None)
    parser.add_argument("--analysis-root", default=None)
    parser.add_argument("--full-answer-baselines", default=None)
    parser.add_argument("--full-answer-features", default=None)
    args = parser.parse_args()
    feature_root = Path(args.feature_root or f"outputs/features/{args.model_slug}/{args.dataset_slug}")
    args.train_features = args.train_features or str(feature_root / "compact/train.npz")
    args.dev_features = args.dev_features or str(feature_root / "compact/dev.npz")
    args.test_features = args.test_features or str(feature_root / "compact/test.npz")
    args.standard_checkpoint_root = args.standard_checkpoint_root or (
        f"outputs/checkpoints/{args.model_slug}/{args.dataset_slug}_standardized_baselines"
    )
    args.hidden_checkpoint_root = args.hidden_checkpoint_root or (
        f"outputs/checkpoints/{args.model_slug}/{args.dataset_slug}_mind_hidden_baselines"
    )
    args.out_root = args.out_root or f"outputs/results/{args.model_slug}/{args.dataset_slug}_late_fusion"
    args.analysis_root = args.analysis_root or f"outputs/analysis/{args.model_slug}/{args.dataset_slug}_late_fusion"
    dataset_short = args.dataset_slug.replace("_online", "").replace("_qa", "")
    args.full_answer_baselines = args.full_answer_baselines or (
        f"outputs/analysis/{args.model_slug}/{dataset_short}_standardized_baselines/full_answer_uncertainty_baselines.json"
    )
    args.full_answer_features = args.full_answer_features or str(feature_root / "trajectory_v2/test.npz")
    return args


def _build_base_detectors(*, standard_checkpoint_root: Path, hidden_checkpoint_root: Path) -> list[BaseDetector]:
    return [
        BaseDetector(
            "scalar_only",
            standard_checkpoint_root / "online_scalar_only/horizon_logreg_standardized.pt",
            Path("configs/feature_training/online_scalar_only.json"),
        ),
        BaseDetector(
            "trajectory_only",
            standard_checkpoint_root / "online_trajectory_v2_only/horizon_logreg_standardized.pt",
            Path("configs/feature_training/online_trajectory_v2_only.json"),
        ),
        BaseDetector(
            "lite_no_length",
            standard_checkpoint_root / "online_scalar_trajectory_v2_no_length/horizon_logreg_standardized.pt",
            Path("configs/feature_training/online_scalar_trajectory_v2_no_length.json"),
        ),
        BaseDetector(
            "hidden_only",
            hidden_checkpoint_root / "online_hidden_only/horizon_logreg_standardized.pt",
            Path("configs/feature_training/online_hidden_only.json"),
        ),
        BaseDetector(
            "hidden_plus_scalar",
            hidden_checkpoint_root / "online_hidden_plus_scalar/horizon_logreg_standardized.pt",
            Path("configs/feature_training/online_hidden_plus_scalar.json"),
        ),
    ]


class LateFusionLogistic:
    """A single logistic layer over base-detector probabilities and logits."""

    def __init__(self, input_dim: int):
        torch = _require_torch()
        self.module = torch.nn.Linear(input_dim, 1)

    def to(self, device: str) -> "LateFusionLogistic":
        self.module.to(device)
        return self

    def parameters(self) -> Any:
        return self.module.parameters()

    def state_dict(self) -> Any:
        return self.module.state_dict()

    def __call__(self, x: Any) -> Any:
        return self.module(x).reshape(-1)


class GatedFusion:
    """Input-dependent softmax gate over base detector logits."""

    def __init__(self, input_dim: int):
        torch = _require_torch()
        if input_dim % 2 != 0:
            raise ValueError("Expected probability and logit features for every base detector")
        self.num_bases = input_dim // 2
        self.gate = torch.nn.Sequential(
            torch.nn.Linear(input_dim, max(8, input_dim)),
            torch.nn.Tanh(),
            torch.nn.Linear(max(8, input_dim), self.num_bases),
        )
        self.bias = torch.nn.Parameter(torch.zeros(()))

    def to(self, device: str) -> "GatedFusion":
        self.gate.to(device)
        self.bias.data = self.bias.data.to(device)
        return self

    def parameters(self) -> Any:
        return list(self.gate.parameters()) + [self.bias]

    def state_dict(self) -> Any:
        return {"gate": self.gate.state_dict(), "bias": self.bias.detach().cpu()}

    def __call__(self, x: Any) -> Any:
        torch = _require_torch()
        base_logits = x[:, self.num_bases :]
        weights = torch.softmax(self.gate(x), dim=1)
        return (weights * base_logits).sum(dim=1) + self.bias


def _score_base_detector(detector: BaseDetector, compact_records: list[dict[str, Any]], *, device: str, torch: Any) -> np.ndarray:
    if not detector.checkpoint.exists():
        raise FileNotFoundError(detector.checkpoint)
    selection_payload = json.loads(detector.selection.read_text(encoding="utf-8"))
    selected = select_feature_groups(compact_records, selection_payload["feature_selection"])
    checkpoint = torch.load(detector.checkpoint, map_location=device)
    feature_names = selected[0]["feature_names"]
    if feature_names != checkpoint["feature_names"]:
        raise ValueError(f"Feature names mismatch for {detector.name}")
    model = _build_checkpoint_detector(
        detector_type=str(checkpoint.get("detector_type", "logistic_regression")),
        input_dim=len(feature_names),
        checkpoint=checkpoint,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    tensors = _records_to_tensors(selected, device=device, torch=torch, feature_scaler=checkpoint.get("feature_scaler"))
    return np.asarray(_predict_scores(model=model, features=tensors["features"], torch=torch), dtype=np.float64).reshape(-1)


def _meta_matrix(scores_by_name: dict[str, np.ndarray], names: list[str]) -> np.ndarray:
    probs = np.stack([np.asarray(scores_by_name[name], dtype=np.float64).reshape(-1) for name in names], axis=1)
    logits = _logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
    return np.concatenate([probs, logits], axis=1)


def _fit_scaler(x: np.ndarray) -> dict[str, list[float]]:
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-8] = 1.0
    return {"mean": mean.tolist(), "std": std.tolist()}


def _apply_scaler(x: np.ndarray, scaler: dict[str, list[float]]) -> np.ndarray:
    return (x - np.asarray(scaler["mean"], dtype=np.float64)) / np.asarray(scaler["std"], dtype=np.float64)


def _logit(x: np.ndarray) -> np.ndarray:
    return np.log(x / (1.0 - x))


def _train_fusion_model(
    *,
    model: Any,
    torch: Any,
    device: str,
    train_x: np.ndarray,
    train_labels: np.ndarray,
    epochs: int,
    lr: float,
    l2: float,
) -> None:
    x = torch.tensor(train_x, dtype=torch.float32, device=device)
    labels = torch.tensor(train_labels, dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=l2)
    positives = float(labels.sum().detach().cpu().item())
    negatives = float(labels.numel() - positives)
    pos_weight = torch.tensor([negatives / max(positives, 1.0)], dtype=torch.float32, device=device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    for _ in range(int(epochs)):
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()


def _evaluate_fusion(
    *,
    model: Any,
    torch: Any,
    device: str,
    meta_names: list[str],
    scaler: dict[str, list[float]],
    features: np.ndarray,
    records: list[dict[str, Any]],
    calibration_features: np.ndarray,
    calibration_records: list[dict[str, Any]],
    out_path: Path,
    precomputed_scores: np.ndarray | None = None,
) -> dict[str, Any]:
    scores = precomputed_scores if precomputed_scores is not None else _predict_fusion(model, torch=torch, device=device, x=features)
    calibration_scores = _predict_fusion(model, torch=torch, device=device, x=calibration_features)
    groups = _group_online_records(records, scores)
    calibration_groups = _group_online_records(calibration_records, calibration_scores)
    horizons = [0.25, 0.5, 0.75, 1.0]
    answer_level = {name: _metrics_for_groups(groups, reducer) for name, reducer in _AGGREGATORS.items()}
    early_warning = {
        f"{horizon:.2f}": {
            name: _metrics_for_groups(groups, reducer, max_prefix_fraction=horizon)
            for name, reducer in _EARLY_AGGREGATORS.items()
        }
        for horizon in horizons
    }
    fixed_fpr_alerts = {
        f"{horizon:.2f}": {
            f"{target_fpr:.2f}": _fixed_fpr_alert_metrics(
                groups,
                target_fpr=target_fpr,
                max_prefix_fraction=horizon,
                calibration_groups=calibration_groups,
            )
            for target_fpr in [0.05, 0.1, 0.2]
        }
        for horizon in horizons
    }
    result = {
        "fusion": {
            "base_detectors": meta_names,
            "meta_features": meta_names + [f"logit_{name}" for name in meta_names],
            "scaler": scaler,
        },
        "num_step_rows": len(records),
        "num_answers": len(groups),
        "feature_dim": len(meta_names) * 2,
        "step_label_counts": _label_counts([int(record["label"]) for record in records]),
        "answer_label_counts": _label_counts([group["label"] for group in groups.values()]),
        "score_diagnostics": _score_diagnostics(scores=scores, labels=[int(record["label"]) for record in records]),
        "answer_level": answer_level,
        "early_warning": early_warning,
        "fixed_fpr_alerts": fixed_fpr_alerts,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _bootstrap_against_full_answer(
    *,
    method: str,
    records: list[dict[str, Any]],
    candidate_scores: np.ndarray,
    full_answer_baselines_path: Path,
    full_answer_features_path: Path,
    out_path: Path,
) -> dict[str, Any]:
    external_baseline = _best_complete_answer_baseline(full_answer_baselines_path)
    if external_baseline is None:
        result = {"method": method, "status": "missing_external_baseline", "external_result": str(full_answer_baselines_path)}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result
    candidate_groups = _group_online_records(records, candidate_scores)
    external_records = load_feature_records(full_answer_features_path)
    external_groups = _group_records(external_records)
    group_ids = sorted(candidate_groups)
    if group_ids != sorted(external_groups):
        raise ValueError("Fusion and full-answer baseline groups do not match")
    labels = np.asarray([int(candidate_groups[group_id]["label"]) for group_id in group_ids], dtype=np.int64)
    for group_id in group_ids:
        if int(candidate_groups[group_id]["label"]) != int(external_groups[group_id]["label"]):
            raise ValueError(f"Mismatched label for answer group {group_id}")
    baseline_scorer = _BASELINE_SCORERS[external_baseline]
    baseline_scores = _score_groups(group_ids, external_groups, baseline_scorer.func, 1.0)
    candidate_answer_scores = _group_scores(group_ids, candidate_groups, reducer=_top3_mean)
    candidate_early25_scores = _group_scores(group_ids, candidate_groups, reducer=_top3_mean, max_prefix_fraction=0.25)
    units = _resample_units(group_ids, candidate_groups, resample_group="question")
    comparison = paired_bootstrap_metric_differences(
        labels=labels,
        baseline_scores=baseline_scores,
        candidate_scores=candidate_answer_scores,
        num_resamples=2000,
        confidence=0.95,
        seed=42,
        resample_units=units,
    )
    early25_comparison = paired_bootstrap_metric_differences(
        labels=labels,
        baseline_scores=baseline_scores,
        candidate_scores=candidate_early25_scores,
        num_resamples=2000,
        confidence=0.95,
        seed=42,
        resample_units=units,
    )
    result = {
        "method": method,
        "status": "available",
        "external_baseline": external_baseline,
        "external_description": baseline_scorer.description,
        "num_answers": int(labels.size),
        "num_positive": int((labels == 1).sum()),
        "num_negative": int((labels == 0).sum()),
        "num_resamples": 2000,
        "resample_group": "question",
        "comparison": comparison,
        "early25_candidate_vs_complete_answer": early25_comparison,
        "note": "Candidate is late/gated online fusion; external baseline is post-hoc complete-answer uncertainty.",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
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


def _top3_mean(steps: list[dict[str, float]]) -> float:
    scores = sorted((float(step["score"]) for step in steps), reverse=True)
    return float(np.mean(scores[: min(3, len(scores))]))


def _predict_fusion(model: Any, *, torch: Any, device: str, x: np.ndarray) -> np.ndarray:
    model.module.eval() if hasattr(model, "module") else model.gate.eval()
    with torch.no_grad():
        tensor = torch.tensor(x, dtype=torch.float32, device=device)
        scores = torch.sigmoid(model(tensor)).detach().cpu().numpy()
    return np.asarray(scores, dtype=np.float64).reshape(-1)


def _summary_row(name: str, result: dict[str, Any]) -> dict[str, Any]:
    alert = result["fixed_fpr_alerts"]["0.25"]["0.10"]
    return {
        "method": name,
        "num_answers": result["num_answers"],
        "answer_top3_auroc": result["answer_level"]["top3_mean"]["auroc"],
        "answer_top3_auprc": result["answer_level"]["top3_mean"]["auprc"],
        "early25_top3_auroc": result["early_warning"]["0.25"]["top3_mean"]["auroc"],
        "early50_top3_auroc": result["early_warning"]["0.50"]["top3_mean"]["auroc"],
        "early75_top3_auroc": result["early_warning"]["0.75"]["top3_mean"]["auroc"],
        "alert25_fpr10_recall": alert["alert_recall"],
        "alert25_fpr10_precision": alert["alert_precision"],
        "alert25_fpr10_empirical_fpr": alert["empirical_fpr"],
        "alert25_fpr10_avg_prefix": alert["avg_alert_prefix_fraction"],
    }


def _metric(payload: Any, path: list[str]) -> Any:
    current = payload
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def _write_summary(rows: list[dict[str, Any]], *, analysis_root: Path) -> None:
    analysis_root.mkdir(parents=True, exist_ok=True)
    (analysis_root / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    if not rows:
        return
    header = list(rows[0].keys())
    lines = [",".join(header)]
    for row in rows:
        lines.append(",".join(str(row.get(key, "")) for key in header))
    (analysis_root / "summary.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((analysis_root / "summary.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    raise SystemExit(main())
