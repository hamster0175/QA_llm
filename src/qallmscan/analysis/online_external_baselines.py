"""Training-free online/full-answer baselines for ODD-HEW diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from qallmscan.evaluation.metrics import compute_binary_metrics_from_scores
from qallmscan.pipeline.feature_store import load_feature_records
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.online_external_baselines",
        description="Evaluate training-free full-answer logprob/entropy/self-consistency baselines.",
    )
    parser.add_argument("--features", required=True, help="Online feature file with scalar features.")
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--generations",
        default=None,
        help="Optional judged generation JSONL used for answer-text self-consistency diagnostics.",
    )
    parser.add_argument("--horizons", nargs="*", type=float, default=[0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)
    result = run_online_external_baselines(
        features_path=Path(args.features),
        out_path=Path(args.out),
        generations_path=Path(args.generations) if args.generations else None,
        horizons=args.horizons,
    )
    best = max(
        (
            (name, metrics["answer_level"]["1.00"]["auroc"])
            for name, metrics in result["baselines"].items()
            if metrics["answer_level"]["1.00"]["auroc"] is not None
        ),
        key=lambda item: item[1],
    )
    LOGGER.info("External baselines complete: best=%s AUROC=%.4f", best[0], best[1])
    return 0


def run_online_external_baselines(
    *,
    features_path: Path,
    out_path: Path,
    generations_path: Path | None = None,
    horizons: list[float] | None = None,
) -> dict[str, Any]:
    records = load_feature_records(features_path)
    groups = _group_records(records)
    group_ids = sorted(groups)
    labels = np.asarray([groups[group_id]["label"] for group_id in group_ids], dtype=np.int64)
    if len(np.unique(labels)) < 2:
        raise ValueError("External baselines require both answer labels")
    feature_names = list(records[0]["feature_names"])
    horizons = [float(value) for value in (horizons or [0.25, 0.5, 0.75, 1.0])]

    baselines: dict[str, dict[str, Any]] = {}
    for name, scorer in _BASELINE_SCORERS.items():
        if not _has_required_features(feature_names, scorer.required_features):
            baselines[name] = {
                "status": "missing_features",
                "required_features": sorted(scorer.required_features),
                "answer_level": {},
            }
            continue
        baselines[name] = {
            "status": "ok",
            "description": scorer.description,
            "answer_level": {
                f"{horizon:.2f}": _metrics_dict(labels, _score_groups(group_ids, groups, scorer.func, horizon))
                for horizon in horizons
            },
        }

    if generations_path is not None:
        baselines["answer_text_self_consistency"] = _self_consistency_baseline(
            group_ids=group_ids,
            groups=groups,
            labels=labels,
            generations_path=generations_path,
        )

    result = {
        "features": str(features_path),
        "generations": str(generations_path) if generations_path else None,
        "num_answers": int(labels.size),
        "num_positive": int((labels == 1).sum()),
        "num_negative": int((labels == 0).sum()),
        "horizons": [float(value) for value in horizons],
        "note": "Training-free baselines. Higher scores mean higher predicted final-error risk.",
        "baselines": baselines,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


class _Scorer:
    def __init__(self, description: str, required_features: set[str], func: Callable[[dict[str, float]], float]) -> None:
        self.description = description
        self.required_features = required_features
        self.func = func


def _feature(name: str) -> Callable[[dict[str, float]], float]:
    return lambda row: float(row[name])


def _negative_feature(name: str) -> Callable[[dict[str, float]], float]:
    return lambda row: -float(row[name])


def _cumulative_nll(row: dict[str, float]) -> float:
    return float(row["online.mean_token_nll"]) * max(1.0, float(row["online.generated_token_count"]))


_BASELINE_SCORERS: dict[str, _Scorer] = {
    "complete_answer_mean_nll": _Scorer(
        "Mean token negative log-likelihood over the generated prefix/answer.",
        {"online.mean_token_nll"},
        _feature("online.mean_token_nll"),
    ),
    "complete_answer_cumulative_nll": _Scorer(
        "Approximate complete-answer negative log-likelihood: mean NLL multiplied by generated token count.",
        {"online.mean_token_nll", "online.generated_token_count"},
        _cumulative_nll,
    ),
    "complete_answer_max_nll": _Scorer(
        "Maximum token negative log-likelihood observed in the generated prefix/answer.",
        {"online.max_token_nll"},
        _feature("online.max_token_nll"),
    ),
    "complete_answer_mean_entropy": _Scorer(
        "Mean next-token entropy over the generated prefix/answer.",
        {"online.mean_token_entropy"},
        _feature("online.mean_token_entropy"),
    ),
    "complete_answer_max_entropy": _Scorer(
        "Maximum next-token entropy observed in the generated prefix/answer.",
        {"online.max_token_entropy"},
        _feature("online.max_token_entropy"),
    ),
    "complete_answer_min_token_prob": _Scorer(
        "Risk from the least probable generated token; lower probability means higher risk.",
        {"online.min_token_prob"},
        _negative_feature("online.min_token_prob"),
    ),
    "complete_answer_mean_margin": _Scorer(
        "Risk from average top1-top2 probability margin; lower margin means higher risk.",
        {"online.mean_top1_top2_margin"},
        _negative_feature("online.mean_top1_top2_margin"),
    ),
    "complete_answer_min_margin": _Scorer(
        "Risk from minimum top1-top2 probability margin; lower margin means higher risk.",
        {"online.min_top1_top2_margin"},
        _negative_feature("online.min_top1_top2_margin"),
    ),
}


def _has_required_features(feature_names: list[str], required: set[str]) -> bool:
    available = set(feature_names)
    return required.issubset(available)


def _group_records(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    if not records:
        raise ValueError("Feature file is empty")
    grouped: dict[str, dict[str, Any]] = {}
    for record in records:
        online = dict(record.get("diagnostics", {}).get("online_generation", {}))
        source_id = str(online.get("source_sample_id") or record.get("pair_id") or record["id"])
        question_id = str(online.get("source_question_id") or online.get("source_pair_id") or record.get("pair_id") or source_id)
        feature_names = [str(name) for name in record["feature_names"]]
        row = {name: float(value) for name, value in zip(feature_names, record["feature_vector"])}
        group = grouped.setdefault(
            source_id,
            {"label": int(record["label"]), "question_id": question_id, "steps": []},
        )
        if int(record["label"]) != int(group["label"]):
            raise ValueError(f"Inconsistent labels inside answer group: {source_id}")
        group["steps"].append(
            {
                "step_index": int(online.get("step_index", len(group["steps"]) + 1)),
                "prefix_fraction": float(online.get("scalars", {}).get("prefix_fraction", 1.0)),
                "features": row,
            }
        )
    for group in grouped.values():
        group["steps"].sort(key=lambda step: (step["step_index"], step["prefix_fraction"]))
    return grouped


def _bounded_steps(steps: list[dict[str, Any]], horizon: float) -> list[dict[str, Any]]:
    bounded = [step for step in steps if float(step["prefix_fraction"]) <= horizon + 1e-12]
    return bounded if bounded else [steps[0]]


def _score_groups(
    group_ids: list[str],
    groups: dict[str, dict[str, Any]],
    scorer: Callable[[dict[str, float]], float],
    horizon: float,
) -> np.ndarray:
    scores: list[float] = []
    for group_id in group_ids:
        steps = _bounded_steps(groups[group_id]["steps"], horizon)
        scores.append(float(scorer(steps[-1]["features"])))
    return np.asarray(scores, dtype=np.float64)


def _metrics_dict(labels: np.ndarray, scores: np.ndarray) -> dict[str, float | None]:
    if len(np.unique(scores)) < 2:
        return {
            "auroc": None,
            "auprc": None,
            "accuracy": None,
            "f1": None,
            "precision": None,
            "recall": None,
            "constant_score": float(scores[0]) if scores.size else None,
        }
    metrics = compute_binary_metrics_from_scores(labels, scores)
    return {
        "auroc": float(metrics.auroc),
        "auprc": float(metrics.auprc),
        "accuracy": float(metrics.accuracy),
        "f1": float(metrics.f1),
        "precision": float(metrics.precision),
        "recall": float(metrics.recall),
    }


def _self_consistency_baseline(
    *,
    group_ids: list[str],
    groups: dict[str, dict[str, Any]],
    labels: np.ndarray,
    generations_path: Path,
) -> dict[str, Any]:
    answer_by_id: dict[str, str] = {}
    question_by_id: dict[str, str] = {}
    with generations_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            source_id = str(payload.get("source_sample_id") or payload.get("id"))
            meta = dict(payload.get("source_meta") or {})
            question_id = str(meta.get("source_question_id") or payload.get("source_pair_id") or source_id)
            answer_by_id[source_id] = _normalize_answer_text(str(payload.get("generated_answer") or ""))
            question_by_id[source_id] = question_id
    by_question: dict[str, list[str]] = {}
    for group_id in group_ids:
        question_id = question_by_id.get(group_id, str(groups[group_id]["question_id"]))
        by_question.setdefault(question_id, []).append(answer_by_id.get(group_id, ""))
    inconsistency_by_group: dict[str, float] = {}
    for group_id in group_ids:
        question_id = question_by_id.get(group_id, str(groups[group_id]["question_id"]))
        answers = by_question.get(question_id, [])
        if len(answers) <= 1:
            inconsistency_by_group[group_id] = 0.0
            continue
        counts: dict[str, int] = {}
        for answer in answers:
            counts[answer] = counts.get(answer, 0) + 1
        inconsistency_by_group[group_id] = 1.0 - max(counts.values()) / len(answers)
    scores = np.asarray([inconsistency_by_group[group_id] for group_id in group_ids], dtype=np.float64)
    return {
        "status": "ok",
        "description": "Answer-text self-consistency risk across multiple generations of the same source question.",
        "num_questions": len(by_question),
        "num_multi_generation_questions": int(sum(len(values) > 1 for values in by_question.values())),
        "answer_level": {"1.00": _metrics_dict(labels, scores)},
    }


def _normalize_answer_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


if __name__ == "__main__":
    raise SystemExit(main())
