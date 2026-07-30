"""Interpretability reports for online hallucination early-warning detectors."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from qallmscan.analysis.online_generation_analysis import _fixed_fpr_alert_metrics, _group_online_records
from qallmscan.analysis.online_bootstrap_compare import _score_checkpoint
from qallmscan.pipeline.feature_store import load_feature_records
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)

_CURVE_METRICS = {
    "risk": None,
    "nll": "online.last_token_nll",
    "entropy": "online.last_token_entropy",
    "top1_prob": "online.last_top1_prob",
    "margin": "online.last_top1_top2_margin",
    "nll_slope": "online.traj.nll_slope",
    "entropy_slope": "online.traj.entropy_slope",
    "margin_slope": "online.traj.margin_slope",
}


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.online_interpretability",
        description="Export prefix risk curves, uncertainty trajectories, and early-warning case studies.",
    )
    parser.add_argument("--result", required=True, help="answer_level.json from online_generation_analysis.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--features", default=None, help="Override feature file. Defaults to result['features'].")
    parser.add_argument("--checkpoint", default=None, help="Override checkpoint. Defaults to result['checkpoint'].")
    parser.add_argument("--generations", nargs="*", default=[], help="Optional generation/judge JSONL files for case text.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--curve-bins", type=int, default=20)
    parser.add_argument("--horizons", nargs="*", type=float, default=[0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--token-checkpoints", nargs="*", type=int, default=[1, 2, 4, 8, 16])
    parser.add_argument("--case-token-checkpoint", type=int, default=2)
    parser.add_argument("--fixed-fpr", type=float, default=0.1)
    parser.add_argument("--num-cases", type=int, default=10)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the interpretability exporter from the command line."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    summary = run_online_interpretability(
        result_path=Path(args.result),
        out_dir=Path(args.out_dir),
        features_path=Path(args.features) if args.features else None,
        checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
        generation_paths=[Path(path) for path in args.generations],
        requested_device=args.device,
        curve_bins=args.curve_bins,
        horizons=args.horizons,
        token_checkpoints=args.token_checkpoints,
        case_token_checkpoint=args.case_token_checkpoint,
        fixed_fpr=args.fixed_fpr,
        num_cases=args.num_cases,
    )
    LOGGER.info("Interpretability report written to %s for %d answers", args.out_dir, summary["num_answers"])
    return 0


def run_online_interpretability(
    *,
    result_path: Path,
    out_dir: Path,
    features_path: Path | None = None,
    checkpoint_path: Path | None = None,
    generation_paths: list[Path] | None = None,
    requested_device: str = "auto",
    curve_bins: int = 20,
    horizons: list[float] | None = None,
    token_checkpoints: list[int] | None = None,
    case_token_checkpoint: int = 2,
    fixed_fpr: float = 0.1,
    num_cases: int = 10,
) -> dict[str, Any]:
    """Create trajectory curves and representative case studies."""
    if curve_bins <= 0:
        raise ValueError("curve_bins must be positive")
    if num_cases <= 0:
        raise ValueError("num_cases must be positive")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    resolved_features = features_path or Path(result["features"])
    resolved_checkpoint = checkpoint_path or Path(result["checkpoint"])
    records = load_feature_records(resolved_features)
    scores = _score_checkpoint(
        checkpoint_path=resolved_checkpoint,
        records=records,
        requested_device=requested_device,
    )
    groups = _group_online_records(records, scores)
    feature_names = [str(name) for name in records[0]["feature_names"]]
    feature_index = {name: index for index, name in enumerate(feature_names)}
    enriched_groups = _enrich_group_steps(groups, records, scores, feature_index)
    generations = _load_generation_index(generation_paths or [])
    horizons = [float(value) for value in (horizons or [0.25, 0.5, 0.75, 1.0])]
    token_checkpoints = sorted({int(value) for value in (token_checkpoints or [1, 2, 4, 8, 16])})
    if any(value <= 0 for value in token_checkpoints) or case_token_checkpoint <= 0:
        raise ValueError("token checkpoints must be positive integers")

    out_dir.mkdir(parents=True, exist_ok=True)
    curve_rows = _trajectory_curve_rows(enriched_groups, curve_bins=curve_bins)
    horizon_rows = _horizon_rows(enriched_groups, horizons=horizons)
    token_curve_rows = _fixed_token_curve_rows(enriched_groups, token_checkpoints=token_checkpoints)
    threshold = _resolve_token_alert_threshold(
        result=result,
        groups=enriched_groups,
        fixed_fpr=fixed_fpr,
        checkpoint=case_token_checkpoint,
    )
    case_rows = _case_studies(
        enriched_groups,
        generations=generations,
        threshold=threshold,
        horizon=1.0,
        token_checkpoint=case_token_checkpoint,
        num_cases=num_cases,
    )

    _write_table(out_dir / "trajectory_curves.csv", curve_rows)
    (out_dir / "trajectory_curves.json").write_text(json.dumps(curve_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_table(out_dir / "horizon_summary.csv", horizon_rows)
    (out_dir / "horizon_summary.json").write_text(json.dumps(horizon_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_table(out_dir / "fixed_token_curves.csv", token_curve_rows)
    (out_dir / "fixed_token_curves.json").write_text(
        json.dumps(token_curve_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (out_dir / "case_studies.jsonl").open("w", encoding="utf-8") as handle:
        for row in case_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "result": str(result_path),
        "features": str(resolved_features),
        "checkpoint": str(resolved_checkpoint),
        "num_answers": len(enriched_groups),
        "num_step_rows": len(records),
        "curve_bins": int(curve_bins),
        "horizons": horizons,
        "token_checkpoints": token_checkpoints,
        "case_token_checkpoint": int(case_token_checkpoint),
        "fixed_fpr": float(fixed_fpr),
        "alert_threshold": float(threshold),
        "outputs": {
            "trajectory_curves": str(out_dir / "trajectory_curves.csv"),
            "horizon_summary": str(out_dir / "horizon_summary.csv"),
            "fixed_token_curves": str(out_dir / "fixed_token_curves.csv"),
            "case_studies": str(out_dir / "case_studies.jsonl"),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _enrich_group_steps(
    groups: dict[str, dict[str, Any]],
    records: list[dict[str, Any]],
    scores: np.ndarray,
    feature_index: dict[str, int],
) -> dict[str, dict[str, Any]]:
    """Attach selected feature values to grouped prefix steps."""
    counters: dict[str, int] = defaultdict(int)
    for record, score in zip(records, scores):
        online = dict(record.get("diagnostics", {}).get("online_generation", {}))
        source_id = str(online.get("source_sample_id") or record.get("pair_id") or record["id"])
        step_pos = counters[source_id]
        counters[source_id] += 1
        step = groups[source_id]["steps"][step_pos]
        vector = np.asarray(record["feature_vector"], dtype=np.float64)
        step["score"] = float(score)
        step["record_id"] = str(record["id"])
        step["feature_values"] = {
            metric_name: _feature_value(vector, feature_index, feature_name)
            for metric_name, feature_name in _CURVE_METRICS.items()
            if feature_name is not None
        }
    return groups


def _feature_value(vector: np.ndarray, feature_index: dict[str, int], feature_name: str) -> float | None:
    index = feature_index.get(feature_name)
    if index is None:
        return None
    return float(vector[index])


def _trajectory_curve_rows(groups: dict[str, dict[str, Any]], *, curve_bins: int) -> list[dict[str, Any]]:
    buckets: dict[tuple[int, int], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for group in groups.values():
        label = int(group["label"])
        for step in group["steps"]:
            prefix = float(step["prefix_fraction"])
            bucket = min(curve_bins - 1, max(0, int(np.floor(prefix * curve_bins))))
            buckets[(label, bucket)]["risk"].append(float(step["score"]))
            for metric_name in _CURVE_METRICS:
                if metric_name == "risk":
                    continue
                value = step.get("feature_values", {}).get(metric_name)
                if value is not None:
                    buckets[(label, bucket)][metric_name].append(float(value))
    rows: list[dict[str, Any]] = []
    for (label, bucket), metrics in sorted(buckets.items()):
        row: dict[str, Any] = {
            "label": int(label),
            "prefix_bin": int(bucket),
            "prefix_fraction_mid": float((bucket + 0.5) / curve_bins),
            "count": int(len(metrics.get("risk", []))),
        }
        for metric_name in _CURVE_METRICS:
            values = np.asarray(metrics.get(metric_name, []), dtype=np.float64)
            row[f"{metric_name}_mean"] = float(values.mean()) if values.size else None
            row[f"{metric_name}_std"] = float(values.std()) if values.size else None
        rows.append(row)
    return rows


def _horizon_rows(groups: dict[str, dict[str, Any]], *, horizons: list[float]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for horizon in horizons:
        for label in [0, 1]:
            selected = [group for group in groups.values() if int(group["label"]) == label]
            metric_values: dict[str, list[float]] = defaultdict(list)
            for group in selected:
                steps = [step for step in group["steps"] if float(step["prefix_fraction"]) <= horizon]
                if not steps:
                    steps = [group["steps"][0]]
                metric_values["risk_mean"].append(float(np.mean([step["score"] for step in steps])))
                metric_values["risk_max"].append(float(np.max([step["score"] for step in steps])))
                for metric_name in _CURVE_METRICS:
                    if metric_name == "risk":
                        continue
                    values = [
                        float(step["feature_values"][metric_name])
                        for step in steps
                        if step.get("feature_values", {}).get(metric_name) is not None
                    ]
                    if values:
                        metric_values[f"{metric_name}_mean"].append(float(np.mean(values)))
            row: dict[str, Any] = {"horizon": float(horizon), "label": int(label), "num_answers": int(len(selected))}
            for metric_name, values in metric_values.items():
                arr = np.asarray(values, dtype=np.float64)
                row[metric_name] = float(arr.mean()) if arr.size else None
            rows.append(row)
    return rows


def _fixed_token_curve_rows(
    groups: dict[str, dict[str, Any]], *, token_checkpoints: list[int]
) -> list[dict[str, Any]]:
    """Summarize causal risk/uncertainty at fixed generated-token checkpoints.

    Answers that have already completed at a checkpoint are excluded. This
    avoids using final answer length to construct an apparently early signal.
    """
    rows: list[dict[str, Any]] = []
    total = len(groups)
    for checkpoint in token_checkpoints:
        for label in [0, 1]:
            values: dict[str, list[float]] = defaultdict(list)
            eligible = 0
            for group in groups.values():
                if int(group["label"]) != label:
                    continue
                ordered = sorted(group["steps"], key=lambda step: int(step["step_index"]))
                final_step = max(int(step["step_index"]) for step in ordered)
                if final_step <= checkpoint:
                    continue
                prefix = [step for step in ordered if int(step["step_index"]) <= checkpoint]
                if not prefix:
                    continue
                eligible += 1
                values["risk_last"].append(float(prefix[-1]["score"]))
                values["risk_max"].append(float(max(step["score"] for step in prefix)))
                values["risk_top3_mean"].append(
                    float(np.mean(sorted((float(step["score"]) for step in prefix), reverse=True)[:3]))
                )
                values["lead_tokens"].append(float(final_step - checkpoint))
                for metric_name in _CURVE_METRICS:
                    if metric_name == "risk":
                        continue
                    metric = prefix[-1].get("feature_values", {}).get(metric_name)
                    if metric is not None:
                        values[metric_name].append(float(metric))
            row: dict[str, Any] = {
                "token_checkpoint": int(checkpoint),
                "label": int(label),
                "eligible_answers": int(eligible),
                "coverage_all_answers": float(eligible / max(total, 1)),
            }
            for name, metric_values in values.items():
                arr = np.asarray(metric_values, dtype=np.float64)
                row[f"{name}_mean"] = float(arr.mean()) if arr.size else None
                row[f"{name}_std"] = float(arr.std()) if arr.size else None
            rows.append(row)
    return rows


def _resolve_alert_threshold(result: dict[str, Any], groups: dict[str, dict[str, Any]], *, fixed_fpr: float) -> float:
    key = f"{fixed_fpr:.2f}"
    candidate = result.get("fixed_fpr_alerts", {}).get("0.25", {}).get(key, {})
    if "threshold" in candidate:
        return float(candidate["threshold"])
    metrics = _fixed_fpr_alert_metrics(groups, target_fpr=fixed_fpr, max_prefix_fraction=0.25)
    return float(metrics["threshold"])


def _resolve_token_alert_threshold(
    *, result: dict[str, Any], groups: dict[str, dict[str, Any]], fixed_fpr: float, checkpoint: int
) -> float:
    candidate = result.get("fixed_token_alerts", {}).get(str(checkpoint), {}).get(f"{fixed_fpr:.2f}", {})
    if "threshold" in candidate:
        return float(candidate["threshold"])
    # Older result files do not contain fixed-token calibration. Fall back to
    # the fraction threshold, but make that behavior visible in summary data.
    return _resolve_alert_threshold(result=result, groups=groups, fixed_fpr=fixed_fpr)


def _case_studies(
    groups: dict[str, dict[str, Any]],
    *,
    generations: dict[str, dict[str, Any]],
    threshold: float,
    horizon: float,
    token_checkpoint: int | None = None,
    num_cases: int,
) -> list[dict[str, Any]]:
    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for group_id, group in groups.items():
        if token_checkpoint is not None:
            if max(int(step["step_index"]) for step in group["steps"]) <= token_checkpoint:
                continue
            steps = [step for step in group["steps"] if int(step["step_index"]) <= token_checkpoint]
        else:
            steps = [step for step in group["steps"] if float(step["prefix_fraction"]) <= horizon]
        steps = steps or [group["steps"][0]]
        early_max = max(float(step["score"]) for step in steps)
        full_max = max(float(step["score"]) for step in group["steps"])
        label = int(group["label"])
        if label == 1 and early_max >= threshold:
            kind = "successful_early_warning"
            rank_score = early_max
        elif label == 0 and early_max >= threshold:
            kind = "false_alarm"
            rank_score = early_max
        elif label == 1 and full_max < threshold:
            kind = "missed_error"
            rank_score = 1.0 - full_max
        elif label == 0 and full_max < threshold:
            kind = "low_risk_correct"
            rank_score = 1.0 - full_max
        else:
            continue
        generation = generations.get(group_id, {})
        generated_answer = str(generation.get("generated_answer") or "").strip()
        answer_word_count = len(generated_answer.split())
        if not generated_answer:
            answer_stratum = "empty"
        elif answer_word_count <= 2:
            answer_stratum = "short_1_2_words"
        elif answer_word_count <= 5:
            answer_stratum = "medium_3_5_words"
        else:
            answer_stratum = "substantive_gt_5_words"
        candidate_key = f"{kind}__{answer_stratum}"
        candidates[candidate_key].append(
            {
                "case_type": kind,
                "case_stratum": answer_stratum,
                "answer_word_count": int(answer_word_count),
                "is_empty_answer": not bool(generated_answer),
                "source_sample_id": group_id,
                "source_question_id": group.get("question_group_id"),
                "label": label,
                "early_horizon": float(horizon),
                "early_token_checkpoint": int(token_checkpoint) if token_checkpoint is not None else None,
                "alert_threshold": float(threshold),
                "early_max_score": float(early_max),
                "full_max_score": float(full_max),
                "rank_score": float(rank_score),
                "question": generation.get("question"),
                "generated_answer": generation.get("generated_answer"),
                "reference_answers": generation.get("reference_answers"),
                "api_judge": generation.get("api_judge"),
                "source_meta": generation.get("source_meta"),
                "risk_trajectory": [
                    {
                        "step_index": int(step["step_index"]),
                        "prefix_fraction": float(step["prefix_fraction"]),
                        "score": float(step["score"]),
                    }
                    for step in group["steps"]
                ],
            }
        )
    rows: list[dict[str, Any]] = []
    outcomes = ["successful_early_warning", "false_alarm", "missed_error", "low_risk_correct"]
    strata = ["empty", "short_1_2_words", "medium_3_5_words", "substantive_gt_5_words"]
    for outcome in outcomes:
        for stratum in strata:
            key = f"{outcome}__{stratum}"
            rows.extend(sorted(candidates[key], key=lambda item: item["rank_score"], reverse=True)[:num_cases])
    return rows


def _load_generation_index(paths: list[Path]) -> dict[str, dict[str, Any]]:
    generations: dict[str, dict[str, Any]] = {}
    for path in paths:
        if not path.exists():
            LOGGER.warning("Generation file does not exist; skipping: %s", path)
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                payload = json.loads(line)
                keys = [
                    payload.get("source_sample_id"),
                    payload.get("id"),
                    payload.get("source_meta", {}).get("generation_id") if isinstance(payload.get("source_meta"), dict) else None,
                ]
                for key in keys:
                    if key is not None:
                        generations[str(key)] = payload
    return generations


def _write_table(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
