#!/usr/bin/env python
"""Export case studies comparing ODD-HEW-Probe with low-confidence triggers.

This script is intentionally analysis-only: it reads existing detector outputs,
selected online features, and judged generations. It does not regenerate answers
or call an API judge.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from qallmscan.analysis.online_bootstrap_compare import _group_online_records, _score_checkpoint
from qallmscan.analysis.online_external_baselines import (
    _LOW_CONFIDENCE_TRIGGER_SCORERS,
    _bounded_steps as _bounded_trigger_steps,
    _group_records as _group_trigger_records,
)
from qallmscan.pipeline.feature_store import load_feature_records
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


CASE_TYPES = [
    "probe_success_lowconf_miss",
    "lowconf_success_probe_miss",
    "both_success",
    "lowconf_false_alarm_probe_correct",
    "probe_false_alarm_lowconf_correct",
    "both_false_alarm",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--probe-result", required=True)
    parser.add_argument("--low-confidence-result", required=True)
    parser.add_argument("--generations", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--horizon", type=float, default=0.25)
    parser.add_argument("--target-fpr", type=float, default=0.10)
    parser.add_argument("--trigger", default="auto_best_recall")
    parser.add_argument("--max-per-type", type=int, default=10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)
    summary = export_probe_vs_low_confidence_cases(
        model=args.model,
        dataset=args.dataset,
        probe_result_path=Path(args.probe_result),
        low_confidence_result_path=Path(args.low_confidence_result),
        generations_path=Path(args.generations),
        out_dir=Path(args.out_dir),
        horizon=args.horizon,
        target_fpr=args.target_fpr,
        trigger_name=args.trigger,
        max_per_type=args.max_per_type,
        device=args.device,
    )
    LOGGER.info(
        "Exported %s cases for %s/%s using trigger=%s",
        summary["num_cases"],
        args.model,
        args.dataset,
        summary["trigger"],
    )
    return 0


def export_probe_vs_low_confidence_cases(
    *,
    model: str,
    dataset: str,
    probe_result_path: Path,
    low_confidence_result_path: Path,
    generations_path: Path,
    out_dir: Path,
    horizon: float = 0.25,
    target_fpr: float = 0.10,
    trigger_name: str = "auto_best_recall",
    max_per_type: int = 10,
    device: str = "auto",
) -> dict[str, Any]:
    probe_result = _read_json(probe_result_path)
    low_confidence_result = _read_json(low_confidence_result_path)
    horizon_key = f"{horizon:.2f}"
    fpr_key = f"{target_fpr:.2f}"

    probe_threshold = _nested_threshold(
        probe_result,
        path=("fixed_fpr_alerts", horizon_key, fpr_key),
        label="probe fixed-FPR alert",
    )
    trigger_name = _resolve_trigger_name(low_confidence_result, trigger_name, horizon_key, fpr_key)
    trigger_payload = low_confidence_result["baselines"][trigger_name]
    trigger_threshold = _nested_threshold(
        trigger_payload,
        path=("fixed_fpr_alerts", horizon_key, fpr_key),
        label=f"{trigger_name} fixed-FPR alert",
    )

    probe_records = load_feature_records(Path(probe_result["features"]))
    probe_scores = _score_checkpoint(
        checkpoint_path=Path(probe_result["checkpoint"]),
        records=probe_records,
        requested_device=device,
    )
    probe_groups = _group_online_records(probe_records, probe_scores)

    low_conf_features = Path(low_confidence_result["features"])
    trigger_records = load_feature_records(low_conf_features)
    trigger_groups = _group_trigger_records(trigger_records)
    trigger_scorer = _LOW_CONFIDENCE_TRIGGER_SCORERS[trigger_name].func

    generation_map = _load_generation_map(generations_path)
    shared_group_ids = sorted(set(probe_groups) & set(trigger_groups))
    if not shared_group_ids:
        raise ValueError("Probe and low-confidence feature groups do not overlap")
    missing_probe = len(set(trigger_groups) - set(probe_groups))
    missing_trigger = len(set(probe_groups) - set(trigger_groups))
    if missing_probe or missing_trigger:
        LOGGER.warning(
            "Feature group mismatch for %s/%s: missing_probe=%s missing_trigger=%s",
            model,
            dataset,
            missing_probe,
            missing_trigger,
        )

    cases_by_type: dict[str, list[dict[str, Any]]] = {name: [] for name in CASE_TYPES}
    for group_id in shared_group_ids:
        probe_group = probe_groups[group_id]
        trigger_group = trigger_groups[group_id]
        label = int(probe_group["label"])
        if int(trigger_group["label"]) != label:
            raise ValueError(f"Mismatched labels for answer group {group_id}")

        probe_eval = _evaluate_probe_group(probe_group, threshold=probe_threshold, horizon=horizon)
        trigger_eval = _evaluate_trigger_group(
            trigger_group,
            scorer=trigger_scorer,
            threshold=trigger_threshold,
            horizon=horizon,
        )
        case_type = _case_type(label=label, probe_alert=probe_eval["alerted"], trigger_alert=trigger_eval["alerted"])
        if case_type is None:
            continue
        record = _case_record(
            model=model,
            dataset=dataset,
            group_id=group_id,
            label=label,
            question_group_id=str(probe_group.get("question_group_id", trigger_group.get("question_id", group_id))),
            generation=generation_map.get(group_id, {}),
            probe_eval=probe_eval,
            trigger_eval=trigger_eval,
            probe_threshold=probe_threshold,
            trigger_name=trigger_name,
            trigger_threshold=trigger_threshold,
            horizon=horizon,
            target_fpr=target_fpr,
        )
        cases_by_type[case_type].append(record)

    selected_cases: list[dict[str, Any]] = []
    case_counts: dict[str, int] = {}
    for case_type, records in cases_by_type.items():
        records.sort(key=_case_sort_key)
        case_counts[case_type] = len(records)
        selected_cases.extend(records[:max_per_type])

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "probe_vs_low_confidence_cases.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for record in selected_cases:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    csv_path = out_dir / "probe_vs_low_confidence_cases.csv"
    _write_case_csv(selected_cases, csv_path)

    summary = {
        "model": model,
        "dataset": dataset,
        "horizon": float(horizon),
        "target_fpr": float(target_fpr),
        "trigger": trigger_name,
        "probe_result": str(probe_result_path),
        "low_confidence_result": str(low_confidence_result_path),
        "generations": str(generations_path),
        "probe_features": probe_result.get("features"),
        "low_confidence_features": str(low_conf_features),
        "num_shared_answers": len(shared_group_ids),
        "num_probe_only_answers": missing_trigger,
        "num_low_confidence_only_answers": missing_probe,
        "probe_threshold": float(probe_threshold),
        "trigger_threshold": float(trigger_threshold),
        "case_counts_all": case_counts,
        "num_cases": len(selected_cases),
        "case_jsonl": str(jsonl_path),
        "case_csv": str(csv_path),
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _nested_threshold(payload: dict[str, Any], *, path: tuple[str, str, str], label: str) -> float:
    current: Any = payload
    for key in path:
        if not isinstance(current, dict) or key not in current:
            raise KeyError(f"Missing {label} at {'.'.join(path)}")
        current = current[key]
    if "threshold" not in current:
        raise KeyError(f"Missing threshold for {label}")
    return float(current["threshold"])


def _resolve_trigger_name(result: dict[str, Any], requested: str, horizon_key: str, fpr_key: str) -> str:
    baselines = dict(result.get("baselines", {}))
    if requested != "auto_best_recall":
        if requested not in baselines:
            raise KeyError(f"Unknown low-confidence trigger: {requested}")
        return requested
    candidates: list[tuple[float, float, str]] = []
    for name, payload in baselines.items():
        if payload.get("baseline_type") != "low_confidence_trigger" or payload.get("status") != "ok":
            continue
        metrics = dict(payload.get("fixed_fpr_alerts", {})).get(horizon_key, {}).get(fpr_key)
        if not isinstance(metrics, dict):
            continue
        candidates.append((float(metrics.get("alert_recall", 0.0)), -float(metrics.get("empirical_fpr", 1.0)), name))
    if not candidates:
        raise ValueError("No usable low-confidence trigger metrics found")
    return max(candidates)[2]


def _load_generation_map(path: Path) -> dict[str, dict[str, Any]]:
    generations: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            generation_id = str(record.get("source_sample_id") or record.get("id"))
            generations[generation_id] = record
            generations.setdefault(str(record.get("id")), record)
    return generations


def _evaluate_probe_group(group: dict[str, Any], *, threshold: float, horizon: float) -> dict[str, Any]:
    steps = _bounded_probe_steps(group["steps"], horizon)
    scores = [float(step["score"]) for step in steps]
    alert_index = next((index for index, score in enumerate(scores) if score >= threshold), None)
    return {
        "alerted": alert_index is not None,
        "alert_step_index": None if alert_index is None else int(steps[alert_index]["step_index"]),
        "alert_prefix_fraction": None if alert_index is None else float(steps[alert_index]["prefix_fraction"]),
        "max_score": float(max(scores)),
        "last_score": float(scores[-1]),
        "trajectory": [
            {
                "step_index": int(step["step_index"]),
                "prefix_fraction": float(step["prefix_fraction"]),
                "score": float(step["score"]),
            }
            for step in steps
        ],
    }


def _evaluate_trigger_group(
    group: dict[str, Any],
    *,
    scorer: Callable[[dict[str, float]], float],
    threshold: float,
    horizon: float,
) -> dict[str, Any]:
    steps = _bounded_trigger_steps(group["steps"], horizon)
    scores = [float(scorer(step["features"])) for step in steps]
    alert_index = next((index for index, score in enumerate(scores) if score >= threshold), None)
    return {
        "alerted": alert_index is not None,
        "alert_step_index": None if alert_index is None else int(steps[alert_index]["step_index"]),
        "alert_prefix_fraction": None if alert_index is None else float(steps[alert_index]["prefix_fraction"]),
        "max_score": float(max(scores)),
        "last_score": float(scores[-1]),
        "trajectory": [
            {
                "step_index": int(step["step_index"]),
                "prefix_fraction": float(step["prefix_fraction"]),
                "score": float(score),
            }
            for step, score in zip(steps, scores)
        ],
    }


def _bounded_probe_steps(steps: list[dict[str, Any]], horizon: float) -> list[dict[str, Any]]:
    bounded = [step for step in steps if float(step["prefix_fraction"]) <= horizon + 1e-12]
    return bounded if bounded else [steps[0]]


def _case_type(*, label: int, probe_alert: bool, trigger_alert: bool) -> str | None:
    if label == 1:
        if probe_alert and not trigger_alert:
            return "probe_success_lowconf_miss"
        if trigger_alert and not probe_alert:
            return "lowconf_success_probe_miss"
        if probe_alert and trigger_alert:
            return "both_success"
        return None
    if label == 0:
        if trigger_alert and not probe_alert:
            return "lowconf_false_alarm_probe_correct"
        if probe_alert and not trigger_alert:
            return "probe_false_alarm_lowconf_correct"
        if probe_alert and trigger_alert:
            return "both_false_alarm"
        return None
    return None


def _case_record(
    *,
    model: str,
    dataset: str,
    group_id: str,
    label: int,
    question_group_id: str,
    generation: dict[str, Any],
    probe_eval: dict[str, Any],
    trigger_eval: dict[str, Any],
    probe_threshold: float,
    trigger_name: str,
    trigger_threshold: float,
    horizon: float,
    target_fpr: float,
) -> dict[str, Any]:
    return {
        "case_type": _case_type(label=label, probe_alert=bool(probe_eval["alerted"]), trigger_alert=bool(trigger_eval["alerted"])),
        "model": model,
        "dataset": dataset,
        "source_sample_id": group_id,
        "source_question_id": question_group_id,
        "label": int(label),
        "label_meaning": "final answer judged incorrect" if int(label) == 1 else "final answer judged correct",
        "question": generation.get("question"),
        "generated_answer": generation.get("generated_answer"),
        "reference_answers": generation.get("reference_answers"),
        "api_judge": generation.get("api_judge"),
        "source_meta": generation.get("source_meta"),
        "horizon": float(horizon),
        "target_fpr": float(target_fpr),
        "probe": {
            "method": "ODD-HEW-Probe",
            "threshold": float(probe_threshold),
            **probe_eval,
        },
        "low_confidence_trigger": {
            "method": trigger_name,
            "threshold": float(trigger_threshold),
            **trigger_eval,
        },
    }


def _case_sort_key(record: dict[str, Any]) -> tuple[float, float]:
    label = int(record["label"])
    probe = dict(record["probe"])
    lowconf = dict(record["low_confidence_trigger"])
    if label == 1:
        margin = float(probe["max_score"]) - float(probe["threshold"])
        early = float(probe["alert_prefix_fraction"] if probe["alert_prefix_fraction"] is not None else 1.0)
        return (-margin, early)
    lowconf_margin = float(lowconf["max_score"]) - float(lowconf["threshold"])
    return (-lowconf_margin, float(lowconf["alert_prefix_fraction"] if lowconf["alert_prefix_fraction"] is not None else 1.0))


def _write_case_csv(records: list[dict[str, Any]], path: Path) -> None:
    columns = [
        "case_type",
        "model",
        "dataset",
        "source_sample_id",
        "source_question_id",
        "label",
        "question",
        "generated_answer",
        "probe_alerted",
        "probe_alert_prefix_fraction",
        "probe_max_score",
        "low_confidence_method",
        "low_confidence_alerted",
        "low_confidence_alert_prefix_fraction",
        "low_confidence_max_score",
        "judge_correct",
        "judge_confidence",
        "judge_reason",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for record in records:
            judge = dict(record.get("api_judge") or {})
            probe = dict(record["probe"])
            lowconf = dict(record["low_confidence_trigger"])
            writer.writerow({
                "case_type": record.get("case_type"),
                "model": record.get("model"),
                "dataset": record.get("dataset"),
                "source_sample_id": record.get("source_sample_id"),
                "source_question_id": record.get("source_question_id"),
                "label": record.get("label"),
                "question": record.get("question"),
                "generated_answer": record.get("generated_answer"),
                "probe_alerted": probe.get("alerted"),
                "probe_alert_prefix_fraction": probe.get("alert_prefix_fraction"),
                "probe_max_score": probe.get("max_score"),
                "low_confidence_method": lowconf.get("method"),
                "low_confidence_alerted": lowconf.get("alerted"),
                "low_confidence_alert_prefix_fraction": lowconf.get("alert_prefix_fraction"),
                "low_confidence_max_score": lowconf.get("max_score"),
                "judge_correct": judge.get("correct"),
                "judge_confidence": judge.get("confidence"),
                "judge_reason": judge.get("reason"),
            })


if __name__ == "__main__":
    raise SystemExit(main())
