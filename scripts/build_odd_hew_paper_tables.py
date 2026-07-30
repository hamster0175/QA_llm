#!/usr/bin/env python
"""Build compact paper-facing tables for ODD-HEW evidence."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


RESULTS = {
    "sciq": Path("outputs/results/llama-2-7b-hf/sciq_online_standardized_baselines"),
    "sciq_non_empty": Path("outputs/results/llama-2-7b-hf/sciq_online_non_empty_strict"),
    "halueval": Path("outputs/results/llama-2-7b-hf/halueval_qa_online_standardized_baselines"),
    "halueval_non_empty": Path("outputs/results/llama-2-7b-hf/halueval_qa_online_non_empty_strict"),
    "truthfulqa": Path("outputs/results/llama-2-7b-hf/truthfulqa_online_generation_full_standardized_baselines"),
    "triviaqa": Path("outputs/results/llama-2-7b-hf/triviaqa_online_standardized_baselines"),
    "triviaqa_non_empty": Path("outputs/results/llama-2-7b-hf/triviaqa_online_non_empty_strict"),
}

BOOTSTRAP_ROOTS = {
    "sciq": Path("outputs/analysis/sciq_online_standardized_baselines"),
    "sciq_non_empty": Path("outputs/analysis/sciq_online_non_empty_strict"),
    "halueval": Path("outputs/analysis/halueval_qa_online_standardized_baselines"),
    "halueval_non_empty": Path("outputs/analysis/halueval_qa_online_non_empty_strict"),
    "truthfulqa": Path("outputs/analysis/llama-2-7b-hf/truthfulqa_online_generation_full_standardized_baselines"),
    "triviaqa": Path("outputs/analysis/triviaqa_online_standardized_baselines"),
    "triviaqa_non_empty": Path("outputs/analysis/triviaqa_online_non_empty_strict"),
}

STRICT_DATASETS = {
    "sciq": {
        "full": Path("outputs/results/llama-2-7b-hf/sciq_online_standardized_baselines"),
        "non_empty_strict": Path("outputs/results/llama-2-7b-hf/sciq_online_non_empty_strict"),
    },
    "halueval": {
        "full": Path("outputs/results/llama-2-7b-hf/halueval_qa_online_standardized_baselines"),
        "non_empty_strict": Path("outputs/results/llama-2-7b-hf/halueval_qa_online_non_empty_strict"),
    },
    "triviaqa": {
        "full": Path("outputs/results/llama-2-7b-hf/triviaqa_online_standardized_baselines"),
        "non_empty_strict": Path("outputs/results/llama-2-7b-hf/triviaqa_online_non_empty_strict"),
    },
}

STRICT_BOOTSTRAP_ROOTS = {
    "sciq": {
        "full": Path("outputs/analysis/sciq_online_standardized_baselines"),
        "non_empty_strict": Path("outputs/analysis/sciq_online_non_empty_strict"),
    },
    "halueval": {
        "full": Path("outputs/analysis/halueval_qa_online_standardized_baselines"),
        "non_empty_strict": Path("outputs/analysis/halueval_qa_online_non_empty_strict"),
    },
    "triviaqa": {
        "full": Path("outputs/analysis/triviaqa_online_standardized_baselines"),
        "non_empty_strict": Path("outputs/analysis/triviaqa_online_non_empty_strict"),
    },
}

EMPTY_DIAGNOSTICS = {
    "sciq": {
        "full": Path("outputs/analysis/sciq_online_non_empty_strict/generation_failure_oracle_baselines.json"),
    },
    "halueval": {
        "full": Path("outputs/analysis/halueval_qa_online_non_empty_strict/generation_failure_oracle_baselines.json"),
    },
    "triviaqa": {
        "full": Path("outputs/analysis/triviaqa_online_non_empty_strict/generation_failure_oracle_baselines.json"),
    },
}

QWEN2_RESULTS = {
    "sciq": Path("outputs/results/qwen2-7b-instruct/sciq_online_standardized_baselines"),
    "triviaqa": Path("outputs/results/qwen2-7b-instruct/triviaqa_online_standardized_baselines"),
    "halueval": Path("outputs/results/qwen2-7b-instruct/halueval_qa_online_standardized_baselines"),
}

MISTRAL_RESULTS = {
    "triviaqa": Path("outputs/results/mistral-7b-instruct-v0.3/triviaqa_online_standardized_baselines"),
    "halueval": Path("outputs/results/mistral-7b-instruct-v0.3/halueval_qa_online_standardized_baselines"),
}

QWEN2_BOOTSTRAP_ROOTS = {
    "sciq": Path("outputs/analysis/qwen2-7b-instruct/sciq_online_standardized_baselines"),
    "triviaqa": Path("outputs/analysis/qwen2-7b-instruct/triviaqa_online_standardized_baselines"),
    "halueval": Path("outputs/analysis/qwen2-7b-instruct/halueval_qa_online_standardized_baselines"),
}

MISTRAL_BOOTSTRAP_ROOTS = {
    "triviaqa": Path("outputs/analysis/mistral-7b-instruct-v0.3/triviaqa_online_standardized_baselines"),
    "halueval": Path("outputs/analysis/mistral-7b-instruct-v0.3/halueval_qa_online_standardized_baselines"),
}

QWEN2_EXTERNAL_BASELINES = {
    "halueval": Path("outputs/analysis/qwen2-7b-instruct/halueval_qa_online_standardized_baselines/external_baselines.json"),
}

LOW_CONFIDENCE_TRIGGER_BASELINES = {
    ("llama-2-7b-hf", "halueval", "full"): Path("outputs/analysis/llama-2-7b-hf/halueval_qa_online_standardized_baselines/low_confidence_triggers.json"),
    ("llama-2-7b-hf", "halueval", "non_empty_strict"): Path("outputs/analysis/llama-2-7b-hf/halueval_qa_online_non_empty_strict/low_confidence_triggers.json"),
    ("llama-2-7b-hf", "sciq", "full"): Path("outputs/analysis/llama-2-7b-hf/sciq_online_standardized_baselines/low_confidence_triggers.json"),
    ("llama-2-7b-hf", "sciq", "non_empty_strict"): Path("outputs/analysis/llama-2-7b-hf/sciq_online_non_empty_strict/low_confidence_triggers.json"),
    ("llama-2-7b-hf", "triviaqa", "full"): Path("outputs/analysis/llama-2-7b-hf/triviaqa_online_standardized_baselines/low_confidence_triggers.json"),
    ("llama-2-7b-hf", "triviaqa", "non_empty_strict"): Path("outputs/analysis/llama-2-7b-hf/triviaqa_online_non_empty_strict/low_confidence_triggers.json"),
    ("llama-2-7b-hf", "truthfulqa", "full"): Path("outputs/analysis/llama-2-7b-hf/truthfulqa_online_generation_full_standardized_baselines/external_baselines.json"),
    ("qwen2-7b-instruct", "halueval", "full"): Path("outputs/analysis/qwen2-7b-instruct/halueval_qa_online_standardized_baselines/low_confidence_triggers.json"),
    ("qwen2-7b-instruct", "triviaqa", "full"): Path("outputs/analysis/qwen2-7b-instruct/triviaqa_online_standardized_baselines/low_confidence_triggers.json"),
    ("qwen2-7b-instruct", "sciq", "full"): Path("outputs/analysis/qwen2-7b-instruct/sciq_online_standardized_baselines/low_confidence_triggers.json"),
    ("mistral-7b-instruct-v0.3", "halueval", "full"): Path("outputs/analysis/mistral-7b-instruct-v0.3/halueval_qa_online_standardized_baselines/low_confidence_triggers.json"),
    ("mistral-7b-instruct-v0.3", "triviaqa", "full"): Path("outputs/analysis/mistral-7b-instruct-v0.3/triviaqa_online_standardized_baselines/low_confidence_triggers.json"),
}

MIND_STYLE_HIDDEN_RESULTS = {
    ("llama-2-7b-hf", "halueval"): Path("outputs/results/llama-2-7b-hf/halueval_qa_online_mind_hidden_baselines"),
    ("llama-2-7b-hf", "triviaqa"): Path("outputs/results/llama-2-7b-hf/triviaqa_online_mind_hidden_baselines"),
    ("qwen2-7b-instruct", "halueval"): Path("outputs/results/qwen2-7b-instruct/halueval_qa_online_mind_hidden_baselines"),
    ("qwen2-7b-instruct", "triviaqa"): Path("outputs/results/qwen2-7b-instruct/triviaqa_online_mind_hidden_baselines"),
    ("mistral-7b-instruct-v0.3", "halueval"): Path("outputs/results/mistral-7b-instruct-v0.3/halueval_qa_online_mind_hidden_baselines"),
    ("mistral-7b-instruct-v0.3", "triviaqa"): Path("outputs/results/mistral-7b-instruct-v0.3/triviaqa_online_mind_hidden_baselines"),
    ("llama-2-7b-hf", "truthfulqa"): Path("outputs/results/llama-2-7b-hf/truthfulqa_online_generation_full_standardized_baselines"),
}

MIND_STYLE_HIDDEN_BOOTSTRAP_ROOTS = {
    ("llama-2-7b-hf", "halueval"): Path("outputs/analysis/llama-2-7b-hf/halueval_qa_online_mind_hidden_baselines"),
    ("llama-2-7b-hf", "triviaqa"): Path("outputs/analysis/llama-2-7b-hf/triviaqa_online_mind_hidden_baselines"),
    ("qwen2-7b-instruct", "halueval"): Path("outputs/analysis/qwen2-7b-instruct/halueval_qa_online_mind_hidden_baselines"),
    ("qwen2-7b-instruct", "triviaqa"): Path("outputs/analysis/qwen2-7b-instruct/triviaqa_online_mind_hidden_baselines"),
    ("mistral-7b-instruct-v0.3", "halueval"): Path("outputs/analysis/mistral-7b-instruct-v0.3/halueval_qa_online_mind_hidden_baselines"),
    ("mistral-7b-instruct-v0.3", "triviaqa"): Path("outputs/analysis/mistral-7b-instruct-v0.3/triviaqa_online_mind_hidden_baselines"),
    ("llama-2-7b-hf", "truthfulqa"): Path("outputs/analysis/llama-2-7b-hf/truthfulqa_online_generation_full_standardized_baselines"),
}

HORIZON_SWEEP_SUMMARIES = {
    ("llama-2-7b-hf", "halueval"): Path("outputs/analysis/llama-2-7b-hf/halueval_qa_online_horizon_sweep/combined_summary.csv"),
    ("llama-2-7b-hf", "triviaqa"): Path("outputs/analysis/llama-2-7b-hf/triviaqa_online_horizon_sweep/combined_summary.csv"),
}

FULL_ANSWER_UNCERTAINTY_BASELINES = {
    ("llama-2-7b-hf", "halueval"): Path("outputs/analysis/llama-2-7b-hf/halueval_standardized_baselines/full_answer_uncertainty_baselines.json"),
    ("llama-2-7b-hf", "triviaqa"): Path("outputs/analysis/llama-2-7b-hf/triviaqa_standardized_baselines/full_answer_uncertainty_baselines.json"),
    ("llama-2-7b-hf", "sciq"): Path("outputs/analysis/llama-2-7b-hf/sciq_standardized_baselines/full_answer_uncertainty_baselines.json"),
    ("qwen2-7b-instruct", "halueval"): Path("outputs/analysis/qwen2-7b-instruct/halueval_standardized_baselines/full_answer_uncertainty_baselines.json"),
    ("qwen2-7b-instruct", "triviaqa"): Path("outputs/analysis/qwen2-7b-instruct/triviaqa_standardized_baselines/full_answer_uncertainty_baselines.json"),
    ("qwen2-7b-instruct", "sciq"): Path("outputs/analysis/qwen2-7b-instruct/sciq_standardized_baselines/full_answer_uncertainty_baselines.json"),
    ("mistral-7b-instruct-v0.3", "halueval"): Path("outputs/analysis/mistral-7b-instruct-v0.3/halueval_standardized_baselines/full_answer_uncertainty_baselines.json"),
    ("mistral-7b-instruct-v0.3", "triviaqa"): Path("outputs/analysis/mistral-7b-instruct-v0.3/triviaqa_standardized_baselines/full_answer_uncertainty_baselines.json"),
    ("llama-2-7b-hf", "truthfulqa"): Path("outputs/analysis/llama-2-7b-hf/truthfulqa_online_generation_full_standardized_baselines/external_baselines.json"),
}

FULL_ANSWER_UNCERTAINTY_BOOTSTRAP_ROOT = Path("outputs/analysis/paper_tables/full_answer_uncertainty_bootstrap")
LOW_CONFIDENCE_TRIGGER_BOOTSTRAP_ROOT = Path("outputs/analysis/paper_tables/low_confidence_trigger_bootstrap")

STRICT_METHODS = {
    "online_length_only": "only length/progress: generated token count, step position, prefix fraction, max generation length",
    "online_uncertainty_only": "only current uncertainty: token NLL, entropy, top1 probability, top1-top2 margin",
    "online_scalar_only": "current uncertainty plus length/progress scalar features",
    "online_trajectory_v2_only": "only dynamic trajectory changes: slopes, recent-window stats, spikes, confidence drops, early aggregates",
    "online_scalar_no_length": "current uncertainty with length/progress variables removed",
    "online_scalar_trajectory_v2": "current uncertainty plus dynamic trajectory changes",
    "online_scalar_trajectory_v2_no_length": "current uncertainty plus dynamic trajectory changes with length/progress variables removed",
    "online_scalar_trajectory_v2_shuffled_label": "shuffled training labels with the same full feature set",
}

OUT_ROOT = Path("outputs/analysis/paper_tables")
AUDIT_SUMMARY_JSON = Path("outputs/analysis/audit/odd_hew_human_audit_summary.json")
AUDIT_SAMPLE_SUMMARY = Path("outputs/human_audit/odd_hew/audit_sample_summary.csv")
QWEN2_SCIQ_SHUFFLE_SUMMARY = Path("outputs/analysis/qwen2-7b-instruct/sciq_online_shuffle_seed_sweep/summary.csv")
TRUTHFULQA_SLICE_TABLE = Path("outputs/analysis/paper_tables/truthfulqa_slice_table.csv")


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    main_rows = []
    for dataset, root in RESULTS.items():
        main_rows.extend(_collect_result_rows(dataset, root))
    _write_json_csv(OUT_ROOT / "odd_hew_main_results", main_rows)

    bootstrap_rows = []
    for dataset, root in BOOTSTRAP_ROOTS.items():
        bootstrap_rows.extend(_collect_bootstrap_rows(dataset, root))
    _write_json_csv(OUT_ROOT / "odd_hew_bootstrap_deltas", bootstrap_rows)

    importance_rows = []
    for dataset in ["sciq_online", "halueval_qa_online"]:
        path = Path("outputs/analysis/feature_importance") / dataset / "online_scalar_trajectory_v2" / "group_importance.json"
        if path.exists():
            for row in json.loads(path.read_text(encoding="utf-8")):
                payload = dict(row)
                payload["dataset"] = dataset
                payload["method"] = "online_scalar_trajectory_v2"
                importance_rows.append(payload)
    _write_json_csv(OUT_ROOT / "odd_hew_group_importance", importance_rows)

    strict_rows = []
    for dataset, settings in STRICT_DATASETS.items():
        for setting, root in settings.items():
            strict_rows.extend(_collect_strict_result_rows(dataset=dataset, setting=setting, root=root))
    _write_json_csv(OUT_ROOT / "strict_main_results", strict_rows)

    strict_bootstrap_rows = []
    for dataset, settings in STRICT_BOOTSTRAP_ROOTS.items():
        for setting, root in settings.items():
            strict_bootstrap_rows.extend(_collect_strict_bootstrap_rows(dataset=dataset, setting=setting, root=root))
    _write_json_csv(OUT_ROOT / "strict_bootstrap_deltas", strict_bootstrap_rows)

    empty_rows = []
    for dataset, settings in EMPTY_DIAGNOSTICS.items():
        for setting, path in settings.items():
            empty_rows.extend(_collect_empty_diagnostic_rows(dataset=dataset, setting=setting, path=path))
    _write_json_csv(OUT_ROOT / "empty_output_diagnostics", empty_rows)

    qwen2_rows = []
    for dataset, root in QWEN2_RESULTS.items():
        for row in _collect_result_rows(dataset, root):
            row["model"] = "qwen2-7b-instruct"
            qwen2_rows.append(row)
    _write_json_csv(OUT_ROOT / "qwen2_model_generalization_results", qwen2_rows)

    mistral_rows = []
    for dataset, root in MISTRAL_RESULTS.items():
        for row in _collect_result_rows(dataset, root):
            row["model"] = "mistral-7b-instruct-v0.3"
            mistral_rows.append(row)
    _write_json_csv(OUT_ROOT / "mistral_model_generalization_results", mistral_rows)

    qwen2_bootstrap_rows = []
    for dataset, root in QWEN2_BOOTSTRAP_ROOTS.items():
        for row in _collect_bootstrap_rows(dataset, root):
            row["model"] = "qwen2-7b-instruct"
            qwen2_bootstrap_rows.append(row)
    _write_json_csv(OUT_ROOT / "qwen2_model_generalization_bootstrap_deltas", qwen2_bootstrap_rows)

    mistral_bootstrap_rows = []
    for dataset, root in MISTRAL_BOOTSTRAP_ROOTS.items():
        for row in _collect_bootstrap_rows(dataset, root):
            row["model"] = "mistral-7b-instruct-v0.3"
            mistral_bootstrap_rows.append(row)
    _write_json_csv(OUT_ROOT / "mistral_model_generalization_bootstrap_deltas", mistral_bootstrap_rows)

    qwen2_external_rows = []
    for dataset, path in QWEN2_EXTERNAL_BASELINES.items():
        qwen2_external_rows.extend(_collect_external_baseline_rows(model="qwen2-7b-instruct", dataset=dataset, path=path))
    _write_json_csv(OUT_ROOT / "qwen2_external_baselines", qwen2_external_rows)

    low_confidence_rows = []
    for (model, dataset, setting), path in LOW_CONFIDENCE_TRIGGER_BASELINES.items():
        low_confidence_rows.extend(_collect_external_baseline_rows(model=model, dataset=dataset, path=path, setting=setting))
    _write_json_csv(OUT_ROOT / "low_confidence_trigger_baselines", low_confidence_rows)

    hidden_rows = []
    for (model, dataset), root in MIND_STYLE_HIDDEN_RESULTS.items():
        for row in _collect_result_rows(dataset, root):
            row["model"] = model
            row["baseline_family"] = "mind_style_hidden_summary_probe"
            hidden_rows.append(row)
    _write_json_csv(OUT_ROOT / "mind_style_hidden_baselines", hidden_rows)

    hidden_bootstrap_rows = []
    for (model, dataset), root in MIND_STYLE_HIDDEN_BOOTSTRAP_ROOTS.items():
        for row in _collect_bootstrap_rows(dataset, root):
            row["model"] = model
            row["baseline_family"] = "mind_style_hidden_summary_probe"
            hidden_bootstrap_rows.append(row)
    _write_json_csv(OUT_ROOT / "mind_style_hidden_bootstrap_deltas", hidden_bootstrap_rows)

    horizon_sweep_rows = []
    for (model, dataset), path in HORIZON_SWEEP_SUMMARIES.items():
        horizon_sweep_rows.extend(_collect_horizon_sweep_rows(model=model, dataset=dataset, path=path))
    _write_json_csv(OUT_ROOT / "horizon_training_sweep", horizon_sweep_rows)

    full_answer_uncertainty_rows = []
    for (model, dataset), path in FULL_ANSWER_UNCERTAINTY_BASELINES.items():
        full_answer_uncertainty_rows.extend(_collect_full_answer_uncertainty_rows(model=model, dataset=dataset, path=path))
    _write_json_csv(OUT_ROOT / "full_answer_uncertainty_baselines", full_answer_uncertainty_rows)

    decision_rows = _build_method_decision_rows(
        llama2_rows=main_rows,
        qwen2_rows=qwen2_rows + mistral_rows,
        hidden_rows=hidden_rows,
        low_confidence_rows=low_confidence_rows,
    )
    _write_json_csv(OUT_ROOT / "method_decision_matrix", decision_rows)

    full_answer_uncertainty_comparison_rows = _build_full_answer_uncertainty_comparison_rows(
        decision_rows=decision_rows,
        full_answer_uncertainty_rows=full_answer_uncertainty_rows,
    )
    _write_json_csv(OUT_ROOT / "full_answer_uncertainty_comparison", full_answer_uncertainty_comparison_rows)

    full_answer_uncertainty_bootstrap_rows = _collect_full_answer_uncertainty_bootstrap_rows(
        FULL_ANSWER_UNCERTAINTY_BOOTSTRAP_ROOT
    )
    _write_json_csv(OUT_ROOT / "full_answer_uncertainty_bootstrap_deltas", full_answer_uncertainty_bootstrap_rows)

    low_confidence_bootstrap_rows = _collect_low_confidence_trigger_bootstrap_rows(
        LOW_CONFIDENCE_TRIGGER_BOOTSTRAP_ROOT
    )
    _write_json_csv(OUT_ROOT / "low_confidence_trigger_bootstrap_deltas", low_confidence_bootstrap_rows)

    alert_rows = _build_alert_calibration_rows(low_confidence_rows=low_confidence_rows)
    _write_json_csv(OUT_ROOT / "alert_calibration_comparison", alert_rows)

    paper_table_1 = _build_paper_table_1_main_results(
        decision_rows=decision_rows,
        full_answer_uncertainty_rows=full_answer_uncertainty_rows,
    )
    _write_json_csv(OUT_ROOT / "paper_table_1_main_results", paper_table_1)

    paper_table_2 = _build_paper_table_2_method_ablation(decision_rows=decision_rows)
    _write_json_csv(OUT_ROOT / "paper_table_2_method_ablation", paper_table_2)

    paper_table_3 = _build_paper_table_3_bootstrap_evidence(
        low_confidence_rows=low_confidence_bootstrap_rows,
        hidden_rows=hidden_bootstrap_rows,
        full_answer_rows=full_answer_uncertainty_bootstrap_rows,
    )
    _write_json_csv(OUT_ROOT / "paper_table_3_bootstrap_evidence", paper_table_3)

    paper_table_4 = _build_paper_table_4_alert_calibration(alert_rows=alert_rows)
    _write_json_csv(OUT_ROOT / "paper_table_4_alert_calibration", paper_table_4)

    appendix_rows = _build_appendix_boundary_rows(
        strict_rows=strict_rows,
        full_answer_rows=full_answer_uncertainty_comparison_rows,
    )
    _write_json_csv(OUT_ROOT / "appendix_boundary_and_risks", appendix_rows)

    audit_gate_rows = _build_human_audit_gate_rows()
    _write_json_csv(OUT_ROOT / "human_audit_gate", audit_gate_rows)
    return 0


def _collect_result_rows(dataset: str, root: Path) -> list[dict[str, Any]]:
    rows = []
    if not root.exists():
        return rows
    for result_path in sorted(root.glob("*/answer_level.json")):
        method = result_path.parent.name
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        row = {
            "dataset": dataset,
            "method": method,
            "num_answers": payload.get("num_answers"),
            "feature_dim": payload.get("feature_dim"),
            "answer_last_auroc": _metric(payload, ["answer_level", "last", "auroc"]),
            "answer_last_auprc": _metric(payload, ["answer_level", "last", "auprc"]),
            "answer_mean_auroc": _metric(payload, ["answer_level", "mean", "auroc"]),
            "answer_top3_auroc": _metric(payload, ["answer_level", "top3_mean", "auroc"]),
            "answer_top3_auprc": _metric(payload, ["answer_level", "top3_mean", "auprc"]),
            "early25_top3_auroc": _metric(payload, ["early_warning", "0.25", "top3_mean", "auroc"]),
            "early25_top3_auprc": _metric(payload, ["early_warning", "0.25", "top3_mean", "auprc"]),
            "early50_top3_auroc": _metric(payload, ["early_warning", "0.50", "top3_mean", "auroc"]),
            "early75_top3_auroc": _metric(payload, ["early_warning", "0.75", "top3_mean", "auroc"]),
            "alert25_fpr10_recall": _metric(payload, ["fixed_fpr_alerts", "0.25", "0.10", "alert_recall"]),
            "alert25_fpr10_precision": _metric(payload, ["fixed_fpr_alerts", "0.25", "0.10", "alert_precision"]),
            "alert25_fpr10_empirical_fpr": _metric(payload, ["fixed_fpr_alerts", "0.25", "0.10", "empirical_fpr"]),
            "alert25_fpr10_avg_prefix": _metric(payload, ["fixed_fpr_alerts", "0.25", "0.10", "avg_alert_prefix_fraction"]),
        }
        rows.append(row)
    return rows


def _build_paper_table_1_main_results(
    *,
    decision_rows: list[dict[str, Any]],
    full_answer_uncertainty_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build the paper-facing main result table for Lite/Probe and strongest baselines."""
    model_datasets = {
        "llama-2-7b-hf": ["halueval", "triviaqa", "sciq", "truthfulqa"],
        "qwen2-7b-instruct": ["halueval", "triviaqa", "sciq"],
        "mistral-7b-instruct-v0.3": ["halueval", "triviaqa"],
    }
    wanted = {
        "ODD-HEW-Lite",
        "ODD-HEW-Probe",
        "best low-confidence trigger at 25% horizon",
    }
    rows: list[dict[str, Any]] = []
    decision_by_key = {
        (str(row.get("model")), str(row.get("dataset")), str(row.get("method"))): row
        for row in decision_rows
    }
    full_answer_best = _best_full_answer_by_pair(full_answer_uncertainty_rows)
    for model, datasets in model_datasets.items():
        for dataset in datasets:
            for method in wanted:
                source = decision_by_key.get((model, dataset, method))
                if source is None:
                    rows.append(_missing_paper_row(model=model, dataset=dataset, method=method))
                    continue
                rows.append({
                    "model": model,
                    "dataset": dataset,
                    "method": method,
                    "method_group": _paper_method_group(method),
                    "paper_role": source.get("paper_role"),
                    "status": "available",
                    "num_answers": source.get("num_answers"),
                    "answer_top3_auroc": source.get("answer_top3_auroc") or source.get("low_confidence_horizon_auroc"),
                    "early25_top3_auroc": source.get("early25_top3_auroc") or source.get("low_confidence_horizon_auroc"),
                    "alert25_fpr10_recall": source.get("alert25_fpr10_recall"),
                    "alert25_fpr10_empirical_fpr": source.get("alert25_fpr10_empirical_fpr"),
                    "alert25_fpr10_avg_prefix": source.get("alert25_fpr10_avg_prefix"),
                    "interpretation": _main_table_interpretation(model=model, dataset=dataset, method=method),
                })
            best_full = full_answer_best.get((model, dataset))
            if best_full is None:
                rows.append(_missing_paper_row(
                    model=model,
                    dataset=dataset,
                    method="best complete-answer uncertainty baseline",
                    method_group="post_hoc_full_answer_uncertainty",
                ))
            else:
                rows.append({
                    "model": model,
                    "dataset": dataset,
                    "method": f"best complete-answer uncertainty: {best_full.get('baseline')}",
                    "method_group": "post_hoc_full_answer_uncertainty",
                    "paper_role": "strong post-hoc pressure baseline, not an early-warning method",
                    "status": "available",
                    "num_answers": best_full.get("num_answers"),
                    "answer_top3_auroc": best_full.get("auroc"),
                    "answer_top3_auprc": best_full.get("auprc"),
                    "early25_top3_auroc": None,
                    "alert25_fpr10_recall": None,
                    "alert25_fpr10_empirical_fpr": None,
                    "alert25_fpr10_avg_prefix": None,
                    "interpretation": "post-hoc baseline: uses the completed answer and should not be described as early warning",
                })
    return rows


def _build_paper_table_2_method_ablation(*, decision_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build the unified method ablation table with plain-language method definitions."""
    method_order = {
        "length/progress-only baseline": 10,
        "current-decoding-state baseline": 20,
        "trajectory-dynamics-only baseline": 30,
        "ODD-HEW-Lite": 40,
        "MIND-style hidden summaries only": 50,
        "MIND-style hidden + current decoding state": 60,
        "ODD-HEW-Probe": 70,
    }
    rows = []
    for row in decision_rows:
        method = str(row.get("method"))
        if method not in method_order:
            continue
        rows.append({
            "model": row.get("model"),
            "dataset": row.get("dataset"),
            "method": method,
            "method_order": method_order[method],
            "plain_language_definition": _plain_method_definition(method),
            "status": "available",
            "num_answers": row.get("num_answers"),
            "answer_top3_auroc": row.get("answer_top3_auroc"),
            "early25_top3_auroc": row.get("early25_top3_auroc"),
            "alert25_fpr10_recall": row.get("alert25_fpr10_recall"),
            "alert25_fpr10_empirical_fpr": row.get("alert25_fpr10_empirical_fpr"),
            "paper_role": row.get("paper_role"),
        })
    return sorted(rows, key=lambda row: (str(row.get("model")), str(row.get("dataset")), int(row.get("method_order") or 0)))


def _build_paper_table_3_bootstrap_evidence(
    *,
    low_confidence_rows: list[dict[str, Any]],
    hidden_rows: list[dict[str, Any]],
    full_answer_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Collect the key paired grouped bootstrap comparisons used for paper claims."""
    rows: list[dict[str, Any]] = []
    for row in low_confidence_rows:
        horizon = row.get("horizon") or "0.25"
        rows.append({
            "comparison_family": "online low-confidence trigger",
            "model": row.get("model"),
            "dataset": row.get("dataset"),
            "candidate_method": row.get("method"),
            "baseline_method": row.get("low_confidence_trigger") or row.get("status"),
            "metric": f"early{horizon} AUROC",
            "delta_auroc": row.get("early_horizon_delta_auroc"),
            "ci_low": row.get("early_horizon_delta_ci_low"),
            "ci_high": row.get("early_horizon_delta_ci_high"),
            "bootstrap_p": row.get("early_horizon_two_sided_bootstrap_p"),
            "ci_excludes_zero": _ci_excludes_zero(row.get("early_horizon_delta_ci_low"), row.get("early_horizon_delta_ci_high")),
            "resample_group": row.get("resample_group"),
            "paper_interpretation": (
                _delta_interpretation(row.get("early_horizon_delta_ci_low"), row.get("early_horizon_delta_ci_high"))
                if row.get("status") == "available"
                else f"missing evidence: {row.get('status')}"
            ),
        })
    for row in hidden_rows:
        comparison = str(row.get("comparison"))
        if "online_hidden_plus_scalar_vs_online_hidden_plus_odd_hew" not in comparison:
            continue
        rows.append({
            "comparison_family": "hidden-state probe",
            "model": row.get("model"),
            "dataset": row.get("dataset"),
            "candidate_method": "ODD-HEW-Probe",
            "baseline_method": "hidden summary + current decoding state",
            "metric": "answer top3 AUROC",
            "delta_auroc": row.get("answer_top3_delta_auroc"),
            "ci_low": row.get("answer_top3_delta_ci_low"),
            "ci_high": row.get("answer_top3_delta_ci_high"),
            "bootstrap_p": row.get("answer_top3_two_sided_bootstrap_p"),
            "ci_excludes_zero": _ci_excludes_zero(row.get("answer_top3_delta_ci_low"), row.get("answer_top3_delta_ci_high")),
            "resample_group": row.get("resample_group"),
            "paper_interpretation": _delta_interpretation(row.get("answer_top3_delta_ci_low"), row.get("answer_top3_delta_ci_high")),
        })
    for row in full_answer_rows:
        if row.get("status") != "available":
            continue
        rows.append({
            "comparison_family": "post-hoc complete-answer uncertainty",
            "model": row.get("model"),
            "dataset": row.get("dataset"),
            "candidate_method": row.get("method"),
            "baseline_method": row.get("external_baseline"),
            "metric": "answer top3 AUROC",
            "delta_auroc": row.get("answer_top3_delta_auroc"),
            "ci_low": row.get("answer_top3_delta_ci_low"),
            "ci_high": row.get("answer_top3_delta_ci_high"),
            "bootstrap_p": row.get("answer_top3_two_sided_bootstrap_p"),
            "ci_excludes_zero": _ci_excludes_zero(row.get("answer_top3_delta_ci_low"), row.get("answer_top3_delta_ci_high")),
            "resample_group": row.get("resample_group"),
            "paper_interpretation": _delta_interpretation(row.get("answer_top3_delta_ci_low"), row.get("answer_top3_delta_ci_high")),
            "comparison_note": "complete-answer uncertainty is post-hoc and not an early-warning method",
        })
    return sorted(rows, key=lambda row: (str(row.get("comparison_family")), str(row.get("model")), str(row.get("dataset")), str(row.get("candidate_method"))))


def _build_paper_table_4_alert_calibration(*, alert_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    wanted = {
        "ODD-HEW-Lite",
        "ODD-HEW-Probe",
        "hidden + current decoding state",
        "best low-confidence trigger by recall",
        "best calibrated low-confidence trigger",
    }
    for row in alert_rows:
        if str(row.get("target_fpr")) != "0.10" or row.get("method") not in wanted:
            continue
        empirical_fpr = _as_float(row.get("empirical_fpr"))
        rows.append({
            "model": row.get("model"),
            "dataset": row.get("dataset"),
            "method": row.get("method"),
            "method_key": row.get("method_key"),
            "status": row.get("status"),
            "target_fpr": row.get("target_fpr"),
            "alert_recall": row.get("alert_recall"),
            "alert_precision": row.get("alert_precision"),
            "empirical_fpr": row.get("empirical_fpr"),
            "avg_alert_prefix_fraction": row.get("avg_alert_prefix_fraction"),
            "calibration_ok_150pct": _calibration_ok(row.get("empirical_fpr"), row.get("target_fpr")),
            "calibration_note": _calibration_note(empirical_fpr),
        })
    return sorted(rows, key=lambda row: (str(row.get("model")), str(row.get("dataset")), str(row.get("method"))))


def _build_appendix_boundary_rows(
    *,
    strict_rows: list[dict[str, Any]],
    full_answer_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in strict_rows:
        if row.get("method") != "online_scalar_trajectory_v2_no_length":
            continue
        rows.append({
            "boundary_type": "non-empty strict control",
            "model": "llama-2-7b-hf",
            "dataset": row.get("dataset"),
            "setting": row.get("setting"),
            "status": row.get("status"),
            "finding": "keeps all non-empty answers and removes empty-output shortcut",
            "num_answers": row.get("num_answers"),
            "positive_rate": row.get("positive_rate"),
            "answer_top3_auroc": row.get("answer_top3_auroc"),
            "early25_top3_auroc": row.get("early25_top3_auroc"),
        })
    for row in _read_csv(TRUTHFULQA_SLICE_TABLE):
        rows.append({
            "boundary_type": "TruthfulQA hard-case slice",
            "model": "llama-2-7b-hf",
            "dataset": "truthfulqa",
            "setting": row.get("slice"),
            "status": "available",
            "finding": "TruthfulQA is retained as boundary analysis, not the main performance pillar",
            "num_answers": row.get("num_answers"),
            "positive_rate": row.get("positive_rate"),
            "answer_top3_auroc": row.get("answer_top3_auroc"),
            "early25_top3_auroc": row.get("early25_top3_auroc"),
        })
    for row in _read_csv(QWEN2_SCIQ_SHUFFLE_SUMMARY):
        rows.append({
            "boundary_type": "Qwen2-SciQ shuffled-label risk",
            "model": "qwen2-7b-instruct",
            "dataset": "sciq",
            "setting": row.get("method"),
            "status": "available",
            "finding": "shuffled-label sweep remains unstable enough to keep Qwen2-SciQ out of main evidence",
            "shuffle_seed": row.get("seed"),
            "answer_top3_auroc": row.get("answer_top3_auroc"),
            "early25_top3_auroc": row.get("early25_top3_auroc"),
            "verdict": row.get("verdict"),
        })
    for row in full_answer_rows:
        dataset = str(row.get("dataset"))
        if dataset != "triviaqa":
            continue
        rows.append({
            "boundary_type": "TriviaQA post-hoc uncertainty pressure",
            "model": row.get("model"),
            "dataset": dataset,
            "setting": row.get("method"),
            "status": row.get("status"),
            "finding": "complete-answer uncertainty is strong on TriviaQA and must be framed as a post-hoc pressure baseline",
            "answer_top3_auroc": row.get("method_answer_top3_auroc"),
            "best_full_answer_baseline": row.get("best_full_answer_baseline"),
            "best_full_answer_auroc": row.get("best_full_answer_auroc"),
            "delta_method_minus_full_answer_auroc": row.get("delta_method_minus_full_answer_auroc"),
        })
    return rows


def _build_human_audit_gate_rows() -> list[dict[str, Any]]:
    summary = json.loads(AUDIT_SUMMARY_JSON.read_text(encoding="utf-8")) if AUDIT_SUMMARY_JSON.exists() else {}
    rows: list[dict[str, Any]] = []
    overall = dict(summary.get("overall", {}))
    agreement = _as_float(overall.get("agreement"))
    rows.append({
        "group_type": "overall",
        "group": "overall",
        "status": summary.get("status", "missing"),
        "total_rows": summary.get("total_rows"),
        "labeled_rows": summary.get("labeled_rows", 0),
        "unlabeled_rows": summary.get("unlabeled_rows"),
        "agreement": agreement,
        "passes_85_percent_gate": agreement is not None and agreement >= 0.85,
        "required_paper_wording": _audit_wording(agreement),
        "audit_csv": summary.get("audit_csv", "outputs/human_audit/odd_hew/odd_hew_human_audit_sample.csv"),
    })
    for dataset, payload in dict(summary.get("by_dataset", {})).items():
        dataset_agreement = _as_float(dict(payload).get("agreement"))
        rows.append({
            "group_type": "dataset",
            "group": dataset,
            "status": summary.get("status", "missing"),
            "labeled_rows": dict(payload).get("labeled_rows"),
            "agreement": dataset_agreement,
            "passes_85_percent_gate": dataset_agreement is not None and dataset_agreement >= 0.85,
            "required_paper_wording": _audit_wording(dataset_agreement),
        })
    if AUDIT_SAMPLE_SUMMARY.exists():
        for row in _read_csv(AUDIT_SAMPLE_SUMMARY):
            rows.append({
                "group_type": "audit_packet_source_group",
                "group": f"{row.get('model')}::{row.get('dataset')}",
                "status": "needs_human_labels",
                "available_rows": row.get("available_rows"),
                "sampled_rows": row.get("sampled_rows"),
                "api_correct_true": row.get("api_correct_true"),
                "api_correct_false": row.get("api_correct_false"),
                "required_paper_wording": "do not claim human-verified labels until this group is labeled",
            })
    return rows


def _collect_strict_result_rows(*, dataset: str, setting: str, root: Path) -> list[dict[str, Any]]:
    rows_by_method = {row["method"]: row for row in _collect_result_rows(dataset, root)}
    rows: list[dict[str, Any]] = []
    for method, description in STRICT_METHODS.items():
        base = rows_by_method.get(method)
        if base is None:
            rows.append(
                {
                    "dataset": dataset,
                    "setting": setting,
                    "method": method,
                    "method_description": description,
                    "status": "missing",
                }
            )
            continue
        payload = dict(base)
        payload["setting"] = setting
        payload["method_description"] = description
        payload["status"] = "available"
        payload["positive_rate"] = _positive_rate(root / method / "answer_level.json")
        rows.append(payload)
    return rows


def _collect_bootstrap_rows(dataset: str, root: Path) -> list[dict[str, Any]]:
    rows = []
    if not root.exists():
        return rows
    for path in sorted(root.glob("bootstrap_*_vs_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        comparison = path.stem.removeprefix("bootstrap_")
        rows.append(
            {
                "dataset": dataset,
                "comparison": comparison,
                "num_answers": payload.get("num_answers"),
                "resample_group": payload.get("resample_group"),
                "answer_top3_delta_auroc": _metric(payload, ["answer_level", "top3_mean", "metrics", "auroc", "delta"]),
                "answer_top3_delta_ci_low": _metric(payload, ["answer_level", "top3_mean", "metrics", "auroc", "delta_ci", "lower"]),
                "answer_top3_delta_ci_high": _metric(payload, ["answer_level", "top3_mean", "metrics", "auroc", "delta_ci", "upper"]),
                "early25_top3_delta_auroc": _metric(payload, ["early_warning", "0.25", "top3_mean", "metrics", "auroc", "delta"]),
                "early25_top3_delta_ci_low": _metric(payload, ["early_warning", "0.25", "top3_mean", "metrics", "auroc", "delta_ci", "lower"]),
                "early25_top3_delta_ci_high": _metric(payload, ["early_warning", "0.25", "top3_mean", "metrics", "auroc", "delta_ci", "upper"]),
            }
        )
    return rows


def _collect_strict_bootstrap_rows(*, dataset: str, setting: str, root: Path) -> list[dict[str, Any]]:
    rows = _collect_bootstrap_rows(dataset, root)
    for row in rows:
        row["setting"] = setting
    return rows


def _collect_empty_diagnostic_rows(*, dataset: str, setting: str, path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return [
            {
                "dataset": dataset,
                "setting": setting,
                "status": "missing",
                "diagnostic_only": True,
                "online_eligible": False,
            }
        ]
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for name, metrics in dict(payload.get("baselines", {})).items():
        rows.append(
            {
                "dataset": dataset,
                "setting": setting,
                "baseline": name,
                "status": "available",
                "diagnostic_only": bool(payload.get("diagnostic_only", True)),
                "online_eligible": bool(payload.get("online_eligible", False)),
                "num_answers": payload.get("num_answers"),
                "num_positive": payload.get("num_positive"),
                "num_negative": payload.get("num_negative"),
                "empty_answers": _metric(payload, ["answer_length_counts", "empty"]),
                "length_le_2_answers": _metric(payload, ["answer_length_counts", "length_le_2"]),
                "length_le_5_answers": _metric(payload, ["answer_length_counts", "length_le_5"]),
                "auroc": metrics.get("auroc"),
                "auprc": metrics.get("auprc"),
                "accuracy": metrics.get("accuracy"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "f1": metrics.get("f1"),
            }
        )
    return rows


def _collect_external_baseline_rows(*, model: str, dataset: str, path: Path, setting: str | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return [{"model": model, "dataset": dataset, "setting": setting, "status": "missing", "path": str(path)}]
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for name, baseline in dict(payload.get("baselines", {})).items():
        status = baseline.get("status")
        if status != "ok":
            rows.append({
                "model": model,
                "dataset": dataset,
                "setting": setting,
                "baseline": name,
                "status": status,
                "description": baseline.get("description"),
                "num_answers": payload.get("num_answers"),
                "num_positive": payload.get("num_positive"),
                "num_negative": payload.get("num_negative"),
            })
            continue
        for horizon, metrics in dict(baseline.get("answer_level", {})).items():
            row = {
                "model": model,
                "dataset": dataset,
                "setting": setting,
                "baseline": name,
                "status": status,
                "description": baseline.get("description"),
                "horizon": horizon,
                "num_answers": payload.get("num_answers"),
                "num_positive": payload.get("num_positive"),
                "num_negative": payload.get("num_negative"),
            }
            row.update(dict(metrics))
            rows.append(row)
        for horizon, fpr_map in dict(baseline.get("fixed_fpr_alerts", {})).items():
            for fpr, metrics in dict(fpr_map).items():
                row = {
                    "model": model,
                    "dataset": dataset,
                    "setting": setting,
                    "baseline": name,
                    "status": status,
                    "description": baseline.get("description"),
                    "horizon": horizon,
                    "fixed_fpr": fpr,
                    "num_answers": payload.get("num_answers"),
                    "num_positive": payload.get("num_positive"),
                    "num_negative": payload.get("num_negative"),
                    "row_type": "fixed_fpr_alert",
                }
                for key, value in dict(metrics).items():
                    row[key] = value
                rows.append(row)
    return rows


def _collect_horizon_sweep_rows(*, model: str, dataset: str, path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return [{"model": model, "dataset": dataset, "status": "missing", "path": str(path)}]
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for source in csv.DictReader(handle):
            row = {
                "model": model,
                "dataset": dataset,
                "status": "available",
                "path": str(path),
                "family": source.get("family"),
                "variant": source.get("variant"),
                "answer_top3_auroc": source.get("answer_top3_auroc"),
                "early25_top3_auroc": source.get("early25_top3_auroc"),
                "alert25_fpr10_recall": source.get("alert25_fpr10_recall"),
                "alert25_fpr10_empirical_fpr": source.get("alert25_fpr10_empirical_fpr"),
                "alert25_fpr10_avg_prefix": source.get("alert25_fpr10_avg_prefix"),
            }
            row["paper_decision"] = _horizon_sweep_decision(row)
            rows.append(row)
    return rows


def _collect_full_answer_uncertainty_rows(*, model: str, dataset: str, path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return [{"model": model, "dataset": dataset, "status": "missing", "path": str(path)}]
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for baseline, baseline_payload in dict(payload.get("baselines", {})).items():
        if not str(baseline).startswith("complete_answer_"):
            continue
        status = baseline_payload.get("status")
        metrics = dict(baseline_payload.get("answer_level", {})).get("1.00", {})
        rows.append({
            "model": model,
            "dataset": dataset,
            "baseline": baseline,
            "status": status,
            "path": str(path),
            "description": baseline_payload.get("description"),
            "num_answers": payload.get("num_answers"),
            "num_positive": payload.get("num_positive"),
            "num_negative": payload.get("num_negative"),
            "horizon": "1.00",
            "auroc": metrics.get("auroc"),
            "auprc": metrics.get("auprc"),
            "accuracy": metrics.get("accuracy"),
            "f1": metrics.get("f1"),
            "precision": metrics.get("precision"),
            "recall": metrics.get("recall"),
            "paper_role": "post-hoc full-answer uncertainty baseline",
        })
    return rows


def _build_full_answer_uncertainty_comparison_rows(
    *,
    decision_rows: list[dict[str, Any]],
    full_answer_uncertainty_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    best_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for row in full_answer_uncertainty_rows:
        if row.get("status") != "ok":
            continue
        key = (str(row.get("model")), str(row.get("dataset")))
        value = _as_float(row.get("auroc"))
        if value is None:
            continue
        current = best_by_pair.get(key)
        if current is None or value > float(current["auroc"]):
            best_by_pair[key] = row

    rows: list[dict[str, Any]] = []
    wanted_methods = {"ODD-HEW-Lite", "ODD-HEW-Probe", "MIND-style hidden + current decoding state"}
    for row in decision_rows:
        method = str(row.get("method"))
        if method not in wanted_methods:
            continue
        key = (str(row.get("model")), str(row.get("dataset")))
        best = best_by_pair.get(key)
        method_auroc = _as_float(row.get("answer_top3_auroc"))
        if best is None:
            rows.append({
                "model": key[0],
                "dataset": key[1],
                "method": method,
                "status": "missing_full_answer_baseline",
                "method_answer_top3_auroc": method_auroc,
            })
            continue
        best_auroc = _as_float(best.get("auroc"))
        delta = None if method_auroc is None or best_auroc is None else float(method_auroc - best_auroc)
        rows.append({
            "model": key[0],
            "dataset": key[1],
            "method": method,
            "status": "available",
            "method_answer_top3_auroc": method_auroc,
            "method_early25_top3_auroc": row.get("early25_top3_auroc"),
            "best_full_answer_baseline": best.get("baseline"),
            "best_full_answer_auroc": best_auroc,
            "best_full_answer_auprc": best.get("auprc"),
            "delta_method_minus_full_answer_auroc": delta,
            "method_beats_full_answer": None if delta is None else bool(delta > 0),
            "comparison_note": "Full-answer baseline is post-hoc; ODD-HEW metrics are online detector answer-level Top3.",
        })
    return rows


def _collect_full_answer_uncertainty_bootstrap_rows(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not root.exists():
        return rows
    for path in sorted(root.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "available":
            rows.append({
                "model": payload.get("model"),
                "dataset": payload.get("dataset"),
                "method": payload.get("method"),
                "method_key": payload.get("method_key"),
                "status": payload.get("status"),
                "path": str(path),
            })
            continue
        auroc = _metric(payload, ["comparison", "metrics", "auroc"])
        auprc = _metric(payload, ["comparison", "metrics", "auprc"])
        early_auroc = _metric(payload, ["early25_candidate_vs_complete_answer", "metrics", "auroc"])
        rows.append({
            "model": payload.get("model"),
            "dataset": payload.get("dataset"),
            "method": payload.get("method"),
            "method_key": payload.get("method_key"),
            "status": payload.get("status"),
            "path": str(path),
            "external_baseline": payload.get("external_baseline"),
            "num_answers": payload.get("num_answers"),
            "num_positive": payload.get("num_positive"),
            "num_negative": payload.get("num_negative"),
            "num_resamples": payload.get("num_resamples"),
            "resample_group": payload.get("resample_group"),
            "answer_top3_baseline_auroc": _metric(auroc, ["baseline"]),
            "answer_top3_candidate_auroc": _metric(auroc, ["candidate"]),
            "answer_top3_delta_auroc": _metric(auroc, ["delta"]),
            "answer_top3_delta_ci_low": _metric(auroc, ["delta_ci", "lower"]),
            "answer_top3_delta_ci_high": _metric(auroc, ["delta_ci", "upper"]),
            "answer_top3_prob_delta_gt_0": _metric(auroc, ["prob_delta_gt_0"]),
            "answer_top3_two_sided_bootstrap_p": _metric(auroc, ["two_sided_bootstrap_p"]),
            "answer_top3_delta_auprc": _metric(auprc, ["delta"]),
            "early25_top3_candidate_auroc": _metric(early_auroc, ["candidate"]),
            "early25_vs_complete_answer_delta_auroc": _metric(early_auroc, ["delta"]),
            "early25_vs_complete_answer_delta_ci_low": _metric(early_auroc, ["delta_ci", "lower"]),
            "early25_vs_complete_answer_delta_ci_high": _metric(early_auroc, ["delta_ci", "upper"]),
            "comparison_note": payload.get("note"),
        })
    return rows


def _collect_low_confidence_trigger_bootstrap_rows(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not root.exists():
        return rows
    for path in sorted(root.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "available":
            rows.append({
                "model": payload.get("model"),
                "dataset": payload.get("dataset"),
                "method": payload.get("method"),
                "method_key": payload.get("method_key"),
                "status": payload.get("status"),
                "path": str(path),
            })
            continue
        early_auroc = _metric(payload, ["early_horizon_comparison", "metrics", "auroc"])
        answer_auroc = _metric(payload, ["answer_top3_comparison", "metrics", "auroc"])
        rows.append({
            "model": payload.get("model"),
            "dataset": payload.get("dataset"),
            "method": payload.get("method"),
            "method_key": payload.get("method_key"),
            "status": payload.get("status"),
            "path": str(path),
            "low_confidence_trigger": payload.get("low_confidence_trigger"),
            "horizon": payload.get("horizon"),
            "num_answers": payload.get("num_answers"),
            "num_positive": payload.get("num_positive"),
            "num_negative": payload.get("num_negative"),
            "num_resamples": payload.get("num_resamples"),
            "resample_group": payload.get("resample_group"),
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
            "comparison_note": payload.get("note"),
        })
    return rows


def _horizon_sweep_decision(row: dict[str, Any]) -> str:
    family = str(row.get("family"))
    variant = str(row.get("variant"))
    if family == "lite_no_length" and "max" in variant:
        return "analysis only: higher recall but calibration can drift"
    if family == "lite_no_length" and variant in {"default_mean", "early_heavy_mean"}:
        return "recommended Lite setting"
    if family == "probe" and variant in {"early_heavy_max", "alert_rank_w005"}:
        return "candidate tuned Probe setting"
    if family == "probe" and variant == "default_mean":
        return "default Probe reference"
    return "supporting sweep variant"


def _build_method_decision_rows(
    *,
    llama2_rows: list[dict[str, Any]],
    qwen2_rows: list[dict[str, Any]],
    hidden_rows: list[dict[str, Any]],
    low_confidence_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build a compact decision table comparing Lite, Probe, hidden probes, and low-confidence triggers."""
    rows: list[dict[str, Any]] = []
    standard_rows: list[dict[str, Any]] = []
    for row in llama2_rows:
        payload = dict(row)
        payload["model"] = "llama-2-7b-hf"
        standard_rows.append(payload)
    standard_rows.extend(dict(row) for row in qwen2_rows)

    pairs = sorted(
        {
            (str(row.get("model")), str(row.get("dataset")))
            for row in standard_rows + hidden_rows + low_confidence_rows
            if row.get("model") and row.get("dataset")
        }
    )
    for model, dataset in pairs:
        if dataset.endswith("_non_empty"):
            continue
        rows.extend(_decision_standard_rows(model=model, dataset=dataset, standard_rows=standard_rows))
        rows.extend(_decision_hidden_rows(model=model, dataset=dataset, hidden_rows=hidden_rows))
        rows.extend(_decision_low_confidence_rows(model=model, dataset=dataset, low_confidence_rows=low_confidence_rows))
    for row in rows:
        row["paper_role"] = _paper_role(row)
    return rows


def _build_alert_calibration_rows(*, low_confidence_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare fixed-FPR alert behavior for Lite, Probe, and low-confidence triggers."""
    rows: list[dict[str, Any]] = []
    pairs = [
        ("llama-2-7b-hf", "halueval"),
        ("llama-2-7b-hf", "triviaqa"),
        ("llama-2-7b-hf", "truthfulqa"),
        ("qwen2-7b-instruct", "halueval"),
        ("qwen2-7b-instruct", "triviaqa"),
        ("mistral-7b-instruct-v0.3", "halueval"),
        ("mistral-7b-instruct-v0.3", "triviaqa"),
    ]
    target_fprs = ["0.05", "0.10", "0.20"]
    for model, dataset in pairs:
        lite_path = _standard_result_root(model=model, dataset=dataset) / "online_scalar_trajectory_v2_no_length" / "answer_level.json"
        probe_path = MIND_STYLE_HIDDEN_RESULTS.get((model, dataset), Path()) / "online_hidden_plus_odd_hew" / "answer_level.json"
        hidden_scalar_path = MIND_STYLE_HIDDEN_RESULTS.get((model, dataset), Path()) / "online_hidden_plus_scalar" / "answer_level.json"
        for fpr in target_fprs:
            rows.extend([
                _alert_row_from_result(
                    model=model,
                    dataset=dataset,
                    method="ODD-HEW-Lite",
                    method_key="online_scalar_trajectory_v2_no_length",
                    method_family="odd_hew_lite",
                    target_fpr=fpr,
                    path=lite_path,
                ),
                _alert_row_from_result(
                    model=model,
                    dataset=dataset,
                    method="ODD-HEW-Probe",
                    method_key="online_hidden_plus_odd_hew",
                    method_family="odd_hew_probe",
                    target_fpr=fpr,
                    path=probe_path,
                ),
                _alert_row_from_result(
                    model=model,
                    dataset=dataset,
                    method="hidden + current decoding state",
                    method_key="online_hidden_plus_scalar",
                    method_family="mind_style_hidden_summary_probe",
                    target_fpr=fpr,
                    path=hidden_scalar_path,
                ),
            ])
            best_trigger = _best_low_confidence_alert(
                model=model,
                dataset=dataset,
                target_fpr=fpr,
                low_confidence_rows=low_confidence_rows,
            )
            if best_trigger is None:
                rows.append({
                    "model": model,
                    "dataset": dataset,
                    "method": "best low-confidence trigger",
                    "method_family": "low_confidence_trigger",
                    "target_fpr": fpr,
                    "horizon": "0.25",
                    "status": "missing",
                })
            else:
                rows.append(_alert_row_from_low_confidence(
                    model=model,
                    dataset=dataset,
                    target_fpr=fpr,
                    method="best low-confidence trigger by recall",
                    source=best_trigger,
                ))
            best_calibrated_trigger = _best_low_confidence_alert(
                model=model,
                dataset=dataset,
                target_fpr=fpr,
                low_confidence_rows=low_confidence_rows,
                max_empirical_fpr=float(fpr) * 1.5,
            )
            if best_calibrated_trigger is None:
                rows.append({
                    "model": model,
                    "dataset": dataset,
                    "method": "best calibrated low-confidence trigger",
                    "method_family": "low_confidence_trigger",
                    "target_fpr": fpr,
                    "horizon": "0.25",
                    "status": "missing",
                    "calibration_constraint": "empirical_fpr <= 1.5 * target_fpr",
                })
            else:
                rows.append(_alert_row_from_low_confidence(
                    model=model,
                    dataset=dataset,
                    target_fpr=fpr,
                    method="best calibrated low-confidence trigger",
                    source=best_calibrated_trigger,
                    calibration_constraint="empirical_fpr <= 1.5 * target_fpr",
                ))
    return rows


def _standard_result_root(*, model: str, dataset: str) -> Path:
    if model == "qwen2-7b-instruct":
        return QWEN2_RESULTS.get(dataset, Path())
    if model == "mistral-7b-instruct-v0.3":
        return MISTRAL_RESULTS.get(dataset, Path())
    return RESULTS.get(dataset, Path())


def _alert_row_from_result(
    *,
    model: str,
    dataset: str,
    method: str,
    method_key: str,
    method_family: str,
    target_fpr: str,
    path: Path,
) -> dict[str, Any]:
    base = {
        "model": model,
        "dataset": dataset,
        "method": method,
        "method_key": method_key,
        "method_family": method_family,
        "target_fpr": target_fpr,
        "horizon": "0.25",
        "metric_source": "detector_fixed_fpr_alert",
        "path": str(path),
    }
    if not path.exists():
        base["status"] = "missing"
        return base
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = _metric(payload, ["fixed_fpr_alerts", "0.25", target_fpr])
    if not isinstance(metrics, dict):
        base["status"] = "missing_alert_metrics"
        return base
    base.update({
        "status": "available",
        "num_answers": payload.get("num_answers"),
        "num_positive": _metric(metrics, ["num_positive"]),
        "num_negative": _metric(metrics, ["num_negative"]),
        "alert_recall": metrics.get("alert_recall"),
        "alert_precision": metrics.get("alert_precision"),
        "empirical_fpr": metrics.get("empirical_fpr"),
        "calibration_empirical_fpr": metrics.get("calibration_empirical_fpr"),
        "avg_alert_prefix_fraction": metrics.get("avg_alert_prefix_fraction"),
        "avg_lead_fraction": metrics.get("avg_lead_fraction"),
        "threshold_source": metrics.get("threshold_source"),
    })
    return base


def _best_low_confidence_alert(
    *,
    model: str,
    dataset: str,
    target_fpr: str,
    low_confidence_rows: list[dict[str, Any]],
    max_empirical_fpr: float | None = None,
) -> dict[str, Any] | None:
    candidates = [
        row for row in low_confidence_rows
        if str(row.get("model")) == model
        and str(row.get("dataset")) == dataset
        and str(row.get("setting")) in {"full", "None", ""}
        and str(row.get("status")) == "ok"
        and str(row.get("baseline", "")).startswith("low_confidence_")
        and str(row.get("row_type")) == "fixed_fpr_alert"
        and str(row.get("horizon")) == "0.25"
        and str(row.get("fixed_fpr")) == target_fpr
    ]
    if max_empirical_fpr is not None:
        filtered = []
        for row in candidates:
            try:
                empirical_fpr = float(row.get("empirical_fpr"))
            except (TypeError, ValueError):
                continue
            if empirical_fpr <= max_empirical_fpr:
                filtered.append(row)
        candidates = filtered
    return _best_numeric(candidates, "alert_recall")


def _alert_row_from_low_confidence(
    *,
    model: str,
    dataset: str,
    target_fpr: str,
    method: str,
    source: dict[str, Any],
    calibration_constraint: str | None = None,
) -> dict[str, Any]:
    return {
        "model": model,
        "dataset": dataset,
        "method": method,
        "method_key": source.get("baseline"),
        "method_family": "low_confidence_trigger",
        "target_fpr": target_fpr,
        "horizon": source.get("horizon"),
        "status": "available",
        "calibration_constraint": calibration_constraint,
        "metric_source": "trigger_fixed_fpr_alert",
        "num_answers": source.get("num_answers"),
        "num_positive": source.get("num_positive"),
        "num_negative": source.get("num_negative"),
        "alert_recall": source.get("alert_recall"),
        "alert_precision": source.get("alert_precision"),
        "empirical_fpr": source.get("empirical_fpr"),
        "calibration_empirical_fpr": source.get("calibration_empirical_fpr"),
        "avg_alert_prefix_fraction": source.get("avg_alert_prefix_fraction"),
        "avg_lead_fraction": source.get("avg_lead_fraction"),
        "threshold_source": source.get("threshold_source"),
        "description": source.get("description"),
    }


def _decision_standard_rows(*, model: str, dataset: str, standard_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    wanted = {
        "online_scalar_trajectory_v2_no_length": (
            "ODD-HEW-Lite",
            "current decoding state plus dynamic trajectory features, with length/progress removed",
        ),
        "online_scalar_trajectory_v2": (
            "ODD-HEW-Lite-with-length",
            "current decoding state plus dynamic trajectory features, including length/progress",
        ),
        "online_scalar_only": (
            "current-decoding-state baseline",
            "current token uncertainty and scalar decoding-state features without trajectory dynamics",
        ),
        "online_trajectory_v2_only": (
            "trajectory-dynamics-only baseline",
            "dynamic changes over generation without current scalar state",
        ),
        "online_length_only": (
            "length/progress-only baseline",
            "generated token count, step index, prefix fraction, and maximum generation length",
        ),
    }
    rows = []
    by_method = {
        str(row.get("method")): row
        for row in standard_rows
        if str(row.get("model")) == model and str(row.get("dataset")) == dataset
    }
    for method, (display, description) in wanted.items():
        source = by_method.get(method)
        if not source:
            continue
        rows.append(_decision_row_from_result(
            model=model,
            dataset=dataset,
            method=display,
            method_key=method,
            method_family="odd_hew_or_scalar_baseline",
            description=description,
            source=source,
        ))
    return rows


def _decision_hidden_rows(*, model: str, dataset: str, hidden_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    wanted = {
        "online_hidden_only": (
            "MIND-style hidden summaries only",
            "online hidden-state summary probe without decoding dynamics",
        ),
        "online_hidden_plus_scalar": (
            "MIND-style hidden + current decoding state",
            "hidden summaries plus current token uncertainty/scalar decoding state",
        ),
        "online_hidden_plus_odd_hew": (
            "ODD-HEW-Probe",
            "hidden summaries plus current decoding state and dynamic trajectory features",
        ),
    }
    rows = []
    by_method = {
        str(row.get("method")): row
        for row in hidden_rows
        if str(row.get("model")) == model and str(row.get("dataset")) == dataset
    }
    for method, (display, description) in wanted.items():
        source = by_method.get(method)
        if not source:
            continue
        rows.append(_decision_row_from_result(
            model=model,
            dataset=dataset,
            method=display,
            method_key=method,
            method_family="mind_style_hidden_summary_probe",
            description=description,
            source=source,
        ))
    return rows


def _decision_low_confidence_rows(*, model: str, dataset: str, low_confidence_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates = [
        row for row in low_confidence_rows
        if str(row.get("model")) == model
        and str(row.get("dataset")) == dataset
        and str(row.get("setting")) in {"full", "None", ""}
        and str(row.get("status")) == "ok"
        and str(row.get("baseline", "")).startswith("low_confidence_")
        and not row.get("row_type")
    ]
    rows = []
    early25 = _best_numeric([row for row in candidates if str(row.get("horizon")) == "0.25"], "auroc")
    if early25:
        rows.append(_decision_row_from_low_confidence(
            model=model,
            dataset=dataset,
            method="best low-confidence trigger at 25% horizon",
            method_key=str(early25.get("baseline")),
            description=str(early25.get("description") or "best low-confidence trigger using only the first 25% of prefixes"),
            source=early25,
        ))
    full = _best_numeric(candidates, "auroc")
    if full:
        rows.append(_decision_row_from_low_confidence(
            model=model,
            dataset=dataset,
            method="best low-confidence trigger at any horizon",
            method_key=str(full.get("baseline")),
            description=str(full.get("description") or "best low-confidence trigger across evaluated horizons"),
            source=full,
        ))
    return rows


def _decision_row_from_result(
    *,
    model: str,
    dataset: str,
    method: str,
    method_key: str,
    method_family: str,
    description: str,
    source: dict[str, Any],
) -> dict[str, Any]:
    return {
        "model": model,
        "dataset": dataset,
        "method": method,
        "method_key": method_key,
        "method_family": method_family,
        "description": description,
        "num_answers": source.get("num_answers"),
        "answer_last_auroc": source.get("answer_last_auroc"),
        "answer_top3_auroc": source.get("answer_top3_auroc"),
        "early25_top3_auroc": source.get("early25_top3_auroc"),
        "alert25_fpr10_recall": source.get("alert25_fpr10_recall"),
        "alert25_fpr10_empirical_fpr": source.get("alert25_fpr10_empirical_fpr"),
        "alert25_fpr10_avg_prefix": source.get("alert25_fpr10_avg_prefix"),
        "metric_compatibility_note": "detector answer-level metrics",
    }


def _decision_row_from_low_confidence(
    *,
    model: str,
    dataset: str,
    method: str,
    method_key: str,
    description: str,
    source: dict[str, Any],
) -> dict[str, Any]:
    return {
        "model": model,
        "dataset": dataset,
        "method": method,
        "method_key": method_key,
        "method_family": "low_confidence_trigger",
        "description": description,
        "num_answers": source.get("num_answers"),
        "low_confidence_horizon": source.get("horizon"),
        "low_confidence_horizon_auroc": source.get("auroc"),
        "low_confidence_horizon_auprc": source.get("auprc"),
        "metric_compatibility_note": "trigger horizon AUROC, not detector top3 aggregation",
    }


def _best_numeric(rows: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    best = None
    best_value = None
    for row in rows:
        try:
            value = float(row.get(key))
        except (TypeError, ValueError):
            continue
        if best_value is None or value > best_value:
            best = row
            best_value = value
    return best


def _paper_role(row: dict[str, Any]) -> str:
    method = str(row.get("method"))
    if method == "ODD-HEW-Lite":
        return "recommended lightweight main method"
    if method == "ODD-HEW-Probe":
        return "performance-oriented probe-enhanced method"
    if "low-confidence" in method:
        return "external online trigger baseline"
    if "hidden" in method or "MIND-style" in method:
        return "internal-state baseline"
    return "ablation or confound baseline"


def _best_full_answer_by_pair(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        auroc = _as_float(row.get("auroc"))
        if auroc is None:
            continue
        key = (str(row.get("model")), str(row.get("dataset")))
        current = best.get(key)
        if current is None or auroc > float(current.get("auroc")):
            best[key] = row
    return best


def _missing_paper_row(
    *,
    model: str,
    dataset: str,
    method: str,
    method_group: str | None = None,
) -> dict[str, Any]:
    return {
        "model": model,
        "dataset": dataset,
        "method": method,
        "method_group": method_group or _paper_method_group(method),
        "status": "missing",
        "interpretation": "missing result; keep explicit in paper-table artifacts instead of silently dropping",
    }


def _paper_method_group(method: str) -> str:
    if method == "ODD-HEW-Lite":
        return "lite_online_decoding_dynamics"
    if method == "ODD-HEW-Probe":
        return "probe_hidden_summary_fusion"
    if "low-confidence" in method:
        return "online_low_confidence_trigger"
    if "complete-answer" in method:
        return "post_hoc_full_answer_uncertainty"
    return "other"


def _main_table_interpretation(*, model: str, dataset: str, method: str) -> str:
    if method == "ODD-HEW-Lite":
        return "deployable no-length online early-warning method"
    if method == "ODD-HEW-Probe":
        if model == "qwen2-7b-instruct":
            return "probe-enhanced method; report Qwen2 gains cautiously because hidden+current can be close"
        return "probe-enhanced method; strongest performance setting on Llama2 main datasets"
    if "low-confidence" in method:
        return "A Stitch-style online trigger baseline; useful pressure baseline for early warning"
    if dataset == "triviaqa":
        return "TriviaQA is a pressure setting where uncertainty baselines are strong"
    return "main paper comparison row"


def _plain_method_definition(method: str) -> str:
    definitions = {
        "length/progress-only baseline": "uses only generated token count, current step index, prefix fraction, and maximum generation length",
        "current-decoding-state baseline": "uses current token uncertainty signals such as NLL, entropy, top1 probability, and top1-top2 margin",
        "trajectory-dynamics-only baseline": "uses changes over generation such as slopes, rolling statistics, spikes, confidence drops, cumulative values, and early aggregates",
        "ODD-HEW-Lite": "uses current decoding state plus trajectory dynamics, with length/progress variables removed",
        "MIND-style hidden summaries only": "uses online hidden-state summary features without decoding-state or trajectory features",
        "MIND-style hidden + current decoding state": "uses hidden-state summaries plus current token uncertainty/scalar decoding-state features",
        "ODD-HEW-Probe": "uses ODD-HEW-Lite plus hidden-state summary features",
    }
    return definitions.get(method, method)


def _ci_excludes_zero(low_value: Any, high_value: Any) -> bool | str:
    low = _as_float(low_value)
    high = _as_float(high_value)
    if low is None or high is None:
        return "missing"
    return bool(low > 0 or high < 0)


def _delta_interpretation(low_value: Any, high_value: Any) -> str:
    low = _as_float(low_value)
    high = _as_float(high_value)
    if low is None or high is None:
        return "missing CI; do not use as statistical claim"
    if low > 0:
        return "candidate significantly stronger"
    if high < 0:
        return "baseline significantly stronger"
    return "statistical tie or inconclusive"


def _calibration_note(empirical_fpr: float | None) -> str:
    if empirical_fpr is None:
        return "missing alert metrics"
    if empirical_fpr <= 0.15:
        return "close to nominal 10% FPR gate"
    if empirical_fpr <= 0.25:
        return "moderate FPR drift"
    return "large FPR drift; use as calibration failure evidence"


def _calibration_ok(empirical_fpr_value: Any, target_fpr_value: Any) -> bool | str:
    empirical_fpr = _as_float(empirical_fpr_value)
    target_fpr = _as_float(target_fpr_value)
    if empirical_fpr is None or target_fpr is None:
        return "missing"
    return bool(empirical_fpr <= target_fpr * 1.5)


def _audit_wording(agreement: float | None) -> str:
    if agreement is None:
        return "human audit incomplete; use LLM-judge-labeled hallucination risk"
    if agreement >= 0.85:
        return "LLM-judge labels with human audit support"
    return "LLM-judge-labeled hallucination risk; do not claim human-verified correctness"


def _positive_rate(result_path: Path) -> Any:
    if not result_path.exists():
        return None
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    counts = payload.get("answer_label_counts")
    if not isinstance(counts, dict):
        return None
    positive = counts.get("1", counts.get(1, counts.get("positive")))
    negative = counts.get("0", counts.get(0, counts.get("negative")))
    if positive is None or negative is None:
        return None
    total = float(positive) + float(negative)
    if total <= 0:
        return None
    return float(positive) / total


def _metric(payload: dict[str, Any], path: list[str]) -> Any:
    node: Any = payload
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _as_float(value: Any) -> float | None:
    try:
        if value in {None, ""}:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _write_json_csv(prefix: Path, rows: list[dict[str, Any]]) -> None:
    prefix.with_suffix(".json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    if not rows:
        prefix.with_suffix(".csv").write_text("", encoding="utf-8")
        return
    columns = sorted({key for row in rows for key in row})
    with prefix.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
