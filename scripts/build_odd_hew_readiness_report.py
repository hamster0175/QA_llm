#!/usr/bin/env python
"""Build a paper-readiness report from ODD-HEW evidence tables."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


TABLE_ROOT = Path("outputs/analysis/paper_tables")
REPORT_MD = Path("reports/odd_hew_submission_readiness.md")
REPORT_JSON = Path("outputs/analysis/paper_tables/submission_readiness.json")
AUDIT_SAMPLE_SUMMARY = Path("outputs/human_audit/odd_hew/audit_sample_summary.csv")
AUDIT_SUMMARY_JSON = Path("outputs/analysis/audit/odd_hew_human_audit_summary.json")


def main() -> int:
    tables = _table_inventory(TABLE_ROOT)
    decision_rows = _read_csv(TABLE_ROOT / "method_decision_matrix.csv")
    hidden_bootstrap = _read_csv(TABLE_ROOT / "mind_style_hidden_bootstrap_deltas.csv")
    alert_rows = _read_csv(TABLE_ROOT / "alert_calibration_comparison.csv")
    horizon_rows = _read_csv(TABLE_ROOT / "horizon_training_sweep.csv")
    strict_rows = _read_csv(TABLE_ROOT / "strict_main_results.csv")
    full_answer_uncertainty_rows = _read_csv(TABLE_ROOT / "full_answer_uncertainty_baselines.csv")
    full_answer_uncertainty_comparison_rows = _read_csv(TABLE_ROOT / "full_answer_uncertainty_comparison.csv")
    full_answer_uncertainty_bootstrap_rows = _read_csv(TABLE_ROOT / "full_answer_uncertainty_bootstrap_deltas.csv")
    low_confidence_bootstrap_rows = _read_csv(TABLE_ROOT / "low_confidence_trigger_bootstrap_deltas.csv")

    findings = {
        "table_inventory": tables,
        "main_result_summary": _main_result_summary(decision_rows),
        "probe_bootstrap_summary": _probe_bootstrap_summary(hidden_bootstrap),
        "alert_calibration_summary": _alert_calibration_summary(alert_rows),
        "horizon_sweep_summary": _horizon_sweep_summary(horizon_rows),
        "strict_table_summary": _strict_summary(strict_rows),
        "full_answer_uncertainty_summary": _full_answer_uncertainty_summary(full_answer_uncertainty_rows),
        "full_answer_uncertainty_comparison_summary": _full_answer_uncertainty_comparison_summary(
            full_answer_uncertainty_comparison_rows
        ),
        "full_answer_uncertainty_bootstrap_summary": _full_answer_uncertainty_bootstrap_summary(
            full_answer_uncertainty_bootstrap_rows
        ),
        "low_confidence_bootstrap_summary": _low_confidence_bootstrap_summary(low_confidence_bootstrap_rows),
        "human_audit_status": _human_audit_status(),
        "readiness": _readiness_decision(),
    }

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(findings, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text(_render_markdown(findings), encoding="utf-8")
    print(f"Wrote {REPORT_MD}")
    print(f"Wrote {REPORT_JSON}")
    return 0


def _table_inventory(root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(root.glob("*.csv")):
        data = _read_csv(path)
        missing = sum(1 for row in data if str(row.get("status", "")).lower() == "missing")
        rows.append({
            "table": path.name,
            "rows": len(data),
            "missing_rows": missing,
            "path": str(path),
        })
    return rows


def _main_result_summary(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    wanted = {"ODD-HEW-Lite", "ODD-HEW-Probe", "MIND-style hidden + current decoding state"}
    out = []
    for row in rows:
        if row.get("method") not in wanted:
            continue
        dataset = row.get("dataset")
        if dataset not in {"halueval", "triviaqa", "sciq"}:
            continue
        out.append({
            "model": row.get("model"),
            "dataset": dataset,
            "method": row.get("method"),
            "answer_top3_auroc": _float(row.get("answer_top3_auroc")),
            "early25_top3_auroc": _float(row.get("early25_top3_auroc")),
            "alert25_fpr10_recall": _float(row.get("alert25_fpr10_recall")),
            "alert25_fpr10_empirical_fpr": _float(row.get("alert25_fpr10_empirical_fpr")),
        })
    return sorted(out, key=lambda r: (str(r["model"]), str(r["dataset"]), str(r["method"])))


def _probe_bootstrap_summary(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        comparison = str(row.get("comparison"))
        if "online_hidden_plus_scalar_vs_online_hidden_plus_odd_hew" not in comparison:
            continue
        low = _float(row.get("answer_top3_delta_ci_low"))
        high = _float(row.get("answer_top3_delta_ci_high"))
        delta = _float(row.get("answer_top3_delta_auroc"))
        out.append({
            "model": row.get("model"),
            "dataset": row.get("dataset"),
            "comparison": comparison,
            "answer_top3_delta_auroc": delta,
            "answer_top3_delta_ci_low": low,
            "answer_top3_delta_ci_high": high,
            "ci_excludes_zero": low is not None and high is not None and (low > 0 or high < 0),
        })
    return sorted(out, key=lambda r: (str(r["model"]), str(r["dataset"])))


def _alert_calibration_summary(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        if row.get("target_fpr") != "0.10":
            continue
        method = row.get("method")
        if method not in {
            "ODD-HEW-Lite",
            "ODD-HEW-Probe",
            "hidden + current decoding state",
            "best low-confidence trigger by recall",
            "best calibrated low-confidence trigger",
        }:
            continue
        out.append({
            "model": row.get("model"),
            "dataset": row.get("dataset"),
            "method": method,
            "status": row.get("status"),
            "alert_recall": _float(row.get("alert_recall")),
            "empirical_fpr": _float(row.get("empirical_fpr")),
            "avg_alert_prefix_fraction": _float(row.get("avg_alert_prefix_fraction")),
            "calibration_ok": _calibration_ok(row.get("empirical_fpr"), row.get("target_fpr")),
        })
    return sorted(out, key=lambda r: (str(r["model"]), str(r["dataset"]), str(r["method"])))


def _horizon_sweep_summary(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    by_pair: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        by_pair.setdefault((str(row.get("model")), str(row.get("dataset"))), []).append(row)
    out = []
    for (model, dataset), group in sorted(by_pair.items()):
        best = max(group, key=lambda row: _float(row.get("answer_top3_auroc")) or float("-inf"))
        out.append({
            "model": model,
            "dataset": dataset,
            "best_family": best.get("family"),
            "best_variant": best.get("variant"),
            "answer_top3_auroc": _float(best.get("answer_top3_auroc")),
            "early25_top3_auroc": _float(best.get("early25_top3_auroc")),
            "alert25_fpr10_recall": _float(best.get("alert25_fpr10_recall")),
            "alert25_fpr10_empirical_fpr": _float(best.get("alert25_fpr10_empirical_fpr")),
            "paper_decision": best.get("paper_decision"),
        })
    return out


def _strict_summary(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        if row.get("method") != "online_scalar_trajectory_v2_no_length":
            continue
        out.append({
            "dataset": row.get("dataset"),
            "setting": row.get("setting"),
            "status": row.get("status"),
            "num_answers": _int(row.get("num_answers")),
            "positive_rate": _float(row.get("positive_rate")),
            "answer_top3_auroc": _float(row.get("answer_top3_auroc")),
            "early25_top3_auroc": _float(row.get("early25_top3_auroc")),
        })
    return sorted(out, key=lambda r: (str(r["dataset"]), str(r["setting"])))


def _full_answer_uncertainty_summary(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    by_pair: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        by_pair.setdefault((str(row.get("model")), str(row.get("dataset"))), []).append(row)
    out = []
    for (model, dataset), group in sorted(by_pair.items()):
        best = max(group, key=lambda row: _float(row.get("auroc")) or float("-inf"))
        out.append({
            "model": model,
            "dataset": dataset,
            "best_baseline": best.get("baseline"),
            "auroc": _float(best.get("auroc")),
            "auprc": _float(best.get("auprc")),
            "num_answers": _int(best.get("num_answers")),
        })
    return out


def _full_answer_uncertainty_comparison_summary(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    wanted = {"ODD-HEW-Lite", "ODD-HEW-Probe"}
    out = []
    for row in rows:
        if row.get("method") not in wanted:
            continue
        out.append({
            "model": row.get("model"),
            "dataset": row.get("dataset"),
            "method": row.get("method"),
            "method_answer_top3_auroc": _float(row.get("method_answer_top3_auroc")),
            "best_full_answer_baseline": row.get("best_full_answer_baseline"),
            "best_full_answer_auroc": _float(row.get("best_full_answer_auroc")),
            "delta_method_minus_full_answer_auroc": _float(row.get("delta_method_minus_full_answer_auroc")),
            "method_beats_full_answer": row.get("method_beats_full_answer"),
        })
    return sorted(out, key=lambda r: (str(r["model"]), str(r["dataset"]), str(r["method"])))


def _full_answer_uncertainty_bootstrap_summary(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        if row.get("status") != "available":
            continue
        low = _float(row.get("answer_top3_delta_ci_low"))
        high = _float(row.get("answer_top3_delta_ci_high"))
        out.append({
            "model": row.get("model"),
            "dataset": row.get("dataset"),
            "method": row.get("method"),
            "external_baseline": row.get("external_baseline"),
            "answer_top3_delta_auroc": _float(row.get("answer_top3_delta_auroc")),
            "answer_top3_delta_ci_low": low,
            "answer_top3_delta_ci_high": high,
            "two_sided_bootstrap_p": _float(row.get("answer_top3_two_sided_bootstrap_p")),
            "ci_excludes_zero": low is not None and high is not None and (low > 0 or high < 0),
        })
    return sorted(out, key=lambda r: (str(r["model"]), str(r["dataset"]), str(r["method"])))


def _low_confidence_bootstrap_summary(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        if row.get("status") != "available":
            continue
        low = _float(row.get("early_horizon_delta_ci_low"))
        high = _float(row.get("early_horizon_delta_ci_high"))
        out.append({
            "model": row.get("model"),
            "dataset": row.get("dataset"),
            "method": row.get("method"),
            "trigger": row.get("low_confidence_trigger"),
            "horizon": row.get("horizon"),
            "early_horizon_delta_auroc": _float(row.get("early_horizon_delta_auroc")),
            "early_horizon_delta_ci_low": low,
            "early_horizon_delta_ci_high": high,
            "two_sided_bootstrap_p": _float(row.get("early_horizon_two_sided_bootstrap_p")),
            "ci_excludes_zero": low is not None and high is not None and (low > 0 or high < 0),
        })
    return sorted(out, key=lambda r: (str(r["model"]), str(r["dataset"]), str(r["method"])))


def _readiness_decision() -> dict[str, Any]:
    return {
        "overall_status": "promising_but_not_submission_ready",
        "strongest_claim": (
            "In short factual QA, online decoding dynamics provide early warning signals; "
            "a lightweight no-length version is deployable, while hidden-summary Probe improves performance."
        ),
        "defensible_core": [
            "Llama2 HaluEval and TriviaQA support ODD-HEW-Probe over hidden+scalar with bootstrap CIs excluding zero.",
            "Lite no-length controls the length/progress confound on the main Llama2 datasets.",
            "Paired bootstrap shows ODD-HEW beats low-confidence triggers on the main Llama2 datasets and Qwen2-HaluEval Probe.",
            "Low-confidence triggers are strong but often less calibrated, especially on Llama2-HaluEval.",
            "Case studies show Probe catches fluent wrong answers missed by low-confidence triggers.",
            "Full-answer uncertainty baselines now have paired grouped bootstrap comparisons, so post-hoc logprob/entropy pressure points are visible and statistically quantified.",
        ],
        "remaining_submission_risks": [
            "Human audit packet is prepared, but no real human labels have been filled yet; DeepSeek labels remain the main target labels.",
            "Qwen2 Probe gains over hidden+scalar are positive but not statistically significant.",
            "Qwen2-TriviaQA remains a low-confidence-trigger pressure point; Lite loses to entropy triggering and Probe is only tied.",
            "On Llama2-TriviaQA and Qwen2-TriviaQA, full-answer uncertainty baselines are highly competitive; Probe mostly ties them while Lite can lose.",
            "TruthfulQA is weak and should stay as boundary analysis.",
            "The contribution should not be framed as a new loss function; horizon sweep is only a tuning result.",
        ],
        "next_best_experiments": [
            "Fill the prepared 300-row real human audit packet and rerun audit summary.",
            "Add one stronger semantic/self-consistency baseline if time permits.",
            "Use current case studies in the qualitative section, including failures.",
            "Keep Qwen2 results as cautious generalization evidence rather than universal dominance.",
        ],
    }


def _human_audit_status() -> dict[str, Any]:
    sample_rows = _read_csv(AUDIT_SAMPLE_SUMMARY)
    summary = json.loads(AUDIT_SUMMARY_JSON.read_text(encoding="utf-8")) if AUDIT_SUMMARY_JSON.exists() else {}
    return {
        "audit_packet_csv": "outputs/human_audit/odd_hew/odd_hew_human_audit_sample.csv",
        "sample_summary_csv": str(AUDIT_SAMPLE_SUMMARY),
        "audit_summary_json": str(AUDIT_SUMMARY_JSON),
        "packet_exists": Path("outputs/human_audit/odd_hew/odd_hew_human_audit_sample.csv").exists(),
        "num_source_groups": len(sample_rows),
        "sampled_rows": sum(_int(row.get("sampled_rows")) or 0 for row in sample_rows),
        "source_groups": sample_rows,
        "summary_status": summary.get("status", "missing"),
        "labeled_rows": summary.get("labeled_rows", 0),
        "unlabeled_rows": summary.get("unlabeled_rows", 0),
    }


def _render_markdown(findings: dict[str, Any]) -> str:
    lines = [
        "# ODD-HEW Submission Readiness Report",
        "",
        "This report is generated from the current paper-table artifacts under",
        "`outputs/analysis/paper_tables/`. It is meant as a quick A-conference",
        "readiness audit, not as a replacement for the full experiment logs.",
        "",
        "## Overall Status",
        "",
        f"**Status:** `{findings['readiness']['overall_status']}`",
        "",
        f"**Strongest defensible claim:** {findings['readiness']['strongest_claim']}",
        "",
        "## Core Evidence",
        "",
    ]
    for item in findings["readiness"]["defensible_core"]:
        lines.append(f"- {item}")
    lines.extend(["", "## Paper Table Deliverables", ""])
    lines.extend([
        "- Table 1 main results: `outputs/analysis/paper_tables/paper_table_1_main_results.csv`",
        "- Table 2 method ablation: `outputs/analysis/paper_tables/paper_table_2_method_ablation.csv`",
        "- Table 3 paired grouped bootstrap evidence: `outputs/analysis/paper_tables/paper_table_3_bootstrap_evidence.csv`",
        "- Table 4 fixed-FPR alert calibration: `outputs/analysis/paper_tables/paper_table_4_alert_calibration.csv`",
        "- Appendix boundary/risk table: `outputs/analysis/paper_tables/appendix_boundary_and_risks.csv`",
        "- Human audit gate: `outputs/analysis/paper_tables/human_audit_gate.csv`",
    ])
    lines.extend(["", "## Main Method Snapshot", ""])
    lines.append("| Model | Dataset | Method | Answer Top3 AUROC | Early25 Top3 AUROC | 10% FPR Recall | Empirical FPR |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for row in findings["main_result_summary"]:
        lines.append(
            f"| {row['model']} | {row['dataset']} | {row['method']} | "
            f"{_fmt(row['answer_top3_auroc'])} | {_fmt(row['early25_top3_auroc'])} | "
            f"{_fmt(row['alert25_fpr10_recall'])} | {_fmt(row['alert25_fpr10_empirical_fpr'])} |"
        )
    lines.extend(["", "## Probe vs Hidden+Scalar Bootstrap", ""])
    lines.append("| Model | Dataset | Delta Top3 AUROC | 95% CI | CI excludes 0 |")
    lines.append("|---|---|---:|---|---|")
    for row in findings["probe_bootstrap_summary"]:
        ci = f"[{_fmt(row['answer_top3_delta_ci_low'])}, {_fmt(row['answer_top3_delta_ci_high'])}]"
        lines.append(
            f"| {row['model']} | {row['dataset']} | {_fmt(row['answer_top3_delta_auroc'])} | "
            f"{ci} | {row['ci_excludes_zero']} |"
        )
    lines.extend(["", "## Alert Calibration at 10% Target FPR", ""])
    lines.append("| Model | Dataset | Method | Recall | Empirical FPR | Avg Prefix | Calibration OK |")
    lines.append("|---|---|---|---:|---:|---:|---|")
    for row in findings["alert_calibration_summary"]:
        lines.append(
            f"| {row['model']} | {row['dataset']} | {row['method']} | "
            f"{_fmt(row['alert_recall'])} | {_fmt(row['empirical_fpr'])} | "
            f"{_fmt(row['avg_alert_prefix_fraction'])} | {row['calibration_ok']} |"
        )
    lines.extend(["", "## ODD-HEW vs Low-Confidence Trigger Bootstrap", ""])
    lines.append("| Model | Dataset | Method | Trigger | Horizon | Delta AUROC | 95% CI | p | CI excludes 0 |")
    lines.append("|---|---|---|---|---:|---:|---|---:|---|")
    for row in findings["low_confidence_bootstrap_summary"]:
        ci = f"[{_fmt(row['early_horizon_delta_ci_low'])}, {_fmt(row['early_horizon_delta_ci_high'])}]"
        lines.append(
            f"| {row['model']} | {row['dataset']} | {row['method']} | {row['trigger']} | {row['horizon']} | "
            f"{_fmt(row['early_horizon_delta_auroc'])} | {ci} | {_fmt(row['two_sided_bootstrap_p'])} | "
            f"{row['ci_excludes_zero']} |"
        )
    lines.extend(["", "## Horizon Sweep Takeaway", ""])
    lines.append("| Model | Dataset | Best Family | Variant | Answer Top3 AUROC | Early25 Top3 AUROC | Recall | FPR |")
    lines.append("|---|---|---|---|---:|---:|---:|---:|")
    for row in findings["horizon_sweep_summary"]:
        lines.append(
            f"| {row['model']} | {row['dataset']} | {row['best_family']} | {row['best_variant']} | "
            f"{_fmt(row['answer_top3_auroc'])} | {_fmt(row['early25_top3_auroc'])} | "
            f"{_fmt(row['alert25_fpr10_recall'])} | {_fmt(row['alert25_fpr10_empirical_fpr'])} |"
        )
    lines.extend(["", "## Strict No-Length Results", ""])
    lines.append("| Dataset | Setting | Answers | Positive Rate | Answer Top3 AUROC | Early25 Top3 AUROC |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for row in findings["strict_table_summary"]:
        lines.append(
            f"| {row['dataset']} | {row['setting']} | {row['num_answers']} | "
            f"{_fmt(row['positive_rate'])} | {_fmt(row['answer_top3_auroc'])} | {_fmt(row['early25_top3_auroc'])} |"
        )
    lines.extend(["", "## Strong Full-Answer Uncertainty Baselines", ""])
    lines.append("| Model | Dataset | Best baseline | AUROC | AUPRC | Answers |")
    lines.append("|---|---|---|---:|---:|---:|")
    for row in findings["full_answer_uncertainty_summary"]:
        lines.append(
            f"| {row['model']} | {row['dataset']} | {row['best_baseline']} | "
            f"{_fmt(row['auroc'])} | {_fmt(row['auprc'])} | {row['num_answers']} |"
        )
    lines.extend(["", "## ODD-HEW vs Full-Answer Uncertainty", ""])
    lines.append("| Model | Dataset | Method | Method AUROC | Best full-answer baseline | Baseline AUROC | Delta | Beats baseline |")
    lines.append("|---|---|---|---:|---|---:|---:|---|")
    for row in findings["full_answer_uncertainty_comparison_summary"]:
        lines.append(
            f"| {row['model']} | {row['dataset']} | {row['method']} | "
            f"{_fmt(row['method_answer_top3_auroc'])} | {row['best_full_answer_baseline']} | "
            f"{_fmt(row['best_full_answer_auroc'])} | {_fmt(row['delta_method_minus_full_answer_auroc'])} | "
            f"{row['method_beats_full_answer']} |"
        )
    lines.extend(["", "## ODD-HEW vs Full-Answer Uncertainty Bootstrap", ""])
    lines.append("| Model | Dataset | Method | Full-answer baseline | Delta Top3 AUROC | 95% CI | p | CI excludes 0 |")
    lines.append("|---|---|---|---|---:|---|---:|---|")
    for row in findings["full_answer_uncertainty_bootstrap_summary"]:
        ci = f"[{_fmt(row['answer_top3_delta_ci_low'])}, {_fmt(row['answer_top3_delta_ci_high'])}]"
        lines.append(
            f"| {row['model']} | {row['dataset']} | {row['method']} | {row['external_baseline']} | "
            f"{_fmt(row['answer_top3_delta_auroc'])} | {ci} | {_fmt(row['two_sided_bootstrap_p'])} | "
            f"{row['ci_excludes_zero']} |"
        )
    audit = findings["human_audit_status"]
    lines.extend(["", "## Human Audit Packet", ""])
    lines.append(f"- Packet CSV: `{audit['audit_packet_csv']}`")
    lines.append(f"- Packet exists: `{audit['packet_exists']}`")
    lines.append(f"- Source groups: `{audit['num_source_groups']}`")
    lines.append(f"- Sampled rows: `{audit['sampled_rows']}`")
    lines.append(f"- Summary status: `{audit['summary_status']}`")
    lines.append(f"- Labeled rows: `{audit['labeled_rows']}`")
    lines.append(f"- Unlabeled rows: `{audit['unlabeled_rows']}`")
    lines.append("")
    lines.append("| Model | Dataset | Sampled | API Correct | API Incorrect |")
    lines.append("|---|---|---:|---:|---:|")
    for row in audit["source_groups"]:
        lines.append(
            f"| {row.get('model')} | {row.get('dataset')} | {row.get('sampled_rows')} | "
            f"{row.get('api_correct_true')} | {row.get('api_correct_false')} |"
        )
    lines.extend(["", "## Table Inventory", ""])
    lines.append("| Table | Rows | Missing Rows |")
    lines.append("|---|---:|---:|")
    for row in findings["table_inventory"]:
        lines.append(f"| `{row['table']}` | {row['rows']} | {row['missing_rows']} |")
    lines.extend(["", "## Remaining Risks", ""])
    for item in findings["readiness"]["remaining_submission_risks"]:
        lines.append(f"- {item}")
    lines.extend(["", "## Next Best Experiments", ""])
    for item in findings["readiness"]["next_best_experiments"]:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(value: Any) -> float | None:
    try:
        if value in {None, ""}:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _int(value: Any) -> int | None:
    try:
        if value in {None, ""}:
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _fmt(value: Any) -> str:
    if value is None:
        return "missing"
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def _calibration_ok(empirical_fpr_value: Any, target_fpr_value: Any) -> bool | str:
    empirical_fpr = _float(empirical_fpr_value)
    target_fpr = _float(target_fpr_value)
    if empirical_fpr is None or target_fpr is None:
        return "missing"
    return empirical_fpr <= target_fpr * 1.5


if __name__ == "__main__":
    raise SystemExit(main())
