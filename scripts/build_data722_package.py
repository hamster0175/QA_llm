#!/usr/bin/env python3
"""Create the final, self-describing FARE results package under ``data722``."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Iterable


MODELS = ("llama-2-7b-hf", "qwen2-7b-instruct", "mistral-7b-instruct-v0.3")
DATASETS = ("halueval_qa_online", "triviaqa_online", "sciq_online", "truthfulqa_online_basic")
FARE_METHODS = (
    "fare_prompt_scalar",
    "fare_prompt_probe",
    "fare_current",
    "fare_dynamics_only_matched",
    "fare_dynamics_matched",
    "fare_probe_matched",
    "fare_dynamics_time_shuffled",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Package complete strict FARE evidence into data722.")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("/root/autodl-tmp/data722"))
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = args.root.resolve()
    out = args.out.resolve()
    requirements = collect_requirements(root)
    missing = [str(path.relative_to(root)) for path in requirements if not path.is_file()]
    audit_path = root / "outputs/analysis/fare_matrix_audit.json"
    if not audit_path.is_file():
        missing.append(str(audit_path.relative_to(root)))
    else:
        summary = json.loads(audit_path.read_text(encoding="utf-8"))["summary"]
        if summary["ready_cells"] != summary["total_cells"]:
            raise SystemExit(f"Refusing package: strict data matrix incomplete: {summary}")
    if missing:
        raise SystemExit("Refusing package: required evidence is missing:\n" + "\n".join(sorted(missing)))
    if out.exists() and any(out.iterdir()):
        if not args.overwrite:
            raise SystemExit(f"Output already exists and is non-empty: {out}; pass --overwrite after review")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    copied: list[dict[str, str | int]] = []
    for path in package_files(root):
        copied.append(copy_file(root=root, source=path, destination_root=out))
    feature_catalog = build_feature_catalog(root)
    link_feature_caches(root=root, out=out, catalog=feature_catalog)
    write_csv(out / "feature_catalog.csv", feature_catalog)
    write_settings(out, root, audit_path)
    manifest = {
        "package": "data722",
        "scope": "Strict FARE: Llama2-7B, Qwen2-7B-Instruct, Mistral-7B-Instruct-v0.3 x HaluEval-QA, TriviaQA, SciQ, basic TruthfulQA",
        "protocol": {
            "generation": "closed-book question-only greedy decoding, max_new_tokens=64, capture_every=1",
            "labels": "DeepSeek final-answer factual correctness labels",
            "time": "effective-time alignment removes post-answer rows; fixed token checkpoints are 1,2,4,8,16",
            "calibration": "thresholds selected only on development negatives at 5%, 10%, 20% FPR",
            "statistics": "paired bootstrap resampled by source_question_id",
            "methods": list(FARE_METHODS),
        },
        "files": copied,
        "feature_catalog": "feature_catalog.csv",
        "feature_cache_storage": "source per-token NPZ files are hard-linked under source_feature_caches/; their hashes are listed in feature_catalog.csv",
        "reproducibility": "settings/README.md",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_readme(out, manifest)
    print(json.dumps({"output": str(out), "files": len(copied), "feature_catalog_rows": len(feature_catalog)}, indent=2))
    return 0


def collect_requirements(root: Path) -> list[Path]:
    required = [
        root / "outputs/analysis/fare_matrix_audit.json",
        root / "outputs/analysis/legacy_llama_truthfulqa_generation_checksums_before_normalization.txt",
    ]
    for model in MODELS:
        for dataset in DATASETS:
            result_root = root / "outputs/results" / model / f"{dataset}_fare_strict"
            analysis_root = root / "outputs/analysis" / model / f"{dataset}_fare_strict"
            required.extend(result_root / method / "answer_level.json" for method in FARE_METHODS)
            required.extend(
                [
                    analysis_root / "summary.json",
                    analysis_root / "low_confidence_triggers.json",
                    analysis_root / "fare_current_scores.jsonl",
                    analysis_root / "fare_current_action_table.json",
                    analysis_root / "fare_current_vs_triggers_bootstrap.json",
                    analysis_root / "fare_current_vs_exact_mind_bootstrap.json",
                    analysis_root / "interpretability_fare_current" / "fixed_token_curves.json",
                    analysis_root / "interpretability_fare_current" / "trajectory_curves.json",
                    root / "outputs/baselines/exact_mind_fare" / model / "results" / f"{dataset}_test.json",
                    root / "outputs/baselines/exact_mind_fare" / model / "scores" / f"{dataset}_test.jsonl",
                ]
            )
        # One shared HaluEval throughput/memory measurement per generator is
        # sufficient for the deployment claim and avoids benchmarking four
        # semantically identical prompt pools per model.
        required.append(
            root / "outputs/analysis" / model / "halueval_qa_online_fare_strict" / "fare_inference_overhead.json"
        )
    return required


def package_files(root: Path) -> Iterable[Path]:
    yield root / "outputs/analysis/fare_matrix_audit.json"
    yield root / "outputs/analysis/fare_matrix_audit.csv"
    yield root / "outputs/analysis/legacy_llama_truthfulqa_generation_checksums_before_normalization.txt"
    for model in MODELS:
        for dataset in DATASETS:
            result_root = root / "outputs/results" / model / f"{dataset}_fare_strict"
            analysis_root = root / "outputs/analysis" / model / f"{dataset}_fare_strict"
            for method in FARE_METHODS:
                yield result_root / method / "answer_level.json"
            for path in analysis_root.glob("*.json"):
                yield path
            for path in analysis_root.glob("*.csv"):
                yield path
            yield analysis_root / "fare_current_scores.jsonl"
            for path in (analysis_root / "interpretability_fare_current").glob("*"):
                if path.is_file():
                    yield path
            yield root / "outputs/baselines/exact_mind_fare" / model / "results" / f"{dataset}_test.json"
            yield root / "outputs/baselines/exact_mind_fare" / model / "scores" / f"{dataset}_test.jsonl"
            for split in expected_splits(dataset):
                judged = judged_generation_path(root=root, model=model, dataset=dataset, split=split)
                if judged.is_file():
                    yield judged
    yield root / "scripts/audit_fare_matrix.py"
    yield root / "scripts/run_fare_strict_cell.sh"
    yield root / "scripts/run_fare_strict_matrix.sh"
    yield root / "scripts/run_exact_mind_fare_matrix.sh"
    yield root / "scripts/run_fare_overhead_benchmarks.sh"
    yield root / "scripts/benchmark_fare_overhead.py"
    yield root / "scripts/normalize_replayed_generation_protocol.py"
    yield root / "src/qallmscan/analysis/fare_action_table.py"
    yield root / "src/qallmscan/analysis/fare_score_export.py"
    yield root / "src/qallmscan/analysis/fare_mind_bootstrap.py"
    yield root / "src/qallmscan/analysis/fare_trigger_bootstrap.py"
    for name in ("fare_current.json", "fare_dynamics_matched.json", "fare_dynamics_only_matched.json", "fare_probe_matched.json", "fare_prompt_scalar.json", "fare_prompt_probe.json"):
        yield root / "configs/feature_training" / name
    for name in ("llama2_7b_local_snapshot.yaml", "qwen2_7b_instruct.yaml", "mistral_7b_instruct_v0_3.yaml", "detector_token_checkpoint_logreg_standardized.yaml"):
        yield root / "configs" / name


def expected_splits(dataset: str) -> tuple[str, ...]:
    return ("train", "test") if dataset in {"halueval_qa_online", "truthfulqa_online_basic"} else ("train", "dev", "test")


def judged_generation_path(*, root: Path, model: str, dataset: str, split: str) -> Path:
    if model == "llama-2-7b-hf":
        if dataset == "truthfulqa_online_basic":
            legacy = {"train": "truthfulqa_online_generation_train_full_deepseek.jsonl", "test": "truthfulqa_online_generation_test_full164_deepseek.jsonl"}
            return root / "outputs/generations/llama-2-7b-hf/truthfulqa_online_basic" / f"{split}_deepseek.jsonl" if (root / "outputs/generations/llama-2-7b-hf/truthfulqa_online_basic" / f"{split}_deepseek.jsonl").exists() else root / "outputs/generations" / legacy[split]
        return root / "outputs/generations" / dataset / f"{split}_deepseek.jsonl"
    return root / "outputs/generations" / model / dataset / f"{split}_deepseek.jsonl"


def feature_path(root: Path, model: str, dataset: str, split: str) -> Path:
    replayed = dataset in {"halueval_qa_online", "triviaqa_online", "truthfulqa_online_basic"}
    suffix = f"{dataset}_fare_replay" if model == "llama-2-7b-hf" and replayed else dataset
    return root / "outputs/features" / model / suffix / "deepseek" / f"{split}.npz"


def build_feature_catalog(root: Path) -> list[dict[str, str | int]]:
    rows: list[dict[str, str | int]] = []
    for model in MODELS:
        for dataset in DATASETS:
            for split in expected_splits(dataset):
                path = feature_path(root, model, dataset, split)
                rows.append(
                    {
                        "model": model,
                        "dataset": dataset,
                        "split": split,
                        "feature_path": str(path.relative_to(root)),
                        "bytes": path.stat().st_size if path.is_file() else 0,
                        "sha256": sha256(path) if path.is_file() else "missing",
                        "included_in_package": "yes; hard-linked under source_feature_caches to avoid duplicating multi-GB NPZ files",
                    }
                )
    return rows


def link_feature_caches(*, root: Path, out: Path, catalog: list[dict[str, str | int]]) -> None:
    """Expose exact per-token caches inside data722 without consuming extra disk."""

    cache_root = out / "source_feature_caches"
    for row in catalog:
        relative = Path(str(row["feature_path"]))
        source = root / relative
        if not source.is_file():
            continue
        destination = cache_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.hardlink_to(source)


def copy_file(*, root: Path, source: Path, destination_root: Path) -> dict[str, str | int]:
    relative = source.relative_to(root)
    destination = destination_root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return {"path": str(relative), "bytes": source.stat().st_size, "sha256": sha256(source)}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, str | int]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)


def write_settings(out: Path, root: Path, audit_path: Path) -> None:
    target = out / "settings"
    target.mkdir(parents=True, exist_ok=True)
    (target / "README.md").write_text(
        "# Reproducibility settings\n\n"
        "All main cells use question-only closed-book greedy decoding, `max_new_tokens=64`, `capture_every=1`, final DeepSeek labels, effective-time alignment, and source-question grouped resampling. "
        "Qwen2 and Mistral use their native chat wrappers; Llama2 base uses the repository QA wrapper. The question content never includes a reference answer or evidence.\n",
        encoding="utf-8",
    )
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    (target / "matrix_input_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    settings_rows = [
        {
            "model": row.get("model"),
            "dataset": row.get("dataset"),
            "split": row.get("split"),
            "questions": row.get("questions"),
            "generations": row.get("generations"),
            "judged_generations": row.get("judged_generations"),
            "online_feature_rows": row.get("online_feature_rows"),
            "online_feature_dim": row.get("online_feature_dim"),
            "capture_every": row.get("capture_every"),
            "max_new_tokens": row.get("max_new_tokens"),
            "prompt_style": row.get("prompt_style"),
            "source_feature_path": row.get("feature_path"),
            "source_judged_generation_path": row.get("judged_generation_path"),
        }
        for row in audit.get("rows", [])
    ]
    write_csv(target / "experiment_settings_matrix.csv", settings_rows)


def write_readme(out: Path, manifest: dict[str, object]) -> None:
    (out / "README.md").write_text(
        "# data722: Strict FARE Experimental Evidence\n\n"
        "This package contains final judged-generation data, strict FARE results, low-confidence trigger comparisons, Exact MIND results, fixed-FPR action tables, grouped bootstrap reports, trajectory curves, three-model inference-overhead measurements, settings, and a checksum manifest.\n\n"
        "Per-token NPZ feature caches are available under `source_feature_caches/` as hard links to the byte-identical workspace artifacts. `feature_catalog.csv` records their original paths, byte sizes, and SHA-256 hashes.\n\n"
        + json.dumps(manifest["protocol"], ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
