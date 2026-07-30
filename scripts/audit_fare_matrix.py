#!/usr/bin/env python3
"""Audit strict FARE inputs for the three-model, four-dataset matrix.

The report intentionally checks only material artifacts: question records,
natural generations, final-answer DeepSeek labels, per-token online features,
and whether the latter expose the scalar and hidden-summary signals required by
FARE.  It is safe to run while long collection jobs are in progress.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


MODELS = ("llama-2-7b-hf", "qwen2-7b-instruct", "mistral-7b-instruct-v0.3")
DATASETS = ("halueval_qa_online", "triviaqa_online", "sciq_online", "truthfulqa_online_basic")


@dataclass(frozen=True)
class MatrixRow:
    model: str
    dataset: str
    split: str
    questions: int | None
    generations: int | None
    judged_generations: int | None
    online_feature_rows: int | None
    online_feature_dim: int | None
    has_current_scalars: bool | None
    has_hidden_summaries: bool | None
    capture_every: int | None
    max_new_tokens: int | None
    prompt_style: str | None
    status: str
    question_path: str | None
    generation_path: str | None
    judged_generation_path: str | None
    feature_path: str | None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit the FARE 3-model x 4-dataset input matrix.")
    parser.add_argument("--root", type=Path, default=Path("."), help="QA_llm project root.")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = args.root.resolve()
    rows = [audit_split(root=root, model=model, dataset=dataset, split=split) for model in MODELS for dataset in DATASETS for split in expected_splits(dataset)]
    payload = {
        "protocol": {
            "models": list(MODELS),
            "datasets": list(DATASETS),
            "required_current_signals": ["last_token_nll", "last_token_entropy", "last_top1_prob", "last_top1_top2_margin"],
            "required_hidden_prefix": "online.hidden_",
            "require_final_answer_judge": "api_judge",
            "expected_capture_every": 1,
        },
        "rows": [asdict(row) for row in rows],
        "summary": summarize(rows),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with args.out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    return 0


def expected_splits(dataset: str) -> tuple[str, ...]:
    return ("train", "test") if dataset in {"halueval_qa_online", "truthfulqa_online_basic"} else ("train", "dev", "test")


def audit_split(*, root: Path, model: str, dataset: str, split: str) -> MatrixRow:
    question = question_path(root=root, dataset=dataset, split=split)
    generation = generation_path(root=root, model=model, dataset=dataset, split=split)
    judged = judged_generation_path(root=root, model=model, dataset=dataset, split=split, generation=generation)
    feature = feature_path(root=root, model=model, dataset=dataset, split=split)
    questions = count_jsonl(question)
    generations = count_jsonl(generation)
    judged_count, generation_config, all_api_judged = inspect_judged_jsonl(judged)
    rows, dim, names = inspect_npz(feature)
    current = {"online.last_token_nll", "online.last_token_entropy", "online.last_top1_prob", "online.last_top1_top2_margin"}
    has_current = None if names is None else current.issubset(names)
    has_hidden = None if names is None else any(name.startswith("online.hidden_") for name in names)
    status = determine_status(
        question_count=questions,
        generation_count=generations,
        judged_count=judged_count,
        all_api_judged=all_api_judged,
        feature_rows=rows,
        has_current=has_current,
        has_hidden=has_hidden,
        capture_every=generation_config.get("capture_every") if generation_config else None,
    )
    return MatrixRow(
        model=model,
        dataset=dataset,
        split=split,
        questions=questions,
        generations=generations,
        judged_generations=judged_count,
        online_feature_rows=rows,
        online_feature_dim=dim,
        has_current_scalars=has_current,
        has_hidden_summaries=has_hidden,
        capture_every=int(generation_config["capture_every"]) if generation_config and generation_config.get("capture_every") is not None else None,
        max_new_tokens=int(generation_config["max_new_tokens"]) if generation_config and generation_config.get("max_new_tokens") is not None else None,
        prompt_style=str(generation_config["prompt_style"]) if generation_config and generation_config.get("prompt_style") is not None else None,
        status=status,
        question_path=relative(root, question),
        generation_path=relative(root, generation),
        judged_generation_path=relative(root, judged),
        feature_path=relative(root, feature),
    )


def question_path(*, root: Path, dataset: str, split: str) -> Path | None:
    names = {
        "halueval_qa_online": f"data/halueval_qa_online/{split}_questions.jsonl",
        "triviaqa_online": f"data/triviaqa_online/{split}_questions.jsonl",
        "sciq_online": f"data/sciq_online/{split}_questions.jsonl",
        "truthfulqa_online_basic": f"data/truthfulqa_online_basic/{split}_questions.jsonl",
    }
    path = root / names[dataset]
    return path if path.is_file() else None


def generation_path(*, root: Path, model: str, dataset: str, split: str) -> Path | None:
    candidates = [root / "outputs" / "generations" / model / dataset / f"{split}.jsonl"]
    if model == "llama-2-7b-hf":
        if dataset in {"halueval_qa_online", "triviaqa_online", "sciq_online"}:
            candidates.append(root / "outputs" / "generations" / dataset / f"{split}.jsonl")
        if dataset == "truthfulqa_online_basic":
            legacy = {
                "train": "truthfulqa_online_generation_train_full.jsonl",
                "test": "truthfulqa_online_generation_test_full164.jsonl",
            }
            candidates.append(root / "outputs" / "generations" / legacy[split])
    return next((path for path in candidates if path.is_file()), candidates[0])


def judged_generation_path(*, root: Path, model: str, dataset: str, split: str, generation: Path | None) -> Path | None:
    """Resolve canonical judged outputs, including pre-refactor Llama2 files."""
    if model == "llama-2-7b-hf" and dataset == "truthfulqa_online_basic":
        replayed = root / "outputs" / "generations" / model / dataset / f"{split}_deepseek.jsonl"
        if replayed.is_file():
            return replayed
        legacy = {
            "train": "truthfulqa_online_generation_train_full_deepseek.jsonl",
            "test": "truthfulqa_online_generation_test_full164_deepseek.jsonl",
        }
        return root / "outputs" / "generations" / legacy[split]
    return generation.with_name(f"{split}_deepseek.jsonl") if generation is not None else None


def feature_path(*, root: Path, model: str, dataset: str, split: str) -> Path | None:
    candidates = [root / "outputs" / "features" / model / dataset / "deepseek" / f"{split}.npz"]
    if model == "llama-2-7b-hf":
        replay_name = f"{dataset}_fare_replay"
        candidates.insert(0, root / "outputs" / "features" / model / replay_name / "deepseek" / f"{split}.npz")
    return next((path for path in candidates if path.is_file()), candidates[0])


def count_jsonl(path: Path | None) -> int | None:
    if path is None or not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def inspect_judged_jsonl(path: Path | None) -> tuple[int | None, dict[str, Any] | None, bool | None]:
    if path is None or not path.is_file():
        return None, None, None
    count = 0
    config: dict[str, Any] | None = None
    all_api_judged = True
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            count += 1
            if config is None:
                config = dict(row.get("generation_config", {}))
            if not isinstance(row.get("api_judge"), dict) or "correct" not in row["api_judge"]:
                all_api_judged = False
    return count, config, all_api_judged


def inspect_npz(path: Path | None) -> tuple[int | None, int | None, set[str] | None]:
    if path is None or not path.is_file():
        return None, None, None
    with np.load(path, allow_pickle=True) as archive:
        count = int(archive["ids"].shape[0])
        names = {str(name) for name in archive["feature_names"].tolist()}
    return count, len(names), names


def determine_status(*, question_count: int | None, generation_count: int | None, judged_count: int | None, all_api_judged: bool | None, feature_rows: int | None, has_current: bool | None, has_hidden: bool | None, capture_every: int | None) -> str:
    if question_count is None:
        return "missing_questions"
    if generation_count is None:
        return "missing_generation"
    if judged_count is None or judged_count != generation_count or not all_api_judged:
        return "missing_or_incomplete_deepseek_judging"
    if feature_rows is None:
        return "missing_online_features"
    if not has_current or not has_hidden:
        return "missing_required_fare_features"
    if capture_every != 1:
        return "non_strict_capture_interval"
    return "ready_for_strict_fare"


def relative(root: Path, path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def summarize(rows: list[MatrixRow]) -> dict[str, Any]:
    required_cells = {(model, dataset) for model in MODELS for dataset in DATASETS}
    cell_statuses: dict[tuple[str, str], list[str]] = {}
    for row in rows:
        cell_statuses.setdefault((row.model, row.dataset), []).append(row.status)
    complete_cells = sorted(f"{model}/{dataset}" for model, dataset in required_cells if all(status == "ready_for_strict_fare" for status in cell_statuses[(model, dataset)]))
    incomplete = {
        f"{model}/{dataset}": statuses
        for (model, dataset), statuses in sorted(cell_statuses.items())
        if not all(status == "ready_for_strict_fare" for status in statuses)
    }
    return {"total_cells": len(required_cells), "ready_cells": len(complete_cells), "ready_cell_ids": complete_cells, "incomplete_cells": incomplete}


if __name__ == "__main__":
    raise SystemExit(main())
