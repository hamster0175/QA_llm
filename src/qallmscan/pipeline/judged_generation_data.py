"""Build QA datasets from API-judged natural model generations."""

from __future__ import annotations

import argparse
from pathlib import Path
import random
from typing import Any

from qallmscan.data.io import save_jsonl
from qallmscan.data.schema import QASample
from qallmscan.pipeline.self_contrastive_data import GenerationRecord, load_generation_records
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the judged-generation dataset CLI parser."""
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.judged_generation_data",
        description="Convert API-judged natural model generations into QASample JSONL.",
    )
    parser.add_argument("--generations", required=True, help="Input generation JSONL with api_judge metadata.")
    parser.add_argument("--out", required=True, help="Output QASample JSONL path.")
    parser.add_argument("--judge-source", default="api", choices=["api", "heuristic"])
    parser.add_argument(
        "--dataset-name",
        default=None,
        help="Dataset name for output rows. Defaults to <source_dataset>_<judge_source>_labeled.",
    )
    parser.add_argument(
        "--skip-missing-judge",
        action="store_true",
        help="Skip rows missing the selected judge instead of failing.",
    )
    parser.add_argument(
        "--balance-labels",
        action="store_true",
        help="Downsample labels to the minority class count after judging.",
    )
    parser.add_argument(
        "--balance-seed",
        type=int,
        default=42,
        help="Random seed used when --balance-labels is set.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run judged-generation dataset construction from the command line."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    samples = run_judged_generation_dataset_build(
        generations_path=Path(args.generations),
        out_path=Path(args.out),
        judge_source=args.judge_source,
        dataset_name=args.dataset_name,
        skip_missing_judge=args.skip_missing_judge,
        limit=args.limit,
        balance_labels=args.balance_labels,
        balance_seed=args.balance_seed,
    )
    LOGGER.info("Saved %d judged natural-generation samples to %s", len(samples), args.out)
    return 0


def run_judged_generation_dataset_build(
    generations_path: Path,
    out_path: Path,
    judge_source: str = "api",
    dataset_name: str | None = None,
    skip_missing_judge: bool = False,
    limit: int | None = None,
    balance_labels: bool = False,
    balance_seed: int = 42,
) -> list[QASample]:
    """Convert judged generation records into labeled QASample rows and save them."""
    records = load_generation_records(generations_path)
    if limit is not None:
        records = records[:limit]
    samples = build_judged_generation_samples(
        records=records,
        judge_source=judge_source,
        dataset_name=dataset_name,
        skip_missing_judge=skip_missing_judge,
    )
    if balance_labels:
        samples = balance_samples_by_label(samples, seed=balance_seed)
    save_jsonl(samples, out_path)
    return samples


def build_judged_generation_samples(
    records: list[GenerationRecord],
    judge_source: str = "api",
    dataset_name: str | None = None,
    skip_missing_judge: bool = False,
) -> list[QASample]:
    """Build labeled samples from natural generations judged correct/incorrect.

    The generated answer is kept as-is. The selected judge supplies the label:
    correct -> label 0, incorrect -> label 1.
    """
    if judge_source not in {"api", "heuristic"}:
        raise ValueError("judge_source must be 'api' or 'heuristic'")

    samples: list[QASample] = []
    for record in records:
        generated_answer = record.generated_answer.strip()
        if not generated_answer:
            continue
        try:
            judge = _selected_judge(record, judge_source)
            correct = _coerce_bool(judge["correct"])
        except (KeyError, ValueError) as exc:
            if skip_missing_judge:
                LOGGER.warning("Skipping %s because %s judge is unavailable: %s", record.id, judge_source, exc)
                continue
            raise ValueError(f"Generation record {record.id!r} is missing usable {judge_source} judge metadata") from exc

        sample_dataset = dataset_name or _default_dataset_name(record.dataset, judge_source)
        samples.append(
            QASample(
                id=f"natural-{judge_source}-{record.id}",
                question=record.question,
                answer=generated_answer,
                label=0 if correct else 1,
                reference_answers=record.reference_answers,
                dataset=sample_dataset,
                meta={
                    **record.source_meta,
                    "source_sample_id": record.source_sample_id,
                    "source_pair_id": record.source_pair_id,
                    "answer_source": "model_generated",
                    "generation_correct": correct,
                    "generation_judge_source": judge_source,
                    "generation_judge": judge,
                    "heuristic_judge": dict(record.judge),
                    "api_judge": dict(record.api_judge) if record.api_judge is not None else None,
                    "generation_config": dict(record.generation_config),
                },
            )
        )
    return samples



def balance_samples_by_label(samples: list[QASample], seed: int = 42) -> list[QASample]:
    """Downsample each label to the minority label count."""
    by_label: dict[int, list[QASample]] = {}
    for sample in samples:
        by_label.setdefault(sample.label, []).append(sample)
    if len(by_label) < 2:
        return list(samples)

    min_count = min(len(label_samples) for label_samples in by_label.values())
    rng = random.Random(seed)
    balanced: list[QASample] = []
    for label in sorted(by_label):
        label_samples = list(by_label[label])
        rng.shuffle(label_samples)
        balanced.extend(label_samples[:min_count])
    rng.shuffle(balanced)
    return balanced

def _selected_judge(record: GenerationRecord, judge_source: str) -> dict[str, Any]:
    """Return judge metadata from a generation record."""
    if judge_source == "heuristic":
        return dict(record.judge)
    if record.api_judge is None:
        raise ValueError("api_judge is missing")
    return dict(record.api_judge)


def _default_dataset_name(source_dataset: str, judge_source: str) -> str:
    """Build a stable dataset name for natural judged generations."""
    source = source_dataset.strip() if source_dataset else "generation"
    return f"{source}_{judge_source}_labeled"


def _coerce_bool(value: Any) -> bool:
    """Convert common judge boolean values into bool."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "1"}:
            return True
        if normalized in {"false", "no", "0"}:
            return False
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValueError(f"judge 'correct' field must be boolean-like, got {value!r}")


if __name__ == "__main__":
    raise SystemExit(main())
