"""Build prefix-level QA samples for online hallucination detection experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

from qallmscan.data.io import load_jsonl, save_jsonl
from qallmscan.data.schema import QASample
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for prefix dataset construction."""
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.prefix_dataset",
        description="Convert full-answer QA samples into prefix-level QA samples.",
    )
    parser.add_argument("--data", required=True, help="Input QASample JSONL.")
    parser.add_argument("--out", required=True, help="Output prefix QASample JSONL.")
    parser.add_argument("--max-prefixes", type=int, default=5)
    parser.add_argument("--min-words", type=int, default=1)
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--exclude-full-answer", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run prefix dataset construction from the command line."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    count = run_prefix_dataset_build(
        data_path=Path(args.data),
        out_path=Path(args.out),
        max_prefixes=args.max_prefixes,
        min_words=args.min_words,
        dataset_name=args.dataset_name,
        limit=args.limit,
        include_full_answer=not args.exclude_full_answer,
    )
    LOGGER.info("Saved %d prefix samples to %s", count, args.out)
    return 0


def run_prefix_dataset_build(
    data_path: Path,
    out_path: Path,
    max_prefixes: int = 5,
    min_words: int = 1,
    dataset_name: str | None = None,
    limit: int | None = None,
    include_full_answer: bool = True,
) -> int:
    """Build and save prefix samples from a full-answer QASample JSONL file."""
    samples = load_jsonl(data_path)
    if limit is not None:
        samples = samples[: max(0, limit)]
    prefix_samples = build_prefix_samples(
        samples=samples,
        max_prefixes=max_prefixes,
        min_words=min_words,
        dataset_name=dataset_name,
        include_full_answer=include_full_answer,
    )
    save_jsonl(prefix_samples, out_path)
    return len(prefix_samples)


def build_prefix_samples(
    samples: list[QASample],
    max_prefixes: int = 5,
    min_words: int = 1,
    dataset_name: str | None = None,
    include_full_answer: bool = True,
) -> list[QASample]:
    """Convert full answers into evenly spaced word-prefix samples."""
    if max_prefixes <= 0:
        raise ValueError("max_prefixes must be positive")
    if min_words <= 0:
        raise ValueError("min_words must be positive")

    prefix_samples: list[QASample] = []
    for sample in samples:
        words = _split_words(sample.answer)
        if not words:
            continue
        lengths = _prefix_lengths(
            num_words=len(words),
            max_prefixes=max_prefixes,
            min_words=min_words,
            include_full_answer=include_full_answer,
        )
        target_dataset = dataset_name if dataset_name is not None else _prefix_dataset_name(sample.dataset)
        for prefix_index, length in enumerate(lengths, start=1):
            prefix_text = " ".join(words[:length])
            prefix_samples.append(
                QASample(
                    id=f"{sample.id}-prefix-{prefix_index:02d}-of-{len(lengths):02d}",
                    question=sample.question,
                    answer=prefix_text,
                    label=sample.label,
                    reference_answers=list(sample.reference_answers),
                    dataset=target_dataset,
                    meta={
                        **dict(sample.meta),
                        "online_prefix": {
                            "source_id": sample.id,
                            "prefix_index": prefix_index,
                            "num_prefixes": len(lengths),
                            "prefix_word_count": length,
                            "full_word_count": len(words),
                            "prefix_fraction": length / len(words),
                            "is_full_answer": length == len(words),
                            "label_source": "final_answer_judgment",
                        },
                    },
                )
            )
    return prefix_samples


def _split_words(answer: str) -> list[str]:
    """Split an answer into stable whitespace-delimited prefix units."""
    return [word for word in answer.strip().split() if word]


def _prefix_lengths(
    num_words: int,
    max_prefixes: int,
    min_words: int,
    include_full_answer: bool,
) -> list[int]:
    """Return evenly spaced prefix lengths with stable first/full coverage."""
    if num_words <= 0:
        return []
    start = min(min_words, num_words)
    end = num_words if include_full_answer else max(start, num_words - 1)
    if max_prefixes == 1 or start == end:
        return [end]

    lengths = [
        start + round((end - start) * index / (max_prefixes - 1))
        for index in range(max_prefixes)
    ]
    return sorted({min(max(start, length), end) for length in lengths})


def _prefix_dataset_name(dataset: str) -> str:
    """Derive a dataset name for prefix-level samples."""
    if not dataset:
        return "prefix"
    if dataset.endswith("_prefix"):
        return dataset
    return f"{dataset}_prefix"
