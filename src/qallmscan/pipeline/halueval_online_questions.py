"""Build closed-book HaluEval question files for online generation experiments."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

from qallmscan.data.io import load_jsonl, save_jsonl
from qallmscan.data.schema import QASample
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for HaluEval online question extraction."""
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.halueval_online_questions",
        description="Deduplicate paired HaluEval QA rows into closed-book online-generation question rows.",
    )
    parser.add_argument("--data", required=True, help="Input converted HaluEval QASample JSONL.")
    parser.add_argument("--out", required=True, help="Output question-only QASample JSONL.")
    parser.add_argument("--dataset-name", default="halueval_qa_online")
    parser.add_argument("--limit", type=int, default=None, help="Optional maximum number of question groups to write.")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run HaluEval online question extraction from the command line."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    samples = run_halueval_online_question_build(
        data_path=Path(args.data),
        out_path=Path(args.out),
        dataset_name=args.dataset_name,
        limit=args.limit,
    )
    LOGGER.info("Saved %d HaluEval online question rows to %s", len(samples), args.out)
    return 0


def run_halueval_online_question_build(
    *,
    data_path: Path,
    out_path: Path,
    dataset_name: str = "halueval_qa_online",
    limit: int | None = None,
) -> list[QASample]:
    """Deduplicate converted HaluEval QA pairs into one closed-book generation input per question."""
    samples = load_jsonl(data_path)
    grouped: dict[str, list[QASample]] = defaultdict(list)
    for sample in samples:
        grouped[_pair_id(sample)].append(sample)

    question_rows: list[QASample] = []
    for pair_id in sorted(grouped):
        if limit is not None and len(question_rows) >= max(0, limit):
            break
        selected = _select_reference_sample(grouped[pair_id])
        reference_answers = list(selected.reference_answers) or [selected.answer]
        if not reference_answers or not reference_answers[0].strip():
            raise ValueError(f"HaluEval pair {pair_id!r} is missing a usable reference answer")
        meta = {
            **dict(selected.meta),
            "pair_id": pair_id,
            "source_pair_id": pair_id,
            "source_question_id": pair_id,
            "source_sample_id": selected.id,
            "original_answer_source": selected.meta.get("answer_source"),
            "online_protocol": "closed_book_question_only",
            "reference_answer_source": "right_answer" if int(selected.label) == 0 else selected.meta.get("answer_source", "unknown"),
        }
        question_rows.append(
            QASample(
                id=f"{pair_id}-question",
                question=selected.question,
                answer=reference_answers[0],
                label=0,
                reference_answers=reference_answers,
                dataset=dataset_name,
                meta=meta,
            )
        )

    save_jsonl(question_rows, out_path)
    return question_rows


def _pair_id(sample: QASample) -> str:
    for key in ("pair_id", "source_pair_id", "source_question_id"):
        value = sample.meta.get(key)
        if value is not None and str(value).strip():
            return str(value)
    base = sample.id.rsplit("-", 1)[0]
    if base:
        return base
    raise ValueError(f"HaluEval sample {sample.id!r} is missing pair metadata")


def _select_reference_sample(samples: list[QASample]) -> QASample:
    if not samples:
        raise ValueError("Cannot select a HaluEval reference from an empty group")
    right = [sample for sample in samples if int(sample.label) == 0 or int(sample.meta.get("pair_label", -1)) == 0]
    if right:
        return sorted(right, key=lambda sample: sample.id)[0]
    return sorted(samples, key=lambda sample: sample.id)[0]
