"""Post-hoc generation-failure baselines for hallucination detector diagnostics."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from qallmscan.evaluation.metrics import compute_binary_metrics_from_scores
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.generation_failure_baseline",
        description="Measure how much final correctness can be explained by empty or very short outputs.",
    )
    parser.add_argument("--generations", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)
    result = run_generation_failure_baselines(
        generations_path=Path(args.generations),
        out_path=Path(args.out),
    )
    LOGGER.info("Generation-failure baselines written for %d answers", result["num_answers"])
    return 0


def run_generation_failure_baselines(*, generations_path: Path, out_path: Path) -> dict[str, Any]:
    labels: list[int] = []
    word_counts: list[int] = []
    with generations_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            judge = payload.get("api_judge")
            if not isinstance(judge, dict) or "correct" not in judge:
                raise ValueError(f"Generation row lacks api_judge.correct: {payload.get('id')}")
            labels.append(0 if bool(judge["correct"]) else 1)
            word_counts.append(len(str(payload.get("generated_answer") or "").strip().split()))
    if len(set(labels)) < 2:
        raise ValueError("Generation-failure baseline requires both correctness classes")

    baselines = {
        "oracle_empty_output": [1.0 if count == 0 else 0.0 for count in word_counts],
        "oracle_length_le_2": [1.0 if count <= 2 else 0.0 for count in word_counts],
        "oracle_length_le_5": [1.0 if count <= 5 else 0.0 for count in word_counts],
    }
    result = {
        "generations": str(generations_path),
        "diagnostic_only": True,
        "online_eligible": False,
        "note": "These post-hoc oracle baselines use final answer length and are not online early-warning methods.",
        "num_answers": len(labels),
        "num_positive": int(sum(labels)),
        "num_negative": int(len(labels) - sum(labels)),
        "answer_length_counts": {
            "empty": int(sum(count == 0 for count in word_counts)),
            "length_le_2": int(sum(count <= 2 for count in word_counts)),
            "length_le_5": int(sum(count <= 5 for count in word_counts)),
            "length_gt_5": int(sum(count > 5 for count in word_counts)),
        },
        "baselines": {
            name: asdict(compute_binary_metrics_from_scores(labels, scores))
            for name, scores in baselines.items()
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
