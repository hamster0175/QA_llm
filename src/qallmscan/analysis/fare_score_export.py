"""Export FARE checkpoint scores for exact-token paired baseline comparisons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from qallmscan.analysis.online_bootstrap_compare import _score_checkpoint
from qallmscan.pipeline.feature_store import load_feature_records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export per-prefix FARE scores with answer and question ids.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    count = export_fare_scores(
        checkpoint_path=Path(args.checkpoint),
        features_path=Path(args.features),
        out_path=Path(args.out),
        requested_device=args.device,
    )
    print(json.dumps({"rows": count, "out": args.out}, ensure_ascii=False))
    return 0


def export_fare_scores(
    *, checkpoint_path: Path, features_path: Path, out_path: Path, requested_device: str = "auto"
) -> int:
    """Write one score per visible prefix, preserving grouped QA metadata."""
    records = load_feature_records(features_path)
    if not records:
        raise ValueError("Feature records cannot be empty")
    scores = _score_checkpoint(checkpoint_path=checkpoint_path, records=records, requested_device=requested_device)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for record, score in zip(records, scores):
            online: dict[str, Any] = dict(record.get("diagnostics", {}).get("online_generation", {}))
            answer_id = str(online.get("source_sample_id") or record.get("pair_id") or record["id"])
            question_id = str(
                online.get("source_question_id") or online.get("source_pair_id") or record.get("pair_id") or answer_id
            )
            step = int(online.get("step_index", 0))
            if step <= 0:
                raise ValueError(f"Missing positive step index for {answer_id}")
            handle.write(
                json.dumps(
                    {
                        "id": answer_id,
                        "source_question_id": question_id,
                        "label": int(record["label"]),
                        "step_index": step,
                        "score": float(score),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return len(records)


if __name__ == "__main__":
    raise SystemExit(main())
