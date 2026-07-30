#!/usr/bin/env python3
"""Copy judged generations while recording a strict per-token feature replay.

Some legacy Llama2 generations were saved with sparse feature capture even
though their greedy token IDs and final DeepSeek labels are complete.  FARE
replays the fixed token sequence at every token.  This tool creates an explicit
copy of the judged record with that replay protocol documented, without
changing text, references, labels, or API judgments.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Annotate a judged generation JSONL as an every-token feature replay.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.is_symlink():
        args.out.unlink()
    written = 0
    with args.input.open(encoding="utf-8") as source, args.out.open("w", encoding="utf-8") as destination:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            config = dict(row.get("generation_config") or {})
            config["source_generation_capture_every"] = config.get("capture_every")
            config["capture_every"] = 1
            config["min_capture_step"] = 1
            config["label_source"] = "api_judge"
            config["feature_trace_protocol"] = "fixed-generation replay at every visible answer token"
            row["generation_config"] = config
            destination.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
    print(json.dumps({"input": str(args.input), "out": str(args.out), "records": written}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
