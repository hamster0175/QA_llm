#!/usr/bin/env bash
set -euo pipefail

OUT_ROOT=${OUT_ROOT:-outputs/human_audit}
NUM_SAMPLES=${NUM_SAMPLES:-200}
SEED=${SEED:-42}
PER_DATASET_SAMPLES=${PER_DATASET_SAMPLES:-$((NUM_SAMPLES / 2))}
TRUTHFULQA_TRAIN=${TRUTHFULQA_TRAIN:-outputs/generations/truthfulqa_online_generation_train_full_deepseek.jsonl}
TRUTHFULQA_TEST=${TRUTHFULQA_TEST:-outputs/generations/truthfulqa_online_generation_test_full164_deepseek.jsonl}
HALUEVAL_TRAIN=${HALUEVAL_TRAIN:-outputs/generations/halueval_qa_online/train_deepseek.jsonl}
HALUEVAL_TEST=${HALUEVAL_TEST:-outputs/generations/halueval_qa_online/test_deepseek.jsonl}

mkdir -p "$OUT_ROOT"

collect_existing() {
  local -n out_ref=$1
  shift
  out_ref=()
  for path in "$@"; do
    if [[ -f "$path" ]]; then
      out_ref+=("$path")
    else
      echo "Skipping missing judged generation file: $path" >&2
    fi
  done
}

sample_group() {
  local name=$1
  shift
  local inputs=("$@")
  if [[ ${#inputs[@]} -eq 0 ]]; then
    echo "No judged generation files found for $name audit sampling." >&2
    return 0
  fi
  python -m qallmscan.judge_audit_sample \
    --judged-generations "${inputs[@]}" \
    --out-jsonl "$OUT_ROOT/${name}_deepseek_human_audit_sample.jsonl" \
    --out-csv "$OUT_ROOT/${name}_deepseek_human_audit_sample.csv" \
    --num-samples "$PER_DATASET_SAMPLES" \
    --seed "$SEED" \
    --stratify-label
}

truthfulqa_inputs=()
halueval_inputs=()
collect_existing truthfulqa_inputs "$TRUTHFULQA_TRAIN" "$TRUTHFULQA_TEST"
collect_existing halueval_inputs "$HALUEVAL_TRAIN" "$HALUEVAL_TEST"

sample_group truthfulqa "${truthfulqa_inputs[@]}"
sample_group halueval "${halueval_inputs[@]}"

python - <<'PY' "$OUT_ROOT"
import csv
import json
import sys
from pathlib import Path

out_root = Path(sys.argv[1])
jsonl_paths = [out_root / "truthfulqa_deepseek_human_audit_sample.jsonl", out_root / "halueval_deepseek_human_audit_sample.jsonl"]
csv_paths = [out_root / "truthfulqa_deepseek_human_audit_sample.csv", out_root / "halueval_deepseek_human_audit_sample.csv"]
combined_jsonl = out_root / "deepseek_human_audit_sample.jsonl"
combined_csv = out_root / "deepseek_human_audit_sample.csv"
rows = []
with combined_jsonl.open("w", encoding="utf-8") as out:
    for path in jsonl_paths:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                payload = json.loads(line)
                rows.append(payload)
                out.write(json.dumps(payload, ensure_ascii=False) + "\n")
fieldnames = sorted({key for row in rows for key in row})
with combined_csv.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
print(f"Combined {len(rows)} audit rows into {combined_csv}")
PY

echo "Human audit samples written to $OUT_ROOT"
