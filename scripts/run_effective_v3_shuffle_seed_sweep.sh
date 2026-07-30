#!/usr/bin/env bash
set -euo pipefail

MODEL=${MODEL:-mistral-7b-instruct-v0.3}
DATASET=${DATASET:-triviaqa_online}
DEVICE=${DEVICE:-cpu}
SEEDS=${SEEDS:-"13 42 100 2026 3407"}
DETECTOR_CONFIG=${DETECTOR_CONFIG:-configs/detector_token_checkpoint_logreg_standardized.yaml}
TOKEN_CHECKPOINTS=(1 2 4 8 16)
CHECKPOINT_WEIGHTS=(4 3 2 1 1 1)
FRACTION_HORIZONS=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0)

source_root="outputs/features/$MODEL/$DATASET"
generation_root="outputs/generations/$MODEL/$DATASET"
work_root="outputs/features/$MODEL/${DATASET}_effective_v3_shuffle_seed_sweep"
canonical_selected="outputs/features/$MODEL/${DATASET}_effective_v3/selected/online_scalar_trajectory_v2_no_length"
checkpoint_root="outputs/checkpoints/$MODEL/${DATASET}_effective_v3_shuffle_seed_sweep"
result_root="outputs/results/$MODEL/${DATASET}_effective_v3_shuffle_seed_sweep"
analysis_root="outputs/analysis/$MODEL/${DATASET}_effective_v3_shuffle_seed_sweep"
mkdir -p "$work_root/effective" "$work_root/trajectory" "$work_root/split" "$work_root/selected" \
  "$checkpoint_root" "$result_root" "$analysis_root"

splits=(train test)
if [[ -f "$source_root/deepseek/dev.npz" ]]; then splits=(train dev test); fi
for split in "${splits[@]}"; do
  effective="$work_root/effective/$split.npz"
  trajectory="$work_root/trajectory/$split.npz"
  if [[ ! -f "$effective" ]]; then
    python -m qallmscan online-feature-transforms effective-time \
      --features "$source_root/deepseek/$split.npz" \
      --generations "$generation_root/${split}_deepseek.jsonl" \
      --out "$effective" --require-all
  fi
  if [[ ! -f "$trajectory" ]]; then
    python -m qallmscan online-feature-transforms trajectory \
      --features "$effective" --out "$trajectory" --recent-window 3 \
      --time-axis step --early-token-checkpoints "${TOKEN_CHECKPOINTS[@]}"
  fi
done

if [[ -f "$work_root/trajectory/dev.npz" ]]; then
  train_source="$work_root/trajectory/train.npz"
  dev_source="$work_root/trajectory/dev.npz"
else
  python -m qallmscan online-feature-transforms split \
    --features "$work_root/trajectory/train.npz" \
    --train-out "$work_root/split/train.npz" --dev-out "$work_root/split/dev.npz" \
    --dev-fraction 0.2 --seed 42 --group-by question
  train_source="$work_root/split/train.npz"
  dev_source="$work_root/split/dev.npz"
fi
test_source="$work_root/trajectory/test.npz"

original_train="$work_root/selected/original_train.npz"
if [[ ! -f "$original_train" ]]; then
  python -m qallmscan select-features \
    --features "$train_source" \
    --selection configs/feature_training/online_scalar_trajectory_v2_no_length.json \
    --out "$original_train"
fi
for split in dev test; do
  target="$work_root/selected/${split}.npz"
  canonical="$canonical_selected/${split}.npz"
  if [[ ! -f "$target" ]]; then
    if [[ -f "$canonical" ]]; then
      cp "$canonical" "$target"
    else
      source="$dev_source"
      [[ "$split" == test ]] && source="$test_source"
      python -m qallmscan select-features \
        --features "$source" \
        --selection configs/feature_training/online_scalar_trajectory_v2_no_length.json \
        --out "$target"
    fi
  fi
done

for seed in $SEEDS; do
  shuffled_raw="$work_root/split/train_shuffled_${seed}.npz"
  shuffled_dev_raw="$work_root/split/dev_shuffled_${seed}.npz"
  selected_train="$work_root/selected/train_shuffled_${seed}.npz"
  selected_training_dev="$work_root/selected/dev_train_shuffled_${seed}.npz"
  method="shuffled_label_seed_${seed}"
  checkpoint="$checkpoint_root/$method/horizon_logreg_standardized.pt"
  result="$result_root/$method/answer_level.json"
  if [[ ! -f "$shuffled_raw" ]]; then
    python -m qallmscan online-feature-transforms shuffle-labels \
      --features "$train_source" --out "$shuffled_raw" --seed "$seed"
  fi
  if [[ ! -f "$shuffled_dev_raw" ]]; then
    python -m qallmscan online-feature-transforms shuffle-labels \
      --features "$dev_source" --out "$shuffled_dev_raw" --seed "$((seed + 1))"
  fi
  if [[ ! -f "$selected_train" ]]; then
    python -m qallmscan select-features \
      --features "$shuffled_raw" \
      --selection configs/feature_training/online_scalar_trajectory_v2_no_length.json \
      --out "$selected_train"
  fi
  if [[ ! -f "$selected_training_dev" ]]; then
    python -m qallmscan select-features \
      --features "$shuffled_dev_raw" \
      --selection configs/feature_training/online_scalar_trajectory_v2_no_length.json \
      --out "$selected_training_dev"
  fi
  mkdir -p "$(dirname "$checkpoint")" "$(dirname "$result")"
  if [[ ! -f "$checkpoint" ]]; then
    python -m qallmscan train-horizon-detector \
      --config "$DETECTOR_CONFIG" --features "$selected_train" \
      --dev "$selected_training_dev" --out "$checkpoint" --device "$DEVICE" \
      --token-checkpoints "${TOKEN_CHECKPOINTS[@]}" \
      --checkpoint-weights "${CHECKPOINT_WEIGHTS[@]}"
  fi
  python -m qallmscan.online_generation_analysis \
    --checkpoint "$checkpoint" --features "$work_root/selected/test.npz" \
    --calibration-features "$work_root/selected/dev.npz" --out "$result" --device "$DEVICE" \
    --token-checkpoints "${TOKEN_CHECKPOINTS[@]}" --horizons "${FRACTION_HORIZONS[@]}"
  python -m qallmscan.online_shuffle_leakage_diagnosis \
    --train-features "$original_train" --shuffled-train-features "$selected_train" \
    --test-features "$work_root/selected/test.npz" --shuffled-result "$result" \
    --out "$analysis_root/${method}_diagnosis.json"
done

MODEL="$MODEL" DATASET="$DATASET" RESULT_ROOT="$result_root" ANALYSIS_ROOT="$analysis_root" \
python - <<'PY'
import csv
import json
import os
from pathlib import Path

root = Path(os.environ["RESULT_ROOT"])
analysis = Path(os.environ["ANALYSIS_ROOT"])
rows = []
for path in sorted(root.glob("*/answer_level.json")):
    payload = json.loads(path.read_text())
    diagnosis_path = analysis / f"{path.parent.name}_diagnosis.json"
    diagnosis = json.loads(diagnosis_path.read_text())
    row = {
        "model": os.environ["MODEL"],
        "dataset": os.environ["DATASET"],
        "seed": int(path.parent.name.rsplit("_", 1)[-1]),
        "final_last_auroc": payload["answer_level"]["last"]["auroc"],
        "final_mean_auroc": payload["answer_level"]["mean"]["auroc"],
        "final_top3_auroc": payload["answer_level"]["top3_mean"]["auroc"],
        "unchanged_label_fraction": diagnosis["label_shuffle"]["unchanged_fraction"],
        "shared_final_step_hashes": diagnosis["feature_duplicate_check"]["num_shared_final_step_hashes"],
        "dev_labels_shuffled_for_model_selection": True,
    }
    for checkpoint in (1, 2, 4, 8, 16):
        row[f"token_{checkpoint}_auroc"] = payload["token_checkpoint_metrics"][str(checkpoint)]["top3_mean"]["auroc"]
    rows.append(row)
mean_final = sum(row["final_top3_auroc"] for row in rows) / len(rows)
mean_last = sum(row["final_last_auroc"] for row in rows) / len(rows)
mean_answer = sum(row["final_mean_auroc"] for row in rows) / len(rows)
summary = {
    "model": os.environ["MODEL"],
    "dataset": os.environ["DATASET"],
    "num_seeds": len(rows),
    "rows": rows,
    "mean_final_top3_auroc": mean_final,
    "mean_final_last_auroc": mean_last,
    "mean_final_mean_auroc": mean_answer,
    "mean_token_1_auroc": sum(row["token_1_auroc"] for row in rows) / len(rows),
    "mean_instability_warning": mean_final > 0.58,
    "any_seed_above_0_58": any(row["final_top3_auroc"] > 0.58 for row in rows),
}
(analysis / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
with (analysis / "summary.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps(summary, ensure_ascii=False, indent=2))
PY

rm -rf "$work_root"
