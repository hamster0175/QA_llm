#!/usr/bin/env bash
set -euo pipefail

DEVICE=${DEVICE:-cuda}
DATASETS=${DATASETS:-"halueval_qa_online triviaqa_online"}
METHOD=online_scalar_trajectory_v2_no_length
TOKEN_CHECKPOINTS=(1 2 4 8 16)
FRACTION_HORIZONS=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0)
PAIRS=("qwen2-7b-instruct:mistral-7b-instruct-v0.3" "mistral-7b-instruct-v0.3:qwen2-7b-instruct")

for dataset in $DATASETS; do
  for pair in "${PAIRS[@]}"; do
    source=${pair%%:*}
    target=${pair#*:}
    checkpoint="outputs/checkpoints/$source/${dataset}_effective_v3/$METHOD/horizon_logreg_standardized.pt"
    source_dev="outputs/features/$source/${dataset}_effective_v3/selected/$METHOD/dev.npz"
    target_dev="outputs/features/$target/${dataset}_effective_v3/selected/$METHOD/dev.npz"
    target_test="outputs/features/$target/${dataset}_effective_v3/selected/$METHOD/test.npz"
    out_root="outputs/analysis/cross_model_effective_v3/${source}_to_${target}/$dataset"
    for required in "$checkpoint" "$source_dev" "$target_dev" "$target_test"; do
      if [[ ! -f "$required" ]]; then
        echo "Missing strict cross-model input: $required" >&2
        exit 2
      fi
    done
    mkdir -p "$out_root"
    python -m qallmscan.online_generation_analysis \
      --checkpoint "$checkpoint" --features "$target_test" \
      --calibration-features "$source_dev" --out "$out_root/source_dev_calibrated.json" \
      --device "$DEVICE" --token-checkpoints "${TOKEN_CHECKPOINTS[@]}" \
      --horizons "${FRACTION_HORIZONS[@]}"
    python -m qallmscan.online_generation_analysis \
      --checkpoint "$checkpoint" --features "$target_test" \
      --calibration-features "$target_dev" --out "$out_root/target_dev_calibrated.json" \
      --device "$DEVICE" --token-checkpoints "${TOKEN_CHECKPOINTS[@]}" \
      --horizons "${FRACTION_HORIZONS[@]}"
  done
done
