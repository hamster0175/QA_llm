#!/usr/bin/env bash
set -euo pipefail

DEVICE=${DEVICE:-cuda}
DETECTOR_CONFIG=${DETECTOR_CONFIG:-configs/detector_horizon_logreg_standardized.yaml}
NUM_BOOTSTRAP=${NUM_BOOTSTRAP:-2000}
SEED=${SEED:-42}

BASE_FEATURE_ROOT=${BASE_FEATURE_ROOT:-outputs/features/llama-2-7b-hf/sciq_online}
BASE_CHECKPOINT_ROOT=${BASE_CHECKPOINT_ROOT:-outputs/checkpoints/llama-2-7b-hf/sciq_online_standardized_baselines}
BASE_RESULT_ROOT=${BASE_RESULT_ROOT:-outputs/results/llama-2-7b-hf/sciq_online_standardized_baselines}
GEN_ROOT=${GEN_ROOT:-outputs/generations/sciq_online}

STRICT_FEATURE_ROOT=${STRICT_FEATURE_ROOT:-outputs/features/llama-2-7b-hf/sciq_online_non_empty_strict}
STRICT_CHECKPOINT_ROOT=${STRICT_CHECKPOINT_ROOT:-outputs/checkpoints/llama-2-7b-hf/sciq_online_non_empty_strict}
STRICT_RESULT_ROOT=${STRICT_RESULT_ROOT:-outputs/results/llama-2-7b-hf/sciq_online_non_empty_strict}
STRICT_ANALYSIS_ROOT=${STRICT_ANALYSIS_ROOT:-outputs/analysis/sciq_online_non_empty_strict}
PRIMARY_METHOD=online_scalar_trajectory_v2

methods=(
  online_length_only
  online_uncertainty_only
  online_scalar_only
  online_trajectory_v2_only
  online_scalar_no_length
  online_scalar_trajectory_v2_no_length
  online_scalar_trajectory_v2
)

mkdir -p "$STRICT_FEATURE_ROOT/compact" "$STRICT_FEATURE_ROOT/selected" \
  "$STRICT_CHECKPOINT_ROOT" "$STRICT_RESULT_ROOT" "$STRICT_ANALYSIS_ROOT"

for split in train dev test; do
  python -m qallmscan online-feature-transforms filter-generations \
    --features "$BASE_FEATURE_ROOT/compact/${split}.npz" \
    --generations "$GEN_ROOT/${split}_deepseek.jsonl" \
    --out "$STRICT_FEATURE_ROOT/compact/${split}.npz" \
    --min-answer-words 1 \
    --require-all

done

for method in "${methods[@]}"; do
  mkdir -p "$STRICT_FEATURE_ROOT/selected/$method" "$STRICT_CHECKPOINT_ROOT/$method" "$STRICT_RESULT_ROOT/$method"
  for split in train dev test; do
    python -m qallmscan select-features \
      --features "$STRICT_FEATURE_ROOT/compact/${split}.npz" \
      --selection "configs/feature_training/${method}.json" \
      --out "$STRICT_FEATURE_ROOT/selected/$method/${split}.npz"
  done

  checkpoint="$STRICT_CHECKPOINT_ROOT/$method/horizon_logreg_standardized.pt"
  python -m qallmscan train-horizon-detector \
    --config "$DETECTOR_CONFIG" \
    --features "$STRICT_FEATURE_ROOT/selected/$method/train.npz" \
    --dev "$STRICT_FEATURE_ROOT/selected/$method/dev.npz" \
    --out "$checkpoint" \
    --device "$DEVICE"

  python -m qallmscan.online_generation_analysis \
    --checkpoint "$checkpoint" \
    --features "$STRICT_FEATURE_ROOT/selected/$method/test.npz" \
    --calibration-features "$STRICT_FEATURE_ROOT/selected/$method/dev.npz" \
    --out "$STRICT_RESULT_ROOT/$method/answer_level.json" \
    --device "$DEVICE"
done

mkdir -p "$STRICT_RESULT_ROOT/full_checkpoint_filtered_eval"
python -m qallmscan.online_generation_analysis \
  --checkpoint "$BASE_CHECKPOINT_ROOT/$PRIMARY_METHOD/horizon_logreg_standardized.pt" \
  --features "$STRICT_FEATURE_ROOT/selected/$PRIMARY_METHOD/test.npz" \
  --calibration-features "$STRICT_FEATURE_ROOT/selected/$PRIMARY_METHOD/dev.npz" \
  --out "$STRICT_RESULT_ROOT/full_checkpoint_filtered_eval/answer_level.json" \
  --device "$DEVICE"

for min_words in 3 6; do
  slice="length_ge_${min_words}"
  mkdir -p "$STRICT_FEATURE_ROOT/slices/$slice" "$STRICT_RESULT_ROOT/$slice"
  python -m qallmscan online-feature-transforms filter-generations \
    --features "$BASE_FEATURE_ROOT/compact/test.npz" \
    --generations "$GEN_ROOT/test_deepseek.jsonl" \
    --out "$STRICT_FEATURE_ROOT/slices/$slice/compact_test.npz" \
    --min-answer-words "$min_words" \
    --require-all
  python -m qallmscan select-features \
    --features "$STRICT_FEATURE_ROOT/slices/$slice/compact_test.npz" \
    --selection "configs/feature_training/${PRIMARY_METHOD}.json" \
    --out "$STRICT_FEATURE_ROOT/slices/$slice/test.npz"
  python -m qallmscan.online_generation_analysis \
    --checkpoint "$STRICT_CHECKPOINT_ROOT/$PRIMARY_METHOD/horizon_logreg_standardized.pt" \
    --features "$STRICT_FEATURE_ROOT/slices/$slice/test.npz" \
    --calibration-features "$STRICT_FEATURE_ROOT/selected/$PRIMARY_METHOD/dev.npz" \
    --out "$STRICT_RESULT_ROOT/$slice/answer_level.json" \
    --device "$DEVICE"
done

shuffle_method="online_scalar_trajectory_v2_shuffled_label"
mkdir -p "$STRICT_FEATURE_ROOT/selected/$shuffle_method" "$STRICT_CHECKPOINT_ROOT/$shuffle_method" "$STRICT_RESULT_ROOT/$shuffle_method"
if [[ ! -f "$STRICT_FEATURE_ROOT/selected/$shuffle_method/train.npz" ]]; then
  python -m qallmscan online-feature-transforms shuffle-labels \
    --features "$STRICT_FEATURE_ROOT/selected/$PRIMARY_METHOD/train.npz" \
    --out "$STRICT_FEATURE_ROOT/selected/$shuffle_method/train.npz" \
    --seed "$SEED"
fi
for split in dev test; do
  if [[ ! -f "$STRICT_FEATURE_ROOT/selected/$shuffle_method/${split}.npz" ]]; then
    cp "$STRICT_FEATURE_ROOT/selected/$PRIMARY_METHOD/${split}.npz" "$STRICT_FEATURE_ROOT/selected/$shuffle_method/${split}.npz"
  fi
done
checkpoint="$STRICT_CHECKPOINT_ROOT/$shuffle_method/horizon_logreg_standardized.pt"
result="$STRICT_RESULT_ROOT/$shuffle_method/answer_level.json"
if [[ ! -f "$checkpoint" ]]; then
  python -m qallmscan train-horizon-detector \
    --config "$DETECTOR_CONFIG" \
    --features "$STRICT_FEATURE_ROOT/selected/$shuffle_method/train.npz" \
    --dev "$STRICT_FEATURE_ROOT/selected/$shuffle_method/dev.npz" \
    --out "$checkpoint" \
    --device "$DEVICE"
fi
python -m qallmscan.online_generation_analysis \
  --checkpoint "$checkpoint" \
  --features "$STRICT_FEATURE_ROOT/selected/$shuffle_method/test.npz" \
  --calibration-features "$STRICT_FEATURE_ROOT/selected/$shuffle_method/dev.npz" \
  --out "$result" \
  --device "$DEVICE"

for baseline in online_uncertainty_only online_length_only online_scalar_only online_scalar_no_length online_scalar_trajectory_v2_no_length online_trajectory_v2_only; do
  python -m qallmscan.online_bootstrap_compare \
    --baseline-checkpoint "$STRICT_CHECKPOINT_ROOT/$baseline/horizon_logreg_standardized.pt" \
    --candidate-checkpoint "$STRICT_CHECKPOINT_ROOT/$PRIMARY_METHOD/horizon_logreg_standardized.pt" \
    --features "$STRICT_FEATURE_ROOT/selected/$PRIMARY_METHOD/test.npz" \
    --baseline-features "$STRICT_FEATURE_ROOT/selected/$baseline/test.npz" \
    --candidate-features "$STRICT_FEATURE_ROOT/selected/$PRIMARY_METHOD/test.npz" \
    --out "$STRICT_ANALYSIS_ROOT/bootstrap_${baseline}_vs_${PRIMARY_METHOD}.json" \
    --device "$DEVICE" \
    --resample-group question \
    --num-resamples "$NUM_BOOTSTRAP"
done

python -m qallmscan.generation_failure_baseline \
  --generations "$GEN_ROOT/test_deepseek.jsonl" \
  --out "$STRICT_ANALYSIS_ROOT/generation_failure_oracle_baselines.json"

python -m qallmscan.online_interpretability \
  --result "$STRICT_RESULT_ROOT/$PRIMARY_METHOD/answer_level.json" \
  --generations "$GEN_ROOT/test_deepseek.jsonl" \
  --out-dir "$STRICT_ANALYSIS_ROOT/interpretability_filtered_retrain" \
  --device "$DEVICE" \
  --num-cases 10

python -m qallmscan.online_interpretability \
  --result "$BASE_RESULT_ROOT/$PRIMARY_METHOD/answer_level.json" \
  --generations "$GEN_ROOT/test_deepseek.jsonl" \
  --out-dir "$STRICT_ANALYSIS_ROOT/interpretability_full" \
  --device "$DEVICE" \
  --num-cases 10

python -m qallmscan.online_result_table \
  --results-root "$STRICT_RESULT_ROOT" \
  --out-json "$STRICT_ANALYSIS_ROOT/summary.json" \
  --out-csv "$STRICT_ANALYSIS_ROOT/summary.csv"

echo "SciQ non-empty strict experiment complete: $STRICT_RESULT_ROOT"
