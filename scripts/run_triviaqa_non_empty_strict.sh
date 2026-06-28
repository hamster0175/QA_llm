#!/usr/bin/env bash
set -euo pipefail

DEVICE=${DEVICE:-cuda}
DETECTOR_CONFIG=${DETECTOR_CONFIG:-configs/detector_horizon_logreg_standardized.yaml}
NUM_BOOTSTRAP=${NUM_BOOTSTRAP:-2000}
SEED=${SEED:-42}

BASE_FEATURE_ROOT=${BASE_FEATURE_ROOT:-outputs/features/llama-2-7b-hf/triviaqa_online}
BASE_CHECKPOINT_ROOT=${BASE_CHECKPOINT_ROOT:-outputs/checkpoints/llama-2-7b-hf/triviaqa_online_standardized_baselines}
GEN_ROOT=${GEN_ROOT:-outputs/generations/triviaqa_online}

STRICT_FEATURE_ROOT=${STRICT_FEATURE_ROOT:-outputs/features/llama-2-7b-hf/triviaqa_online_non_empty_strict}
STRICT_CHECKPOINT_ROOT=${STRICT_CHECKPOINT_ROOT:-outputs/checkpoints/llama-2-7b-hf/triviaqa_online_non_empty_strict}
STRICT_RESULT_ROOT=${STRICT_RESULT_ROOT:-outputs/results/llama-2-7b-hf/triviaqa_online_non_empty_strict}
STRICT_ANALYSIS_ROOT=${STRICT_ANALYSIS_ROOT:-outputs/analysis/triviaqa_online_non_empty_strict}
SELECTED_ROOT=${SELECTED_ROOT:-$STRICT_FEATURE_ROOT/selected}
PRIMARY_METHOD=${PRIMARY_METHOD:-online_scalar_trajectory_v2}

methods=(
  online_length_only
  online_uncertainty_only
  online_scalar_only
  online_trajectory_v2_only
  online_scalar_no_length
  online_scalar_trajectory_v2_no_length
  online_scalar_trajectory_v2
)

mkdir -p "$STRICT_FEATURE_ROOT/compact" "$SELECTED_ROOT" \
  "$STRICT_CHECKPOINT_ROOT" "$STRICT_RESULT_ROOT" "$STRICT_ANALYSIS_ROOT"

ensure_strict_compact() {
  local split=$1
  local out_file="$STRICT_FEATURE_ROOT/compact/${split}.npz"
  if [[ ! -f "$out_file" ]]; then
    python -m qallmscan online-feature-transforms filter-generations \
      --features "$BASE_FEATURE_ROOT/compact/${split}.npz" \
      --generations "$GEN_ROOT/${split}_deepseek.jsonl" \
      --out "$out_file" \
      --min-answer-words 1 \
      --require-all
  fi
}

ensure_selected() {
  local method=$1
  local split=$2
  ensure_strict_compact "$split"
  local out_file="$SELECTED_ROOT/$method/${split}.npz"
  mkdir -p "$SELECTED_ROOT/$method"
  if [[ ! -f "$out_file" ]]; then
    python -m qallmscan select-features \
      --features "$STRICT_FEATURE_ROOT/compact/${split}.npz" \
      --selection "configs/feature_training/${method}.json" \
      --out "$out_file"
  fi
}

run_method() {
  local method=$1
  local checkpoint="$STRICT_CHECKPOINT_ROOT/$method/horizon_logreg_standardized.pt"
  local result="$STRICT_RESULT_ROOT/$method/answer_level.json"
  mkdir -p "$STRICT_CHECKPOINT_ROOT/$method" "$STRICT_RESULT_ROOT/$method"

  if [[ ! -f "$checkpoint" || ! -f "$result" ]]; then
    ensure_selected "$method" train
    ensure_selected "$method" dev
    ensure_selected "$method" test
  fi

  if [[ ! -f "$checkpoint" ]]; then
    python -m qallmscan train-horizon-detector \
      --config "$DETECTOR_CONFIG" \
      --features "$SELECTED_ROOT/$method/train.npz" \
      --dev "$SELECTED_ROOT/$method/dev.npz" \
      --out "$checkpoint" \
      --device "$DEVICE"
  fi

  if [[ ! -f "$result" ]]; then
    python -m qallmscan.online_generation_analysis \
      --checkpoint "$checkpoint" \
      --features "$SELECTED_ROOT/$method/test.npz" \
      --calibration-features "$SELECTED_ROOT/$method/dev.npz" \
      --out "$result" \
      --device "$DEVICE"
  fi

  # Train/dev selected files are reconstructable. Keep test selected for paired bootstrap.
  rm -f "$SELECTED_ROOT/$method/train.npz" "$SELECTED_ROOT/$method/dev.npz"
}

for method in "${methods[@]}"; do
  run_method "$method"
done

mkdir -p "$STRICT_RESULT_ROOT/full_checkpoint_filtered_eval"
ensure_selected "$PRIMARY_METHOD" dev
ensure_selected "$PRIMARY_METHOD" test
python -m qallmscan.online_generation_analysis \
  --checkpoint "$BASE_CHECKPOINT_ROOT/$PRIMARY_METHOD/horizon_logreg_standardized.pt" \
  --features "$SELECTED_ROOT/$PRIMARY_METHOD/test.npz" \
  --calibration-features "$SELECTED_ROOT/$PRIMARY_METHOD/dev.npz" \
  --out "$STRICT_RESULT_ROOT/full_checkpoint_filtered_eval/answer_level.json" \
  --device "$DEVICE"
rm -f "$SELECTED_ROOT/$PRIMARY_METHOD/dev.npz"

shuffle_method="online_scalar_trajectory_v2_shuffled_label"
mkdir -p "$SELECTED_ROOT/$shuffle_method" "$STRICT_CHECKPOINT_ROOT/$shuffle_method" "$STRICT_RESULT_ROOT/$shuffle_method"
ensure_selected "$PRIMARY_METHOD" train
ensure_selected "$PRIMARY_METHOD" dev
ensure_selected "$PRIMARY_METHOD" test
if [[ ! -f "$SELECTED_ROOT/$shuffle_method/train.npz" ]]; then
  python -m qallmscan online-feature-transforms shuffle-labels \
    --features "$SELECTED_ROOT/$PRIMARY_METHOD/train.npz" \
    --out "$SELECTED_ROOT/$shuffle_method/train.npz" \
    --seed "$SEED"
fi
checkpoint="$STRICT_CHECKPOINT_ROOT/$shuffle_method/horizon_logreg_standardized.pt"
result="$STRICT_RESULT_ROOT/$shuffle_method/answer_level.json"
if [[ ! -f "$checkpoint" ]]; then
  python -m qallmscan train-horizon-detector \
    --config "$DETECTOR_CONFIG" \
    --features "$SELECTED_ROOT/$shuffle_method/train.npz" \
    --dev "$SELECTED_ROOT/$PRIMARY_METHOD/dev.npz" \
    --out "$checkpoint" \
    --device "$DEVICE"
fi
python -m qallmscan.online_generation_analysis \
  --checkpoint "$checkpoint" \
  --features "$SELECTED_ROOT/$PRIMARY_METHOD/test.npz" \
  --calibration-features "$SELECTED_ROOT/$PRIMARY_METHOD/dev.npz" \
  --out "$result" \
  --device "$DEVICE"
rm -f "$SELECTED_ROOT/$shuffle_method/train.npz"
rm -f "$SELECTED_ROOT/$PRIMARY_METHOD/train.npz" "$SELECTED_ROOT/$PRIMARY_METHOD/dev.npz"

for method in "${methods[@]}"; do
  ensure_selected "$method" test
done
ensure_selected "$PRIMARY_METHOD" test

for baseline in online_uncertainty_only online_length_only online_scalar_only online_scalar_no_length online_scalar_trajectory_v2_no_length online_trajectory_v2_only; do
  python -m qallmscan.online_bootstrap_compare \
    --baseline-checkpoint "$STRICT_CHECKPOINT_ROOT/$baseline/horizon_logreg_standardized.pt" \
    --candidate-checkpoint "$STRICT_CHECKPOINT_ROOT/$PRIMARY_METHOD/horizon_logreg_standardized.pt" \
    --features "$SELECTED_ROOT/$PRIMARY_METHOD/test.npz" \
    --baseline-features "$SELECTED_ROOT/$baseline/test.npz" \
    --candidate-features "$SELECTED_ROOT/$PRIMARY_METHOD/test.npz" \
    --out "$STRICT_ANALYSIS_ROOT/bootstrap_${baseline}_vs_${PRIMARY_METHOD}.json" \
    --device "$DEVICE" \
    --resample-group question \
    --num-resamples "$NUM_BOOTSTRAP"
done

python -m qallmscan.generation_failure_baseline \
  --generations "$GEN_ROOT/test_deepseek.jsonl" \
  --out "$STRICT_ANALYSIS_ROOT/generation_failure_oracle_baselines.json"

python -m qallmscan.online_result_table \
  --results-root "$STRICT_RESULT_ROOT" \
  --out-json "$STRICT_ANALYSIS_ROOT/summary.json" \
  --out-csv "$STRICT_ANALYSIS_ROOT/summary.csv"

echo "TriviaQA non-empty strict experiment complete: $STRICT_RESULT_ROOT"
