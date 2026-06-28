#!/usr/bin/env bash
set -euo pipefail

DETECTOR_CONFIG=${DETECTOR_CONFIG:-configs/detector_horizon_logreg_standardized.yaml}
DEVICE=${DEVICE:-cuda}
SEED=${SEED:-42}
NUM_BOOTSTRAP=${NUM_BOOTSTRAP:-2000}

FEATURE_ROOT=${FEATURE_ROOT:-outputs/features/llama-2-7b-hf/triviaqa_online}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-outputs/checkpoints/llama-2-7b-hf/triviaqa_online_standardized_baselines}
RESULT_ROOT=${RESULT_ROOT:-outputs/results/llama-2-7b-hf/triviaqa_online_standardized_baselines}
ANALYSIS_ROOT=${ANALYSIS_ROOT:-outputs/analysis/triviaqa_online_standardized_baselines}
SELECTED_ROOT=${SELECTED_ROOT:-$FEATURE_ROOT/selected_standardized_baselines}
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

mkdir -p "$SELECTED_ROOT" "$CHECKPOINT_ROOT" "$RESULT_ROOT" "$ANALYSIS_ROOT"

ensure_selected() {
  local method=$1
  local split=$2
  local out_file="$SELECTED_ROOT/$method/${split}.npz"
  mkdir -p "$SELECTED_ROOT/$method"
  if [[ ! -f "$out_file" ]]; then
    python -m qallmscan select-features \
      --features "$FEATURE_ROOT/compact/${split}.npz" \
      --selection "configs/feature_training/${method}.json" \
      --out "$out_file"
  fi
}

run_method() {
  local method=$1
  local checkpoint="$CHECKPOINT_ROOT/$method/horizon_logreg_standardized.pt"
  local result="$RESULT_ROOT/$method/answer_level.json"
  mkdir -p "$CHECKPOINT_ROOT/$method" "$RESULT_ROOT/$method"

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

  # Keep test features for paired bootstrap; train/dev are reconstructable.
  rm -f "$SELECTED_ROOT/$method/train.npz" "$SELECTED_ROOT/$method/dev.npz"
}

for method in "${methods[@]}"; do
  run_method "$method"
done

shuffle_method="online_scalar_trajectory_v2_shuffled_label"
mkdir -p "$SELECTED_ROOT/$shuffle_method" "$CHECKPOINT_ROOT/$shuffle_method" "$RESULT_ROOT/$shuffle_method"
if [[ ! -f "$CHECKPOINT_ROOT/$shuffle_method/horizon_logreg_standardized.pt" || ! -f "$RESULT_ROOT/$shuffle_method/answer_level.json" ]]; then
  ensure_selected "$PRIMARY_METHOD" train
  ensure_selected "$PRIMARY_METHOD" dev
  ensure_selected "$PRIMARY_METHOD" test
  if [[ ! -f "$SELECTED_ROOT/$shuffle_method/train.npz" ]]; then
    python -m qallmscan online-feature-transforms shuffle-labels \
      --features "$SELECTED_ROOT/$PRIMARY_METHOD/train.npz" \
      --out "$SELECTED_ROOT/$shuffle_method/train.npz" \
      --seed "$SEED"
  fi
fi

checkpoint="$CHECKPOINT_ROOT/$shuffle_method/horizon_logreg_standardized.pt"
result="$RESULT_ROOT/$shuffle_method/answer_level.json"
if [[ ! -f "$checkpoint" ]]; then
  python -m qallmscan train-horizon-detector \
    --config "$DETECTOR_CONFIG" \
    --features "$SELECTED_ROOT/$shuffle_method/train.npz" \
    --dev "$SELECTED_ROOT/$PRIMARY_METHOD/dev.npz" \
    --out "$checkpoint" \
    --device "$DEVICE"
fi
if [[ ! -f "$result" ]]; then
  python -m qallmscan.online_generation_analysis \
    --checkpoint "$checkpoint" \
    --features "$SELECTED_ROOT/$PRIMARY_METHOD/test.npz" \
    --calibration-features "$SELECTED_ROOT/$PRIMARY_METHOD/dev.npz" \
    --out "$result" \
    --device "$DEVICE"
fi
rm -f "$SELECTED_ROOT/$shuffle_method/train.npz"
rm -f "$SELECTED_ROOT/$PRIMARY_METHOD/train.npz" "$SELECTED_ROOT/$PRIMARY_METHOD/dev.npz"

for method in "${methods[@]}"; do
  ensure_selected "$method" test
done
ensure_selected "$PRIMARY_METHOD" test

for baseline in online_uncertainty_only online_length_only online_scalar_only online_scalar_no_length online_scalar_trajectory_v2_no_length online_trajectory_v2_only; do
  python -m qallmscan.online_bootstrap_compare \
    --baseline-checkpoint "$CHECKPOINT_ROOT/$baseline/horizon_logreg_standardized.pt" \
    --candidate-checkpoint "$CHECKPOINT_ROOT/$PRIMARY_METHOD/horizon_logreg_standardized.pt" \
    --features "$SELECTED_ROOT/$PRIMARY_METHOD/test.npz" \
    --baseline-features "$SELECTED_ROOT/$baseline/test.npz" \
    --candidate-features "$SELECTED_ROOT/$PRIMARY_METHOD/test.npz" \
    --out "$ANALYSIS_ROOT/bootstrap_${baseline}_vs_${PRIMARY_METHOD}.json" \
    --device "$DEVICE" \
    --resample-group question \
    --num-resamples "$NUM_BOOTSTRAP"
done

python -m qallmscan.online_result_table \
  --results-root "$RESULT_ROOT" \
  --out-json "$ANALYSIS_ROOT/summary.json" \
  --out-csv "$ANALYSIS_ROOT/summary.csv"

echo "TriviaQA standardized baseline matrix resumed and completed. Results: $RESULT_ROOT"
