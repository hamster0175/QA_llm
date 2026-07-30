#!/usr/bin/env bash
set -euo pipefail

DEVICE=${DEVICE:-cpu}
SEED=${SEED:-42}
DEV_FRACTION=${DEV_FRACTION:-0.2}
METHOD=${METHOD:-online_scalar_trajectory_v2}
DETECTOR_CONFIG=${DETECTOR_CONFIG:-configs/detector_horizon_logreg_standardized.yaml}
TRAIN_NAME=${TRAIN_NAME:-truthfulqa_online_generation_full_standardized}
TEST_NAME=${TEST_NAME:-halueval_qa_online}
TRAIN_FEATURE_ROOT=${TRAIN_FEATURE_ROOT:-outputs/features/llama-2-7b-hf/$TRAIN_NAME}
TEST_FEATURE_ROOT=${TEST_FEATURE_ROOT:-outputs/features/llama-2-7b-hf/$TEST_NAME}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-outputs/checkpoints/llama-2-7b-hf/cross_dataset_online/${TRAIN_NAME}_to_${TEST_NAME}/$METHOD}
RESULT_ROOT=${RESULT_ROOT:-outputs/results/llama-2-7b-hf/cross_dataset_online/${TRAIN_NAME}_to_${TEST_NAME}/$METHOD}
WORK_ROOT=${WORK_ROOT:-outputs/features/llama-2-7b-hf/cross_dataset_online/${TRAIN_NAME}_to_${TEST_NAME}/$METHOD}

mkdir -p "$WORK_ROOT" "$CHECKPOINT_ROOT" "$RESULT_ROOT"

train_selected="$TRAIN_FEATURE_ROOT/selected/$METHOD/train.npz"
test_selected="$TEST_FEATURE_ROOT/selected/$METHOD/test.npz"
# HaluEval standardized baselines store compact/selected files in a separate folder; accept that layout too.
if [[ ! -f "$train_selected" && -f "$TRAIN_FEATURE_ROOT/selected_standardized_baselines/$METHOD/train.npz" ]]; then
  train_selected="$TRAIN_FEATURE_ROOT/selected_standardized_baselines/$METHOD/train.npz"
fi
if [[ ! -f "$test_selected" && -f "$TEST_FEATURE_ROOT/selected_standardized_baselines/$METHOD/test.npz" ]]; then
  test_selected="$TEST_FEATURE_ROOT/selected_standardized_baselines/$METHOD/test.npz"
fi
if [[ ! -f "$train_selected" ]]; then
  echo "Missing source train features: $train_selected" >&2
  exit 1
fi
if [[ ! -f "$test_selected" ]]; then
  echo "Missing target test features: $test_selected" >&2
  exit 1
fi

if [[ ! -f "$WORK_ROOT/train_compact.npz" ]]; then
  python -m qallmscan online-feature-transforms compact-diagnostics     --features "$train_selected"     --out "$WORK_ROOT/train_compact.npz"
fi
if [[ ! -f "$WORK_ROOT/test_compact.npz" ]]; then
  python -m qallmscan online-feature-transforms compact-diagnostics     --features "$test_selected"     --out "$WORK_ROOT/test_compact.npz"
fi
if [[ ! -f "$WORK_ROOT/train_core.npz" || ! -f "$WORK_ROOT/dev.npz" ]]; then
  python -m qallmscan online-feature-transforms split     --features "$WORK_ROOT/train_compact.npz"     --train-out "$WORK_ROOT/train_core.npz"     --dev-out "$WORK_ROOT/dev.npz"     --dev-fraction "$DEV_FRACTION"     --group-by question     --seed "$SEED"
fi

checkpoint="$CHECKPOINT_ROOT/horizon_logreg_standardized.pt"
if [[ ! -f "$checkpoint" ]]; then
  python -m qallmscan train-horizon-detector     --config "$DETECTOR_CONFIG"     --features "$WORK_ROOT/train_core.npz"     --dev "$WORK_ROOT/dev.npz"     --out "$checkpoint"     --device "$DEVICE"
fi
python -m qallmscan.online_generation_analysis   --checkpoint "$checkpoint"   --features "$WORK_ROOT/test_compact.npz"   --calibration-features "$WORK_ROOT/dev.npz"   --out "$RESULT_ROOT/answer_level.json"   --device "$DEVICE"

echo "Cross-dataset online transfer complete: $TRAIN_NAME -> $TEST_NAME ($METHOD)"
