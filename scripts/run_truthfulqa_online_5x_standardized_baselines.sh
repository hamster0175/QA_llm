#!/usr/bin/env bash
set -euo pipefail

DEVICE=${DEVICE:-cpu}
DETECTOR_CONFIG=${DETECTOR_CONFIG:-configs/detector_horizon_logreg_standardized.yaml}
FEATURE_ROOT=${FEATURE_ROOT:-outputs/features/llama-2-7b-hf/truthfulqa_online_5x}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-outputs/checkpoints/llama-2-7b-hf/truthfulqa_online_5x_standardized}
RESULT_ROOT=${RESULT_ROOT:-outputs/results/llama-2-7b-hf/truthfulqa_online_5x_standardized}
ANALYSIS_ROOT=${ANALYSIS_ROOT:-outputs/analysis/truthfulqa_online_5x_standardized}

mkdir -p "$FEATURE_ROOT/selected" "$FEATURE_ROOT/shuffled_prefix" "$CHECKPOINT_ROOT" "$RESULT_ROOT" "$ANALYSIS_ROOT"

methods=(
  online_length_only
  online_uncertainty_only
  online_scalar_no_length
  online_scalar_only
  online_trajectory_v2_only
  online_scalar_trajectory_v2
  online_generation_all
)

for method in "${methods[@]}"; do
  mkdir -p "$FEATURE_ROOT/selected/$method" "$CHECKPOINT_ROOT/$method" "$RESULT_ROOT/$method"
  for split in train test; do
    python -m qallmscan select-features       --features "$FEATURE_ROOT/trajectory_v2/${split}.npz"       --selection "configs/feature_training/${method}.json"       --out "$FEATURE_ROOT/selected/$method/${split}.npz"
  done
  python -m qallmscan train-horizon-detector     --config "$DETECTOR_CONFIG"     --features "$FEATURE_ROOT/selected/$method/train.npz"     --dev "$FEATURE_ROOT/selected/$method/test.npz"     --out "$CHECKPOINT_ROOT/$method/horizon_logreg_standardized.pt"     --device "$DEVICE"
  python -m qallmscan.online_generation_analysis     --checkpoint "$CHECKPOINT_ROOT/$method/horizon_logreg_standardized.pt"     --features "$FEATURE_ROOT/selected/$method/test.npz"     --out "$RESULT_ROOT/$method/answer_level.json"     --device "$DEVICE"
done

# Shuffled-label baseline: train on shuffled labels, evaluate on original test labels.
mkdir -p "$FEATURE_ROOT/selected/online_scalar_trajectory_v2_shuffled_label" "$CHECKPOINT_ROOT/online_scalar_trajectory_v2_shuffled_label" "$RESULT_ROOT/online_scalar_trajectory_v2_shuffled_label"
python -m qallmscan online-feature-transforms shuffle-labels   --features "$FEATURE_ROOT/selected/online_scalar_trajectory_v2/train.npz"   --out "$FEATURE_ROOT/selected/online_scalar_trajectory_v2_shuffled_label/train.npz"   --seed 42
python -m qallmscan train-horizon-detector   --config "$DETECTOR_CONFIG"   --features "$FEATURE_ROOT/selected/online_scalar_trajectory_v2_shuffled_label/train.npz"   --dev "$FEATURE_ROOT/selected/online_scalar_trajectory_v2/test.npz"   --out "$CHECKPOINT_ROOT/online_scalar_trajectory_v2_shuffled_label/horizon_logreg_standardized.pt"   --device "$DEVICE"
python -m qallmscan.online_generation_analysis   --checkpoint "$CHECKPOINT_ROOT/online_scalar_trajectory_v2_shuffled_label/horizon_logreg_standardized.pt"   --features "$FEATURE_ROOT/selected/online_scalar_trajectory_v2/test.npz"   --out "$RESULT_ROOT/online_scalar_trajectory_v2_shuffled_label/answer_level.json"   --device "$DEVICE"

# Shuffled-prefix baseline: destroy causal trajectory order before trajectory feature construction.
for split in train test; do
  python -m qallmscan online-feature-transforms trajectory     --features "$FEATURE_ROOT/deepseek/${split}.npz"     --out "$FEATURE_ROOT/shuffled_prefix/${split}.npz"     --recent-window 3     --shuffle-prefix-order     --seed 42
  python -m qallmscan select-features     --features "$FEATURE_ROOT/shuffled_prefix/${split}.npz"     --selection configs/feature_training/online_scalar_trajectory_v2.json     --out "$FEATURE_ROOT/selected/online_scalar_trajectory_v2_shuffled_prefix/${split}.npz"
done
mkdir -p "$CHECKPOINT_ROOT/online_scalar_trajectory_v2_shuffled_prefix" "$RESULT_ROOT/online_scalar_trajectory_v2_shuffled_prefix"
python -m qallmscan train-horizon-detector   --config "$DETECTOR_CONFIG"   --features "$FEATURE_ROOT/selected/online_scalar_trajectory_v2_shuffled_prefix/train.npz"   --dev "$FEATURE_ROOT/selected/online_scalar_trajectory_v2_shuffled_prefix/test.npz"   --out "$CHECKPOINT_ROOT/online_scalar_trajectory_v2_shuffled_prefix/horizon_logreg_standardized.pt"   --device "$DEVICE"
python -m qallmscan.online_generation_analysis   --checkpoint "$CHECKPOINT_ROOT/online_scalar_trajectory_v2_shuffled_prefix/horizon_logreg_standardized.pt"   --features "$FEATURE_ROOT/selected/online_scalar_trajectory_v2_shuffled_prefix/test.npz"   --out "$RESULT_ROOT/online_scalar_trajectory_v2_shuffled_prefix/answer_level.json"   --device "$DEVICE"

# Paired grouped bootstrap comparisons against primary confound baselines.
for baseline in online_uncertainty_only online_length_only online_scalar_no_length; do
  python -m qallmscan.online_bootstrap_compare     --baseline-checkpoint "$CHECKPOINT_ROOT/$baseline/horizon_logreg_standardized.pt"     --candidate-checkpoint "$CHECKPOINT_ROOT/online_scalar_trajectory_v2/horizon_logreg_standardized.pt"     --features "$FEATURE_ROOT/selected/online_scalar_trajectory_v2/test.npz"     --baseline-features "$FEATURE_ROOT/selected/$baseline/test.npz"     --candidate-features "$FEATURE_ROOT/selected/online_scalar_trajectory_v2/test.npz"     --out "$ANALYSIS_ROOT/bootstrap_${baseline}_vs_scalar_trajectory_v2.json"     --device "$DEVICE"     --resample-group question     --num-resamples 2000
 done
