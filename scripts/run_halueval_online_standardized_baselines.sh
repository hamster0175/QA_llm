#!/usr/bin/env bash
set -euo pipefail

DEVICE=${DEVICE:-cpu}
SEED=${SEED:-42}
DEV_FRACTION=${DEV_FRACTION:-0.2}
NUM_BOOTSTRAP=${NUM_BOOTSTRAP:-2000}
DETECTOR_CONFIG=${DETECTOR_CONFIG:-configs/detector_horizon_logreg_standardized.yaml}
FEATURE_ROOT=${FEATURE_ROOT:-outputs/features/llama-2-7b-hf/halueval_qa_online}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-outputs/checkpoints/llama-2-7b-hf/halueval_qa_online_standardized_baselines}
RESULT_ROOT=${RESULT_ROOT:-outputs/results/llama-2-7b-hf/halueval_qa_online_standardized_baselines}
ANALYSIS_ROOT=${ANALYSIS_ROOT:-outputs/analysis/halueval_qa_online_standardized_baselines}
PRIMARY_METHOD=${PRIMARY_METHOD:-online_scalar_trajectory_v2}
RUN_SHUFFLED_PREFIX=${RUN_SHUFFLED_PREFIX:-0}
COMPACT_ROOT=${COMPACT_ROOT:-$FEATURE_ROOT/compact/$PRIMARY_METHOD}
SPLIT_ROOT=${SPLIT_ROOT:-$FEATURE_ROOT/dev_split/$PRIMARY_METHOD}
SELECTED_ROOT=${SELECTED_ROOT:-$FEATURE_ROOT/selected_standardized_baselines}

mkdir -p "$COMPACT_ROOT" "$SPLIT_ROOT" "$SELECTED_ROOT" "$CHECKPOINT_ROOT" "$RESULT_ROOT" "$ANALYSIS_ROOT"

for split in train test; do
  src="$FEATURE_ROOT/selected/$PRIMARY_METHOD/${split}.npz"
  compact="$COMPACT_ROOT/${split}.npz"
  if [[ ! -f "$src" ]]; then
    echo "Missing primary selected feature file: $src" >&2
    exit 1
  fi
  if [[ ! -f "$compact" ]]; then
    python -m qallmscan online-feature-transforms compact-diagnostics       --features "$src"       --out "$compact"
  fi
done

if [[ ! -f "$SPLIT_ROOT/train.npz" || ! -f "$SPLIT_ROOT/dev.npz" ]]; then
  python -m qallmscan online-feature-transforms split     --features "$COMPACT_ROOT/train.npz"     --train-out "$SPLIT_ROOT/train.npz"     --dev-out "$SPLIT_ROOT/dev.npz"     --dev-fraction "$DEV_FRACTION"     --group-by question     --seed "$SEED"
fi

methods=(
  online_length_only
  online_uncertainty_only
  online_scalar_only
  online_trajectory_v2_only
  online_scalar_no_length
  online_scalar_trajectory_v2
  online_scalar_trajectory_v2_no_length
)

for method in "${methods[@]}"; do
  mkdir -p "$SELECTED_ROOT/$method" "$CHECKPOINT_ROOT/$method" "$RESULT_ROOT/$method"
  for split in train dev test; do
    case "$split" in
      train) source_file="$SPLIT_ROOT/train.npz" ;;
      dev) source_file="$SPLIT_ROOT/dev.npz" ;;
      test) source_file="$COMPACT_ROOT/test.npz" ;;
    esac
    out_file="$SELECTED_ROOT/$method/${split}.npz"
    if [[ ! -f "$out_file" ]]; then
      python -m qallmscan select-features         --features "$source_file"         --selection "configs/feature_training/${method}.json"         --out "$out_file"
    fi
  done
  checkpoint="$CHECKPOINT_ROOT/$method/horizon_logreg_standardized.pt"
  result="$RESULT_ROOT/$method/answer_level.json"
  if [[ ! -f "$checkpoint" ]]; then
    python -m qallmscan train-horizon-detector       --config "$DETECTOR_CONFIG"       --features "$SELECTED_ROOT/$method/train.npz"       --dev "$SELECTED_ROOT/$method/dev.npz"       --out "$checkpoint"       --device "$DEVICE"
  fi
  python -m qallmscan.online_generation_analysis     --checkpoint "$checkpoint"     --features "$SELECTED_ROOT/$method/test.npz"     --calibration-features "$SELECTED_ROOT/$method/dev.npz"     --out "$result"     --device "$DEVICE"
done

# Shuffled-label baseline: train labels are shuffled at answer level; dev/test labels stay real.
shuffle_method="online_scalar_trajectory_v2_shuffled_label"
mkdir -p "$SELECTED_ROOT/$shuffle_method" "$CHECKPOINT_ROOT/$shuffle_method" "$RESULT_ROOT/$shuffle_method"
if [[ ! -f "$SELECTED_ROOT/$shuffle_method/train.npz" ]]; then
  python -m qallmscan online-feature-transforms shuffle-labels     --features "$SELECTED_ROOT/$PRIMARY_METHOD/train.npz"     --out "$SELECTED_ROOT/$shuffle_method/train.npz"     --seed "$SEED"
fi
for split in dev test; do
  if [[ ! -f "$SELECTED_ROOT/$shuffle_method/${split}.npz" ]]; then
    cp "$SELECTED_ROOT/$PRIMARY_METHOD/${split}.npz" "$SELECTED_ROOT/$shuffle_method/${split}.npz"
  fi
done
checkpoint="$CHECKPOINT_ROOT/$shuffle_method/horizon_logreg_standardized.pt"
result="$RESULT_ROOT/$shuffle_method/answer_level.json"
if [[ ! -f "$checkpoint" ]]; then
  python -m qallmscan train-horizon-detector     --config "$DETECTOR_CONFIG"     --features "$SELECTED_ROOT/$shuffle_method/train.npz"     --dev "$SELECTED_ROOT/$shuffle_method/dev.npz"     --out "$checkpoint"     --device "$DEVICE"
fi
python -m qallmscan.online_generation_analysis   --checkpoint "$checkpoint"   --features "$SELECTED_ROOT/$shuffle_method/test.npz"   --calibration-features "$SELECTED_ROOT/$shuffle_method/dev.npz"   --out "$result"   --device "$DEVICE"

# Shuffled-prefix requires pre-selected deepseek/raw train features. It is intentionally guarded
# because full HaluEval train trajectory files are large and may have been cleaned up.
shuffle_prefix_method="online_scalar_trajectory_v2_shuffled_prefix"
if [[ "$RUN_SHUFFLED_PREFIX" == "1" && -f "$FEATURE_ROOT/deepseek/train.npz" && -f "$FEATURE_ROOT/deepseek/test.npz" ]]; then
  mkdir -p "$FEATURE_ROOT/shuffled_prefix" "$SELECTED_ROOT/$shuffle_prefix_method" "$CHECKPOINT_ROOT/$shuffle_prefix_method" "$RESULT_ROOT/$shuffle_prefix_method"
  for split in train test; do
    if [[ ! -f "$FEATURE_ROOT/shuffled_prefix/${split}.npz" ]]; then
      python -m qallmscan online-feature-transforms trajectory         --features "$FEATURE_ROOT/deepseek/${split}.npz"         --out "$FEATURE_ROOT/shuffled_prefix/${split}.npz"         --recent-window 3         --shuffle-prefix-order         --seed "$SEED"
    fi
  done
  if [[ ! -f "$FEATURE_ROOT/shuffled_prefix/train_core.npz" || ! -f "$FEATURE_ROOT/shuffled_prefix/dev.npz" ]]; then
    python -m qallmscan online-feature-transforms split       --features "$FEATURE_ROOT/shuffled_prefix/train.npz"       --train-out "$FEATURE_ROOT/shuffled_prefix/train_core.npz"       --dev-out "$FEATURE_ROOT/shuffled_prefix/dev.npz"       --dev-fraction "$DEV_FRACTION"       --group-by question       --seed "$SEED"
  fi
  for split in train dev test; do
    case "$split" in
      train) source_file="$FEATURE_ROOT/shuffled_prefix/train_core.npz" ;;
      dev) source_file="$FEATURE_ROOT/shuffled_prefix/dev.npz" ;;
      test) source_file="$FEATURE_ROOT/shuffled_prefix/test.npz" ;;
    esac
    out_file="$SELECTED_ROOT/$shuffle_prefix_method/${split}.npz"
    if [[ ! -f "$out_file" ]]; then
      python -m qallmscan select-features         --features "$source_file"         --selection configs/feature_training/online_scalar_trajectory_v2.json         --out "$out_file"
      python -m qallmscan online-feature-transforms compact-diagnostics         --features "$out_file"         --out "$out_file.compact"
      mv "$out_file.compact" "$out_file"
    fi
  done
  checkpoint="$CHECKPOINT_ROOT/$shuffle_prefix_method/horizon_logreg_standardized.pt"
  result="$RESULT_ROOT/$shuffle_prefix_method/answer_level.json"
  if [[ ! -f "$checkpoint" ]]; then
    python -m qallmscan train-horizon-detector       --config "$DETECTOR_CONFIG"       --features "$SELECTED_ROOT/$shuffle_prefix_method/train.npz"       --dev "$SELECTED_ROOT/$shuffle_prefix_method/dev.npz"       --out "$checkpoint"       --device "$DEVICE"
  fi
  python -m qallmscan.online_generation_analysis     --checkpoint "$checkpoint"     --features "$SELECTED_ROOT/$shuffle_prefix_method/test.npz"     --calibration-features "$SELECTED_ROOT/$shuffle_prefix_method/dev.npz"     --out "$result"     --device "$DEVICE"
else
  echo "Skipping shuffled-prefix: set RUN_SHUFFLED_PREFIX=1 and keep $FEATURE_ROOT/deepseek/train.npz plus test.npz to enable it." >&2
fi

for baseline in online_uncertainty_only online_length_only online_scalar_only online_scalar_no_length online_scalar_trajectory_v2_no_length online_trajectory_v2_only; do
  python -m qallmscan.online_bootstrap_compare     --baseline-checkpoint "$CHECKPOINT_ROOT/$baseline/horizon_logreg_standardized.pt"     --candidate-checkpoint "$CHECKPOINT_ROOT/$PRIMARY_METHOD/horizon_logreg_standardized.pt"     --features "$SELECTED_ROOT/$PRIMARY_METHOD/test.npz"     --baseline-features "$SELECTED_ROOT/$baseline/test.npz"     --candidate-features "$SELECTED_ROOT/$PRIMARY_METHOD/test.npz"     --out "$ANALYSIS_ROOT/bootstrap_${baseline}_vs_${PRIMARY_METHOD}.json"     --device "$DEVICE"     --resample-group question     --num-resamples "$NUM_BOOTSTRAP"
done

python -m qallmscan.online_result_table \
  --results-root "$RESULT_ROOT" \
  --out-json "$ANALYSIS_ROOT/summary.json" \
  --out-csv "$ANALYSIS_ROOT/summary.csv"

echo "HaluEval standardized baseline matrix complete. Results: $RESULT_ROOT"
