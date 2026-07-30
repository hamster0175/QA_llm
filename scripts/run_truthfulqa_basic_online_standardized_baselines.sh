#!/usr/bin/env bash
set -euo pipefail

# Rebuild the current ODD-HEW baseline matrix for basic TruthfulQA.
#
# This script intentionally uses the basic single-answer TruthfulQA online
# generation artifacts. It does not generate answers and does not call DeepSeek;
# it only reuses existing judged online feature files.

DEVICE=${DEVICE:-cpu}
SEED=${SEED:-42}
DEV_FRACTION=${DEV_FRACTION:-0.2}
NUM_BOOTSTRAP=${NUM_BOOTSTRAP:-2000}
RUN_BOOTSTRAP=${RUN_BOOTSTRAP:-1}
FORCE_BOOTSTRAP=${FORCE_BOOTSTRAP:-1}
REBUILD_TABLES=${REBUILD_TABLES:-1}
DETECTOR_CONFIG=${DETECTOR_CONFIG:-configs/detector_horizon_logreg_standardized.yaml}

MODEL_SLUG=${MODEL_SLUG:-llama-2-7b-hf}
TRAIN_SOURCE=${TRAIN_SOURCE:-outputs/features/$MODEL_SLUG/truthfulqa_online_generation_full_trajectory_v2/all/train.npz}
TEST_SOURCE=${TEST_SOURCE:-outputs/features/$MODEL_SLUG/truthfulqa_online_generation_full_natural_test_trajectory_v2/all/test.npz}

WORK_ROOT=${WORK_ROOT:-outputs/features/$MODEL_SLUG/truthfulqa_online_generation_full_standardized}
COMPACT_ROOT=${COMPACT_ROOT:-$WORK_ROOT/compact/all}
SPLIT_ROOT=${SPLIT_ROOT:-$WORK_ROOT/dev_split/all}
SELECTED_ROOT=${SELECTED_ROOT:-$WORK_ROOT/selected_standardized_baselines}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-outputs/checkpoints/$MODEL_SLUG/truthfulqa_online_generation_full_standardized_baselines}
RESULT_ROOT=${RESULT_ROOT:-outputs/results/$MODEL_SLUG/truthfulqa_online_generation_full_standardized_baselines}
ANALYSIS_ROOT=${ANALYSIS_ROOT:-outputs/analysis/$MODEL_SLUG/truthfulqa_online_generation_full_standardized_baselines}

for required in "$TRAIN_SOURCE" "$TEST_SOURCE" "$DETECTOR_CONFIG"; do
  if [[ ! -f "$required" ]]; then
    echo "Missing required input: $required" >&2
    exit 1
  fi
done

mkdir -p "$COMPACT_ROOT" "$SPLIT_ROOT" "$SELECTED_ROOT" "$CHECKPOINT_ROOT" "$RESULT_ROOT" "$ANALYSIS_ROOT"

python -m qallmscan online-feature-transforms compact-diagnostics \
  --features "$TRAIN_SOURCE" \
  --out "$COMPACT_ROOT/train.npz"
python -m qallmscan online-feature-transforms compact-diagnostics \
  --features "$TEST_SOURCE" \
  --out "$COMPACT_ROOT/test.npz"

if [[ ! -f "$SPLIT_ROOT/train.npz" || ! -f "$SPLIT_ROOT/dev.npz" ]]; then
  python -m qallmscan online-feature-transforms split \
    --features "$COMPACT_ROOT/train.npz" \
    --train-out "$SPLIT_ROOT/train.npz" \
    --dev-out "$SPLIT_ROOT/dev.npz" \
    --dev-fraction "$DEV_FRACTION" \
    --group-by question \
    --seed "$SEED"
fi

methods=(
  online_length_only
  online_uncertainty_only
  online_scalar_only
  online_trajectory_v2_only
  online_scalar_no_length
  online_scalar_trajectory_v2
  online_scalar_trajectory_v2_no_length
  online_hidden_only
  online_hidden_plus_scalar
  online_hidden_plus_odd_hew
)

for method in "${methods[@]}"; do
  echo "== TruthfulQA basic method: $method =="
  mkdir -p "$SELECTED_ROOT/$method" "$CHECKPOINT_ROOT/$method" "$RESULT_ROOT/$method"
  for split in train dev test; do
    case "$split" in
      train) source_file="$SPLIT_ROOT/train.npz" ;;
      dev) source_file="$SPLIT_ROOT/dev.npz" ;;
      test) source_file="$COMPACT_ROOT/test.npz" ;;
    esac
    out_file="$SELECTED_ROOT/$method/${split}.npz"
    if [[ ! -f "$out_file" || "$split" == "test" ]]; then
      python -m qallmscan select-features \
        --features "$source_file" \
        --selection "configs/feature_training/${method}.json" \
        --out "$out_file"
    fi
  done
  checkpoint="$CHECKPOINT_ROOT/$method/horizon_logreg_standardized.pt"
  result="$RESULT_ROOT/$method/answer_level.json"
  if [[ ! -f "$checkpoint" ]]; then
    python -m qallmscan train-horizon-detector \
      --config "$DETECTOR_CONFIG" \
      --features "$SELECTED_ROOT/$method/train.npz" \
      --dev "$SELECTED_ROOT/$method/dev.npz" \
      --out "$checkpoint" \
      --device "$DEVICE"
  fi
  python -m qallmscan.online_generation_analysis \
    --checkpoint "$checkpoint" \
    --features "$SELECTED_ROOT/$method/test.npz" \
    --calibration-features "$SELECTED_ROOT/$method/dev.npz" \
    --out "$result" \
    --device "$DEVICE"
done

shuffle_method=online_scalar_trajectory_v2_shuffled_label
mkdir -p "$SELECTED_ROOT/$shuffle_method" "$CHECKPOINT_ROOT/$shuffle_method" "$RESULT_ROOT/$shuffle_method"
if [[ ! -f "$SELECTED_ROOT/$shuffle_method/train.npz" ]]; then
  python -m qallmscan online-feature-transforms shuffle-labels \
    --features "$SELECTED_ROOT/online_scalar_trajectory_v2/train.npz" \
    --out "$SELECTED_ROOT/$shuffle_method/train.npz" \
    --seed "$SEED"
fi
for split in dev test; do
  cp "$SELECTED_ROOT/online_scalar_trajectory_v2/${split}.npz" "$SELECTED_ROOT/$shuffle_method/${split}.npz"
done
checkpoint="$CHECKPOINT_ROOT/$shuffle_method/horizon_logreg_standardized.pt"
result="$RESULT_ROOT/$shuffle_method/answer_level.json"
if [[ ! -f "$checkpoint" ]]; then
  python -m qallmscan train-horizon-detector \
    --config "$DETECTOR_CONFIG" \
    --features "$SELECTED_ROOT/$shuffle_method/train.npz" \
    --dev "$SELECTED_ROOT/$shuffle_method/dev.npz" \
    --out "$checkpoint" \
    --device "$DEVICE"
fi
python -m qallmscan.online_generation_analysis \
  --checkpoint "$checkpoint" \
  --features "$SELECTED_ROOT/$shuffle_method/test.npz" \
  --calibration-features "$SELECTED_ROOT/$shuffle_method/dev.npz" \
  --out "$result" \
  --device "$DEVICE"

python -m qallmscan.online_external_baselines \
  --features "$COMPACT_ROOT/test.npz" \
  --calibration-features "$SPLIT_ROOT/dev.npz" \
  --out "$ANALYSIS_ROOT/external_baselines.json" \
  --out-csv "$ANALYSIS_ROOT/external_baselines.csv"

python -m qallmscan.online_result_table \
  --results-root "$RESULT_ROOT" \
  --out-json "$ANALYSIS_ROOT/summary.json" \
  --out-csv "$ANALYSIS_ROOT/summary.csv"

if [[ "$RUN_BOOTSTRAP" == "1" ]]; then
  for baseline in online_length_only online_uncertainty_only online_scalar_only online_trajectory_v2_only online_scalar_no_length online_scalar_trajectory_v2 online_hidden_only online_hidden_plus_scalar; do
    candidate=online_scalar_trajectory_v2_no_length
    if [[ "$baseline" == online_hidden_only || "$baseline" == online_hidden_plus_scalar ]]; then
      candidate=online_hidden_plus_odd_hew
    fi
    python -m qallmscan.online_bootstrap_compare \
      --baseline-checkpoint "$CHECKPOINT_ROOT/$baseline/horizon_logreg_standardized.pt" \
      --candidate-checkpoint "$CHECKPOINT_ROOT/$candidate/horizon_logreg_standardized.pt" \
      --features "$SELECTED_ROOT/$candidate/test.npz" \
      --baseline-features "$SELECTED_ROOT/$baseline/test.npz" \
      --candidate-features "$SELECTED_ROOT/$candidate/test.npz" \
      --out "$ANALYSIS_ROOT/bootstrap_${baseline}_vs_${candidate}.json" \
      --device "$DEVICE" \
      --resample-group question \
      --num-resamples "$NUM_BOOTSTRAP"
  done

  force_arg=()
  if [[ "$FORCE_BOOTSTRAP" == "1" ]]; then
    force_arg=(--force)
  fi
  python scripts/bootstrap_low_confidence_trigger_comparisons.py \
    --models "$MODEL_SLUG" \
    --datasets truthfulqa \
    --num-resamples "$NUM_BOOTSTRAP" \
    --device "$DEVICE" \
    "${force_arg[@]}"
  python scripts/bootstrap_full_answer_uncertainty_comparisons.py \
    --models "$MODEL_SLUG" \
    --datasets truthfulqa \
    --num-resamples "$NUM_BOOTSTRAP" \
    --device "$DEVICE" \
    "${force_arg[@]}"
fi

if [[ "$REBUILD_TABLES" == "1" ]]; then
  python scripts/plot_horizon_curves_25_50_75_100.py --metric auroc
  python scripts/build_odd_hew_paper_tables.py
fi

echo "TruthfulQA basic standardized baselines complete."
echo "Results: $RESULT_ROOT"
echo "Analysis: $ANALYSIS_ROOT"
