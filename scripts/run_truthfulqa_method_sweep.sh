#!/usr/bin/env bash
set -euo pipefail

DEVICE=${DEVICE:-cpu}
SEED=${SEED:-42}
DEV_FRACTION=${DEV_FRACTION:-0.2}
METHOD=${METHOD:-online_scalar_trajectory_v2}
DETECTOR_CONFIG=${DETECTOR_CONFIG:-configs/detector_horizon_logreg_standardized.yaml}
FEATURE_ROOT=${FEATURE_ROOT:-outputs/features/llama-2-7b-hf/truthfulqa_online_generation_full_standardized/selected_standardized_baselines}
WORK_ROOT=${WORK_ROOT:-outputs/features/llama-2-7b-hf/truthfulqa_online_generation_full_standardized/method_sweep}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-outputs/checkpoints/llama-2-7b-hf/truthfulqa_online_generation_full_method_sweep}
RESULT_ROOT=${RESULT_ROOT:-outputs/results/llama-2-7b-hf/truthfulqa_online_generation_full_method_sweep}
KEEP_WORK=${KEEP_WORK:-0}

mkdir -p "$WORK_ROOT" "$CHECKPOINT_ROOT" "$RESULT_ROOT"

require_file() {
  if [[ ! -f "$1" ]]; then
    echo "Missing required file: $1" >&2
    exit 1
  fi
}

require_file "$FEATURE_ROOT/$METHOD/train.npz"
require_file "$FEATURE_ROOT/$METHOD/test.npz"

TRAIN_CORE="$WORK_ROOT/${METHOD}_train_core.npz"
DEV="$WORK_ROOT/${METHOD}_dev.npz"
if [[ ! -f "$TRAIN_CORE" || ! -f "$DEV" ]]; then
  python -m qallmscan online-feature-transforms split \
    --features "$FEATURE_ROOT/$METHOD/train.npz" \
    --train-out "$TRAIN_CORE" \
    --dev-out "$DEV" \
    --dev-fraction "$DEV_FRACTION" \
    --group-by question \
    --seed "$SEED"
fi

run_variant() {
  local name="$1"
  shift
  mkdir -p "$CHECKPOINT_ROOT/$name" "$RESULT_ROOT/$name"
  python -m qallmscan train-horizon-detector \
    --config "$DETECTOR_CONFIG" \
    --features "$TRAIN_CORE" \
    --dev "$DEV" \
    --out "$CHECKPOINT_ROOT/$name/horizon_logreg_standardized.pt" \
    --device "$DEVICE" \
    "$@"
  python -m qallmscan.online_generation_analysis \
    --checkpoint "$CHECKPOINT_ROOT/$name/horizon_logreg_standardized.pt" \
    --features "$FEATURE_ROOT/$METHOD/test.npz" \
    --calibration-features "$DEV" \
    --out "$RESULT_ROOT/$name/answer_level.json" \
    --device "$DEVICE"
}

run_variant default_top3 --aggregator topk_mean --top-k 3
run_variant early_heavy_top3 --aggregator topk_mean --top-k 3 --horizon-weights 4 3 2 1
run_variant early_heavy_max --aggregator max --horizon-weights 4 3 2 1
run_variant early_heavy_mean --aggregator mean --horizon-weights 4 3 2 1
run_variant alert_rank_w005 --aggregator topk_mean --top-k 3 --horizon-weights 4 3 2 1 --alert-ranking-weight 0.05
run_variant alert_rank_w010 --aggregator topk_mean --top-k 3 --horizon-weights 4 3 2 1 --alert-ranking-weight 0.10

python -m qallmscan.online_paper_tables \
  --result "default_top3=$RESULT_ROOT/default_top3/answer_level.json" \
  --result "early_heavy_top3=$RESULT_ROOT/early_heavy_top3/answer_level.json" \
  --result "early_heavy_max=$RESULT_ROOT/early_heavy_max/answer_level.json" \
  --result "early_heavy_mean=$RESULT_ROOT/early_heavy_mean/answer_level.json" \
  --result "alert_rank_w005=$RESULT_ROOT/alert_rank_w005/answer_level.json" \
  --result "alert_rank_w010=$RESULT_ROOT/alert_rank_w010/answer_level.json" \
  --out-json "$RESULT_ROOT/method_sweep_summary.json" \
  --out-csv "$RESULT_ROOT/method_sweep_summary.csv"

if [[ "$KEEP_WORK" != "1" ]]; then
  rm -f "$TRAIN_CORE" "$DEV"
fi

echo "TruthfulQA method sweep complete. Results: $RESULT_ROOT"
