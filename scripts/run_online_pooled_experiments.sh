#!/usr/bin/env bash
set -euo pipefail

DEVICE=${DEVICE:-cuda}
SEED=${SEED:-42}
DEV_FRACTION=${DEV_FRACTION:-0.2}
NUM_BOOTSTRAP=${NUM_BOOTSTRAP:-2000}
RUN_BOOTSTRAP=${RUN_BOOTSTRAP:-1}
RUN_HUMAN_AUDIT=${RUN_HUMAN_AUDIT:-1}
KEEP_WORK=${KEEP_WORK:-0}
METHOD=${METHOD:-online_scalar_trajectory_v2}
DETECTOR_CONFIG=${DETECTOR_CONFIG:-configs/detector_horizon_logreg_standardized.yaml}

TQA_FEATURE_ROOT=${TQA_FEATURE_ROOT:-outputs/features/llama-2-7b-hf/truthfulqa_online_generation_full_standardized/selected_standardized_baselines}
HALU_FEATURE_ROOT=${HALU_FEATURE_ROOT:-outputs/features/llama-2-7b-hf/halueval_qa_online/selected_standardized_baselines}
TQA_SELECTED="$TQA_FEATURE_ROOT/$METHOD"
HALU_SELECTED="$HALU_FEATURE_ROOT/$METHOD"

WORK_ROOT=${WORK_ROOT:-outputs/features/llama-2-7b-hf/pooled_online/truthfulqa_basic_plus_halueval/$METHOD}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-outputs/checkpoints/llama-2-7b-hf/pooled_online/truthfulqa_basic_plus_halueval/$METHOD}
RESULT_ROOT=${RESULT_ROOT:-outputs/results/llama-2-7b-hf/pooled_online}
ANALYSIS_ROOT=${ANALYSIS_ROOT:-outputs/analysis/pooled_online}
PAPER_ROOT=${PAPER_ROOT:-outputs/analysis/paper_tables}

mkdir -p "$WORK_ROOT" "$CHECKPOINT_ROOT" "$RESULT_ROOT" "$ANALYSIS_ROOT" "$PAPER_ROOT"

require_file() {
  if [[ ! -f "$1" ]]; then
    echo "Missing required file: $1" >&2
    exit 1
  fi
}

require_file "$TQA_SELECTED/train.npz"
require_file "$TQA_SELECTED/test.npz"
require_file "$HALU_SELECTED/train.npz"
require_file "$HALU_SELECTED/dev.npz"
require_file "$HALU_SELECTED/test.npz"

TQA_TRAIN_CORE="$WORK_ROOT/truthfulqa_train_core.npz"
TQA_DEV="$WORK_ROOT/truthfulqa_dev.npz"
POOLED_TRAIN="$WORK_ROOT/train.npz"
POOLED_DEV="$WORK_ROOT/dev.npz"

if [[ ! -f "$TQA_TRAIN_CORE" || ! -f "$TQA_DEV" ]]; then
  python -m qallmscan online-feature-transforms split \
    --features "$TQA_SELECTED/train.npz" \
    --train-out "$TQA_TRAIN_CORE" \
    --dev-out "$TQA_DEV" \
    --dev-fraction "$DEV_FRACTION" \
    --group-by question \
    --seed "$SEED"
fi

if [[ ! -f "$POOLED_TRAIN" ]]; then
  python -m qallmscan online-feature-transforms merge \
    --input "truthfulqa=$TQA_TRAIN_CORE" \
    --input "halueval=$HALU_SELECTED/train.npz" \
    --out "$POOLED_TRAIN"
fi

if [[ ! -f "$POOLED_DEV" ]]; then
  python -m qallmscan online-feature-transforms merge \
    --input "truthfulqa=$TQA_DEV" \
    --input "halueval=$HALU_SELECTED/dev.npz" \
    --out "$POOLED_DEV"
fi

CHECKPOINT="$CHECKPOINT_ROOT/horizon_logreg_standardized.pt"
if [[ ! -f "$CHECKPOINT" ]]; then
  python -m qallmscan train-horizon-detector \
    --config "$DETECTOR_CONFIG" \
    --features "$POOLED_TRAIN" \
    --dev "$POOLED_DEV" \
    --out "$CHECKPOINT" \
    --device "$DEVICE"
fi

TQA_RESULT_DIR="$RESULT_ROOT/truthfulqa_basic_plus_halueval_to_truthfulqa/$METHOD"
HALU_RESULT_DIR="$RESULT_ROOT/truthfulqa_basic_plus_halueval_to_halueval/$METHOD"
mkdir -p "$TQA_RESULT_DIR" "$HALU_RESULT_DIR"

python -m qallmscan.online_generation_analysis \
  --checkpoint "$CHECKPOINT" \
  --features "$TQA_SELECTED/test.npz" \
  --calibration-features "$POOLED_DEV" \
  --out "$TQA_RESULT_DIR/answer_level.json" \
  --device "$DEVICE"
python -m qallmscan.online_generation_analysis \
  --checkpoint "$CHECKPOINT" \
  --features "$TQA_SELECTED/test.npz" \
  --calibration-features "$TQA_DEV" \
  --out "$TQA_RESULT_DIR/answer_level_target_calibrated.json" \
  --device "$DEVICE"
python -m qallmscan.online_generation_analysis \
  --checkpoint "$CHECKPOINT" \
  --features "$HALU_SELECTED/test.npz" \
  --calibration-features "$POOLED_DEV" \
  --out "$HALU_RESULT_DIR/answer_level.json" \
  --device "$DEVICE"
python -m qallmscan.online_generation_analysis \
  --checkpoint "$CHECKPOINT" \
  --features "$HALU_SELECTED/test.npz" \
  --calibration-features "$HALU_SELECTED/dev.npz" \
  --out "$HALU_RESULT_DIR/answer_level_target_calibrated.json" \
  --device "$DEVICE"

# Re-score existing cross-dataset checkpoints with target-domain dev calibration.
CROSS_ROOT="outputs/checkpoints/llama-2-7b-hf/cross_dataset_online"
TQA_TO_HALU_CKPT="$CROSS_ROOT/truthfulqa_online_generation_full_standardized_to_halueval_qa_online/$METHOD/horizon_logreg_standardized.pt"
HALU_TO_TQA_CKPT="$CROSS_ROOT/halueval_qa_online_to_truthfulqa_online_generation_full_standardized/$METHOD/horizon_logreg_standardized.pt"
if [[ -f "$TQA_TO_HALU_CKPT" ]]; then
  python -m qallmscan.online_generation_analysis \
    --checkpoint "$TQA_TO_HALU_CKPT" \
    --features "$HALU_SELECTED/test.npz" \
    --calibration-features "$HALU_SELECTED/dev.npz" \
    --out "outputs/results/llama-2-7b-hf/cross_dataset_online/truthfulqa_online_generation_full_standardized_to_halueval_qa_online/$METHOD/answer_level_target_calibrated.json" \
    --device "$DEVICE"
fi
if [[ -f "$HALU_TO_TQA_CKPT" ]]; then
  python -m qallmscan.online_generation_analysis \
    --checkpoint "$HALU_TO_TQA_CKPT" \
    --features "$TQA_SELECTED/test.npz" \
    --calibration-features "$TQA_DEV" \
    --out "outputs/results/llama-2-7b-hf/cross_dataset_online/halueval_qa_online_to_truthfulqa_online_generation_full_standardized/$METHOD/answer_level_target_calibrated.json" \
    --device "$DEVICE"
fi

if [[ "$RUN_BOOTSTRAP" == "1" ]]; then
  HALU_CKPT_ROOT="outputs/checkpoints/llama-2-7b-hf/halueval_qa_online_standardized_baselines"
  for baseline in online_scalar_trajectory_v2 online_scalar_only online_trajectory_v2_only online_length_only; do
    python -m qallmscan.online_bootstrap_compare \
      --baseline-checkpoint "$HALU_CKPT_ROOT/$baseline/horizon_logreg_standardized.pt" \
      --candidate-checkpoint "$CHECKPOINT" \
      --features "$HALU_SELECTED/test.npz" \
      --baseline-features "$HALU_FEATURE_ROOT/$baseline/test.npz" \
      --candidate-features "$HALU_SELECTED/test.npz" \
      --out "$ANALYSIS_ROOT/bootstrap_halueval_${baseline}_vs_pooled.json" \
      --device "$DEVICE" \
      --resample-group question \
      --num-resamples "$NUM_BOOTSTRAP"
  done

  TQA_CKPT_ROOT="outputs/checkpoints/llama-2-7b-hf/truthfulqa_online_generation_full_standardized_baselines"
  for baseline in online_scalar_trajectory_v2 online_scalar_only online_length_only; do
    python -m qallmscan.online_bootstrap_compare \
      --baseline-checkpoint "$TQA_CKPT_ROOT/$baseline/horizon_logreg_standardized.pt" \
      --candidate-checkpoint "$CHECKPOINT" \
      --features "$TQA_SELECTED/test.npz" \
      --baseline-features "$TQA_FEATURE_ROOT/$baseline/test.npz" \
      --candidate-features "$TQA_SELECTED/test.npz" \
      --out "$ANALYSIS_ROOT/bootstrap_truthfulqa_${baseline}_vs_pooled.json" \
      --device "$DEVICE" \
      --resample-group question \
      --num-resamples "$NUM_BOOTSTRAP"
  done
fi

python -m qallmscan.online_paper_tables \
  --result "halueval_indomain=outputs/results/llama-2-7b-hf/halueval_qa_online_standardized_baselines/online_scalar_trajectory_v2/answer_level.json" \
  --result "truthfulqa_indomain=outputs/results/llama-2-7b-hf/truthfulqa_online_generation_full_standardized_baselines/online_scalar_trajectory_v2/answer_level.json" \
  --result "cross_tqa_to_halueval_sourcecal=outputs/results/llama-2-7b-hf/cross_dataset_online/truthfulqa_online_generation_full_standardized_to_halueval_qa_online/$METHOD/answer_level.json" \
  --result "cross_tqa_to_halueval_targetcal=outputs/results/llama-2-7b-hf/cross_dataset_online/truthfulqa_online_generation_full_standardized_to_halueval_qa_online/$METHOD/answer_level_target_calibrated.json" \
  --result "cross_halueval_to_tqa_sourcecal=outputs/results/llama-2-7b-hf/cross_dataset_online/halueval_qa_online_to_truthfulqa_online_generation_full_standardized/$METHOD/answer_level.json" \
  --result "cross_halueval_to_tqa_targetcal=outputs/results/llama-2-7b-hf/cross_dataset_online/halueval_qa_online_to_truthfulqa_online_generation_full_standardized/$METHOD/answer_level_target_calibrated.json" \
  --result "pooled_to_truthfulqa_sourcecal=$TQA_RESULT_DIR/answer_level.json" \
  --result "pooled_to_truthfulqa_targetcal=$TQA_RESULT_DIR/answer_level_target_calibrated.json" \
  --result "pooled_to_halueval_sourcecal=$HALU_RESULT_DIR/answer_level.json" \
  --result "pooled_to_halueval_targetcal=$HALU_RESULT_DIR/answer_level_target_calibrated.json" \
  --out-json "$PAPER_ROOT/online_main_results.json" \
  --out-csv "$PAPER_ROOT/online_main_results.csv"

if [[ "$RUN_HUMAN_AUDIT" == "1" ]]; then
  NUM_SAMPLES=200 bash scripts/sample_human_audit.sh
fi

if [[ "$KEEP_WORK" != "1" ]]; then
  rm -f "$POOLED_TRAIN" "$POOLED_DEV" "$TQA_TRAIN_CORE" "$TQA_DEV"
fi

echo "Pooled online experiments complete. Results: $RESULT_ROOT ; Analysis: $ANALYSIS_ROOT ; Tables: $PAPER_ROOT"
