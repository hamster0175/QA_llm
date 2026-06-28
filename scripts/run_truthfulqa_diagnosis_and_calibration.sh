#!/usr/bin/env bash
set -euo pipefail

DEVICE=${DEVICE:-cpu}
METHOD=${METHOD:-online_scalar_trajectory_v2}
TQA_FEATURE_ROOT=${TQA_FEATURE_ROOT:-outputs/features/llama-2-7b-hf/truthfulqa_online_5x/selected}
HALU_FEATURE_ROOT=${HALU_FEATURE_ROOT:-outputs/features/llama-2-7b-hf/halueval_qa_online/selected_standardized_baselines}
RESULT_ROOT=${RESULT_ROOT:-outputs/results/llama-2-7b-hf}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-outputs/checkpoints/llama-2-7b-hf}
ANALYSIS_ROOT=${ANALYSIS_ROOT:-outputs/analysis}
DEV_FRACTION=${DEV_FRACTION:-0.2}
SEED=${SEED:-42}

mkdir -p "$ANALYSIS_ROOT/audit" "$ANALYSIS_ROOT/truthfulqa_failure_diagnosis" "$ANALYSIS_ROOT/target_calibration"

python -m qallmscan audit-summary \
  --audit-csv outputs/human_audit/deepseek_human_audit_sample.csv \
  --out-json "$ANALYSIS_ROOT/audit/deepseek_human_audit_summary.json" \
  --out-csv "$ANALYSIS_ROOT/audit/deepseek_human_audit_summary.csv"

python -m qallmscan truthfulqa-failure-diagnosis \
  --result "$RESULT_ROOT/truthfulqa_online_5x_standardized/$METHOD/answer_level.json" \
  --generations outputs/generations/truthfulqa_online_5x/train_deepseek.jsonl \
  --generations outputs/generations/truthfulqa_online_5x/test_deepseek.jsonl \
  --out-dir "$ANALYSIS_ROOT/truthfulqa_failure_diagnosis/$METHOD" \
  --device "$DEVICE"

python -m qallmscan online-calibration-analysis \
  --checkpoint "$CHECKPOINT_ROOT/cross_dataset_online/halueval_qa_online_to_truthfulqa_online_5x/$METHOD/horizon_logreg_standardized.pt" \
  --test-features "$TQA_FEATURE_ROOT/$METHOD/test.npz" \
  --calibration-source-features "$TQA_FEATURE_ROOT/$METHOD/train.npz" \
  --calibration-dev-fraction "$DEV_FRACTION" \
  --calibration-split-seed "$SEED" \
  --out "$ANALYSIS_ROOT/target_calibration/halueval_to_truthfulqa_$METHOD.json" \
  --device "$DEVICE"

python -m qallmscan online-calibration-analysis \
  --checkpoint "$CHECKPOINT_ROOT/pooled_online/truthfulqa_plus_halueval/$METHOD/horizon_logreg_standardized.pt" \
  --test-features "$TQA_FEATURE_ROOT/$METHOD/test.npz" \
  --calibration-source-features "$TQA_FEATURE_ROOT/$METHOD/train.npz" \
  --calibration-dev-fraction "$DEV_FRACTION" \
  --calibration-split-seed "$SEED" \
  --out "$ANALYSIS_ROOT/target_calibration/pooled_to_truthfulqa_$METHOD.json" \
  --device "$DEVICE"

echo "TruthfulQA diagnosis and calibration complete. Outputs: $ANALYSIS_ROOT"
