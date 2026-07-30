#!/usr/bin/env bash
set -euo pipefail

MODEL_CONFIG=${MODEL_CONFIG:-configs/llama2_7b.yaml}
DETECTOR_CONFIG=${DETECTOR_CONFIG:-configs/detector_horizon_logreg_standardized.yaml}
DEVICE=${DEVICE:-cuda}
DTYPE=${DTYPE:-float16}
PROMPT_STYLE=${PROMPT_STYLE:-qa}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-64}
BATCH_SIZE=${BATCH_SIZE:-4}
SAVE_EVERY_BATCHES=${SAVE_EVERY_BATCHES:-25}
API_MAX_RETRIES=${API_MAX_RETRIES:-8}
API_TIMEOUT_SECONDS=${API_TIMEOUT_SECONDS:-90}
GEN_ROOT=${GEN_ROOT:-outputs/generations/halueval_qa_online}
FEATURE_ROOT=${FEATURE_ROOT:-outputs/features/llama-2-7b-hf/halueval_qa_online}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-outputs/checkpoints/llama-2-7b-hf/halueval_qa_online_standardized}
RESULT_ROOT=${RESULT_ROOT:-outputs/results/llama-2-7b-hf/halueval_qa_online_standardized}
DATA_ROOT=${DATA_ROOT:-data/halueval_qa_online}

mkdir -p "$DATA_ROOT" "$GEN_ROOT" "$FEATURE_ROOT/raw" "$FEATURE_ROOT/deepseek" "$FEATURE_ROOT/trajectory_v2" "$FEATURE_ROOT/selected/online_scalar_trajectory_v2" "$CHECKPOINT_ROOT" "$RESULT_ROOT"

python -m qallmscan halueval-online-questions \
  --data data/halueval_qa/train.jsonl \
  --out "$DATA_ROOT/train_questions.jsonl"
python -m qallmscan halueval-online-questions \
  --data data/halueval_qa/test.jsonl \
  --out "$DATA_ROOT/test_questions.jsonl"

for split in train test; do
  if [[ -f "$FEATURE_ROOT/selected/online_scalar_trajectory_v2/${split}.npz" ]]; then
    echo "Selected features already exist for ${split}; skipping split."
    continue
  fi

  python -m qallmscan online-generation-features \
    --config "$MODEL_CONFIG" \
    --data "$DATA_ROOT/${split}_questions.jsonl" \
    --out "$FEATURE_ROOT/raw/${split}.npz" \
    --generations-out "$GEN_ROOT/${split}.jsonl" \
    --device "$DEVICE" \
    --dtype "$DTYPE" \
    --prompt-style "$PROMPT_STYLE" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --capture-every 1 \
    --num-generations 1 \
    --batch-size "$BATCH_SIZE" \
    --save-every-batches "$SAVE_EVERY_BATCHES" \
    --label-source input \
    --dataset-name halueval_qa_online \
    --resume

  python -m qallmscan judge-generations \
    --generations "$GEN_ROOT/${split}.jsonl" \
    --out "$GEN_ROOT/${split}_deepseek.jsonl" \
    --timeout-seconds "$API_TIMEOUT_SECONDS" \
    --max-retries "$API_MAX_RETRIES"

  python -m qallmscan relabel-online-features \
    --features "$FEATURE_ROOT/raw/${split}.npz" \
    --judged-generations "$GEN_ROOT/${split}_deepseek.jsonl" \
    --out "$FEATURE_ROOT/deepseek/${split}.npz" \
    --require-all

  python -m qallmscan online-feature-transforms trajectory \
    --features "$FEATURE_ROOT/deepseek/${split}.npz" \
    --out "$FEATURE_ROOT/trajectory_v2/${split}.npz" \
    --recent-window 3

  python -m qallmscan select-features \
    --features "$FEATURE_ROOT/trajectory_v2/${split}.npz" \
    --selection configs/feature_training/online_scalar_trajectory_v2.json \
    --out "$FEATURE_ROOT/selected/online_scalar_trajectory_v2/${split}.npz"
done

python -m qallmscan train-horizon-detector \
  --config "$DETECTOR_CONFIG" \
  --features "$FEATURE_ROOT/selected/online_scalar_trajectory_v2/train.npz" \
  --dev "$FEATURE_ROOT/selected/online_scalar_trajectory_v2/test.npz" \
  --out "$CHECKPOINT_ROOT/online_scalar_trajectory_v2_horizon_logreg_standardized.pt" \
  --device "$DEVICE"

python -m qallmscan.online_generation_analysis \
  --checkpoint "$CHECKPOINT_ROOT/online_scalar_trajectory_v2_horizon_logreg_standardized.pt" \
  --features "$FEATURE_ROOT/selected/online_scalar_trajectory_v2/test.npz" \
  --out "$RESULT_ROOT/online_scalar_trajectory_v2_answer_level.json" \
  --device "$DEVICE"
