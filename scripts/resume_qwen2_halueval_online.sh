#!/usr/bin/env bash
set -euo pipefail

MODEL_CONFIG=${MODEL_CONFIG:-configs/qwen2_7b_instruct.yaml}
MODEL_SLUG=${MODEL_SLUG:-qwen2-7b-instruct}
DATA_ROOT=${DATA_ROOT:-data/halueval_qa_online}
GEN_ROOT=${GEN_ROOT:-outputs/generations/$MODEL_SLUG/halueval_qa_online}
FEATURE_ROOT=${FEATURE_ROOT:-outputs/features/$MODEL_SLUG/halueval_qa_online}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-outputs/checkpoints/$MODEL_SLUG/halueval_qa_online_standardized_baselines}
RESULT_ROOT=${RESULT_ROOT:-outputs/results/$MODEL_SLUG/halueval_qa_online_standardized_baselines}
ANALYSIS_ROOT=${ANALYSIS_ROOT:-outputs/analysis/$MODEL_SLUG/halueval_qa_online_standardized_baselines}
PRIMARY_METHOD=${PRIMARY_METHOD:-online_scalar_trajectory_v2}

DEVICE=${DEVICE:-cuda}
DTYPE=${DTYPE:-bfloat16}
PROMPT_STYLE=${PROMPT_STYLE:-chat}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-64}
BATCH_SIZE=${BATCH_SIZE:-2}
SAVE_EVERY_BATCHES=${SAVE_EVERY_BATCHES:-25}
CAPTURE_EVERY=${CAPTURE_EVERY:-1}
NUM_BOOTSTRAP=${NUM_BOOTSTRAP:-2000}
JUDGE_TIMEOUT_SECONDS=${JUDGE_TIMEOUT_SECONDS:-90}
JUDGE_MAX_RETRIES=${JUDGE_MAX_RETRIES:-8}

mkdir -p "$GEN_ROOT" "$FEATURE_ROOT/raw" "$FEATURE_ROOT/deepseek" "$FEATURE_ROOT/trajectory_v2" \
  "$FEATURE_ROOT/selected/$PRIMARY_METHOD" "$CHECKPOINT_ROOT" "$RESULT_ROOT" "$ANALYSIS_ROOT"

count_lines() {
  local file="$1"
  if [[ -f "$file" ]]; then
    wc -l < "$file" | tr -d ' '
  else
    echo 0
  fi
}

wait_or_resume_judge() {
  local split="$1"
  local generations="$GEN_ROOT/${split}.jsonl"
  local judged="$GEN_ROOT/${split}_deepseek.jsonl"
  local total

  total=$(count_lines "$generations")
  if [[ "$total" -eq 0 ]]; then
    echo "No generations found for $split: $generations" >&2
    exit 1
  fi

  while true; do
    local done_count
    done_count=$(count_lines "$judged")
    echo "[$(date '+%F %T')] $split DeepSeek judged: $done_count/$total"
    if [[ "$done_count" -ge "$total" ]]; then
      break
    fi

    if pgrep -f "python -m qallmscan judge-generations --generations $generations" >/dev/null; then
      sleep 60
      continue
    fi

    echo "[$(date '+%F %T')] Resuming DeepSeek judge for $split..."
    python -m qallmscan judge-generations \
      --generations "$generations" \
      --out "$judged" \
      --timeout-seconds "$JUDGE_TIMEOUT_SECONDS" \
      --max-retries "$JUDGE_MAX_RETRIES"
  done
}

build_selected_split() {
  local split="$1"
  local raw="$FEATURE_ROOT/raw/${split}.npz"
  local judged="$GEN_ROOT/${split}_deepseek.jsonl"
  local deepseek="$FEATURE_ROOT/deepseek/${split}.npz"
  local trajectory="$FEATURE_ROOT/trajectory_v2/${split}.npz"
  local selected="$FEATURE_ROOT/selected/$PRIMARY_METHOD/${split}.npz"

  if [[ ! -f "$raw" ]]; then
    echo "Missing raw feature file for $split: $raw" >&2
    exit 1
  fi

  if [[ ! -f "$deepseek" ]]; then
    python -m qallmscan relabel-online-features \
      --features "$raw" \
      --judged-generations "$judged" \
      --out "$deepseek" \
      --require-all
  fi

  if [[ ! -f "$trajectory" ]]; then
    python -m qallmscan online-feature-transforms trajectory \
      --features "$deepseek" \
      --out "$trajectory" \
      --recent-window 3
  fi

  if [[ ! -f "$selected" ]]; then
    python -m qallmscan select-features \
      --features "$trajectory" \
      --selection "configs/feature_training/$PRIMARY_METHOD.json" \
      --out "$selected"
  fi
}

if [[ ! -f "$GEN_ROOT/train.jsonl" || ! -f "$FEATURE_ROOT/raw/train.npz" ]]; then
  echo "Missing train generation/raw features. Run train online generation first." >&2
  exit 1
fi

wait_or_resume_judge train
build_selected_split train

if [[ ! -f "$GEN_ROOT/test.jsonl" || ! -f "$FEATURE_ROOT/raw/test.npz" ]]; then
  python -m qallmscan online-generation-features \
    --config "$MODEL_CONFIG" \
    --data "$DATA_ROOT/test_questions.jsonl" \
    --out "$FEATURE_ROOT/raw/test.npz" \
    --generations-out "$GEN_ROOT/test.jsonl" \
    --device "$DEVICE" \
    --dtype "$DTYPE" \
    --prompt-style "$PROMPT_STYLE" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --capture-every "$CAPTURE_EVERY" \
    --num-generations 1 \
    --batch-size "$BATCH_SIZE" \
    --save-every-batches "$SAVE_EVERY_BATCHES" \
    --label-source input \
    --dataset-name halueval_qa_online \
    --resume
fi

wait_or_resume_judge test
build_selected_split test

DEVICE="$DEVICE" \
NUM_BOOTSTRAP="$NUM_BOOTSTRAP" \
FEATURE_ROOT="$FEATURE_ROOT" \
CHECKPOINT_ROOT="$CHECKPOINT_ROOT" \
RESULT_ROOT="$RESULT_ROOT" \
ANALYSIS_ROOT="$ANALYSIS_ROOT" \
PRIMARY_METHOD="$PRIMARY_METHOD" \
bash scripts/run_halueval_online_standardized_baselines.sh

echo "Qwen2 HaluEval online standardized experiment complete."
echo "Results: $RESULT_ROOT"
echo "Analysis: $ANALYSIS_ROOT"
