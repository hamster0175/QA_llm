#!/usr/bin/env bash
set -euo pipefail

MODEL_CONFIG=${MODEL_CONFIG:-configs/mistral_7b_instruct_v0_3.yaml}
MODEL_SLUG=${MODEL_SLUG:-mistral-7b-instruct-v0.3}
DATA_ROOT=${DATA_ROOT:-data/halueval_qa_online}
SOURCE_DATA_ROOT=${SOURCE_DATA_ROOT:-data/halueval_qa}
GEN_ROOT=${GEN_ROOT:-outputs/generations/$MODEL_SLUG/halueval_qa_online}
FEATURE_ROOT=${FEATURE_ROOT:-outputs/features/$MODEL_SLUG/halueval_qa_online}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-outputs/checkpoints/$MODEL_SLUG/halueval_qa_online_standardized_baselines}
RESULT_ROOT=${RESULT_ROOT:-outputs/results/$MODEL_SLUG/halueval_qa_online_standardized_baselines}
ANALYSIS_ROOT=${ANALYSIS_ROOT:-outputs/analysis/$MODEL_SLUG/halueval_qa_online_standardized_baselines}
PRIMARY_METHOD=${PRIMARY_METHOD:-online_scalar_trajectory_v2}

export HF_HOME=${HF_HOME:-/root/autodl-tmp/cache}
export HF_HUB_CACHE=${HF_HUB_CACHE:-$HF_HOME/hub}
DEVICE=${DEVICE:-cuda}
DTYPE=${DTYPE:-float16}
PROMPT_STYLE=${PROMPT_STYLE:-chat}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-64}
BATCH_SIZE=${BATCH_SIZE:-2}
SAVE_EVERY_BATCHES=${SAVE_EVERY_BATCHES:-25}
CAPTURE_EVERY=${CAPTURE_EVERY:-1}
NUM_BOOTSTRAP=${NUM_BOOTSTRAP:-2000}
JUDGE_TIMEOUT_SECONDS=${JUDGE_TIMEOUT_SECONDS:-90}
JUDGE_MAX_RETRIES=${JUDGE_MAX_RETRIES:-8}

mkdir -p "$DATA_ROOT" "$GEN_ROOT" "$FEATURE_ROOT/raw" "$FEATURE_ROOT/deepseek" "$FEATURE_ROOT/trajectory_v2" \
  "$FEATURE_ROOT/selected/$PRIMARY_METHOD" "$CHECKPOINT_ROOT" "$RESULT_ROOT" "$ANALYSIS_ROOT"

count_lines() {
  local file="$1"
  if [[ -f "$file" ]]; then
    wc -l < "$file" | tr -d ' '
  else
    echo 0
  fi
}

ensure_questions() {
  local split="$1"
  local out="$DATA_ROOT/${split}_questions.jsonl"
  local source="$SOURCE_DATA_ROOT/${split}.jsonl"
  if [[ -f "$out" ]]; then
    return 0
  fi
  if [[ ! -f "$source" ]]; then
    echo "Missing HaluEval source data for $split: $source" >&2
    echo "Expected either $out or $source." >&2
    exit 1
  fi
  python -m qallmscan halueval-online-questions \
    --data "$source" \
    --out "$out" \
    --dataset-name halueval_qa_online
}

generate_split_if_needed() {
  local split="$1"
  local questions="$DATA_ROOT/${split}_questions.jsonl"
  local raw="$FEATURE_ROOT/raw/${split}.npz"
  local generations="$GEN_ROOT/${split}.jsonl"

  ensure_questions "$split"
  local total
  local done_count
  total=$(count_lines "$questions")
  done_count=$(count_lines "$generations")
  if [[ -f "$raw" && -f "$generations" && "$done_count" -ge "$total" ]]; then
    echo "[skip] existing complete Mistral HaluEval generation/features for $split ($done_count/$total)"
    return 0
  fi
  if [[ "$done_count" -gt 0 ]]; then
    echo "[resume] Mistral HaluEval generation/features for $split ($done_count/$total)"
  fi

  python -m qallmscan online-generation-features \
    --config "$MODEL_CONFIG" \
    --data "$questions" \
    --out "$raw" \
    --generations-out "$generations" \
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
}

judge_split_if_needed() {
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
    echo "[$(date '+%F %T')] Mistral HaluEval $split DeepSeek judged: $done_count/$total"
    if [[ "$done_count" -ge "$total" ]]; then
      break
    fi
    python -m qallmscan judge-generations \
      --generations "$generations" \
      --out "$judged" \
      --timeout-seconds "$JUDGE_TIMEOUT_SECONDS" \
      --max-retries "$JUDGE_MAX_RETRIES"
  done
}

build_primary_selected_split() {
  local split="$1"
  local raw="$FEATURE_ROOT/raw/${split}.npz"
  local judged="$GEN_ROOT/${split}_deepseek.jsonl"
  local deepseek="$FEATURE_ROOT/deepseek/${split}.npz"
  local trajectory="$FEATURE_ROOT/trajectory_v2/${split}.npz"
  local selected="$FEATURE_ROOT/selected/$PRIMARY_METHOD/${split}.npz"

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

for split in train test; do
  generate_split_if_needed "$split"
  judge_split_if_needed "$split"
  build_primary_selected_split "$split"
done

DEVICE="$DEVICE" \
NUM_BOOTSTRAP="$NUM_BOOTSTRAP" \
FEATURE_ROOT="$FEATURE_ROOT" \
CHECKPOINT_ROOT="$CHECKPOINT_ROOT" \
RESULT_ROOT="$RESULT_ROOT" \
ANALYSIS_ROOT="$ANALYSIS_ROOT" \
PRIMARY_METHOD="$PRIMARY_METHOD" \
bash scripts/run_halueval_online_standardized_baselines.sh

echo "Mistral HaluEval online standardized experiment complete."
echo "Results: $RESULT_ROOT"
echo "Analysis: $ANALYSIS_ROOT"
