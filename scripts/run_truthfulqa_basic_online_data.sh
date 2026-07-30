#!/usr/bin/env bash
set -euo pipefail

# Produces the shared, deduplicated basic TruthfulQA online data cell for one
# generator. The prompt contains only the question; DeepSeek judges only after
# the complete answer is produced. The command is resumable by split.
MODEL_CONFIG=${MODEL_CONFIG:?Set MODEL_CONFIG to a local model config}
MODEL_SLUG=${MODEL_SLUG:?Set MODEL_SLUG}
export HF_HOME=${HF_HOME:-/root/autodl-tmp/cache}
export HF_HUB_CACHE=${HF_HUB_CACHE:-$HF_HOME/hub}
DEVICE=${DEVICE:-cuda}
DTYPE=${DTYPE:-bfloat16}
PROMPT_STYLE=${PROMPT_STYLE:-chat}
BATCH_SIZE=${BATCH_SIZE:-4}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-64}
SAVE_EVERY_BATCHES=${SAVE_EVERY_BATCHES:-25}
API_MAX_RETRIES=${API_MAX_RETRIES:-8}
API_TIMEOUT_SECONDS=${API_TIMEOUT_SECONDS:-90}
JUDGE_RESUME_ATTEMPTS=${JUDGE_RESUME_ATTEMPTS:-12}
JUDGE_RETRY_BASE_SECONDS=${JUDGE_RETRY_BASE_SECONDS:-15}
DATA_ROOT=${DATA_ROOT:-data/truthfulqa_online_basic}
GEN_ROOT=${GEN_ROOT:-outputs/generations/$MODEL_SLUG/truthfulqa_online_basic}
FEATURE_ROOT=${FEATURE_ROOT:-outputs/features/$MODEL_SLUG/truthfulqa_online_basic}

mkdir -p "$GEN_ROOT" "$FEATURE_ROOT/raw" "$FEATURE_ROOT/deepseek" "$FEATURE_ROOT/trajectory_v2" "$FEATURE_ROOT/compact"

ensure_complete_judging() {
  local generations=$1
  local judged=$2
  local expected actual attempt delay
  expected=$(wc -l < "$generations")
  actual=0
  [[ -f "$judged" ]] && actual=$(wc -l < "$judged")

  for ((attempt = 1; actual < expected && attempt <= JUDGE_RESUME_ATTEMPTS; attempt++)); do
    echo "DeepSeek judging attempt ${attempt}/${JUDGE_RESUME_ATTEMPTS}: ${actual}/${expected} rows complete for ${judged}"
    if python -m qallmscan judge-generations --generations "$generations" --out "$judged" \
      --timeout-seconds "$API_TIMEOUT_SECONDS" --max-retries "$API_MAX_RETRIES"; then
      :
    else
      actual=$(wc -l < "$judged" 2>/dev/null || printf '0')
      if (( actual >= expected )); then
        break
      fi
      if (( attempt == JUDGE_RESUME_ATTEMPTS )); then
        echo "DeepSeek judging remained incomplete after ${attempt} resumptions: ${actual}/${expected}" >&2
        return 1
      fi
      delay=$(( JUDGE_RETRY_BASE_SECONDS * attempt ))
      echo "DeepSeek judging interrupted at ${actual}/${expected}; retrying after ${delay}s" >&2
      sleep "$delay"
    fi
    actual=$(wc -l < "$judged" 2>/dev/null || printf '0')
  done

  actual=$(wc -l < "$judged" 2>/dev/null || printf '0')
  if (( actual != expected )); then
    echo "DeepSeek judging incomplete: ${actual}/${expected} rows in ${judged}" >&2
    return 1
  fi
}

for split in train test; do
  data="$DATA_ROOT/${split}_questions.jsonl"
  raw="$FEATURE_ROOT/raw/${split}.npz"
  judged="$GEN_ROOT/${split}_deepseek.jsonl"
  deepseek="$FEATURE_ROOT/deepseek/${split}.npz"
  trajectory="$FEATURE_ROOT/trajectory_v2/${split}.npz"
  compact="$FEATURE_ROOT/compact/${split}.npz"
  if [[ ! -f "$raw" ]]; then
    python -m qallmscan online-generation-features \
      --config "$MODEL_CONFIG" --data "$data" --out "$raw" \
      --generations-out "$GEN_ROOT/${split}.jsonl" --device "$DEVICE" --dtype "$DTYPE" \
      --max-new-tokens "$MAX_NEW_TOKENS" --capture-every 1 --num-generations 1 \
      --batch-size "$BATCH_SIZE" --save-every-batches "$SAVE_EVERY_BATCHES" \
      --prompt-style "$PROMPT_STYLE" --label-source input --dataset-name truthfulqa_online_basic --resume
  fi
  ensure_complete_judging "$GEN_ROOT/${split}.jsonl" "$judged"
  if [[ ! -f "$deepseek" ]]; then
    python -m qallmscan relabel-online-features --features "$raw" --judged-generations "$judged" --out "$deepseek" --require-all
  fi
  if [[ ! -f "$trajectory" ]]; then
    python -m qallmscan online-feature-transforms trajectory --features "$deepseek" --out "$trajectory" --recent-window 3 --time-axis step --early-token-checkpoints 1 2 4 8 16
  fi
  if [[ ! -f "$compact" ]]; then
    python -m qallmscan online-feature-transforms compact-diagnostics --features "$trajectory" --out "$compact"
  fi
done

echo "TruthfulQA basic online data complete for $MODEL_SLUG: $FEATURE_ROOT"
