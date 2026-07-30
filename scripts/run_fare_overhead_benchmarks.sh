#!/usr/bin/env bash
set -euo pipefail

# Measure deployment overhead after the strict HaluEval FARE checkpoints exist.
# HaluEval gives a shared 2k-question input pool for all three generator models.
DEVICE=${DEVICE:-cuda}
SAMPLES=${SAMPLES:-16}
WARMUP_SAMPLES=${WARMUP_SAMPLES:-2}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-16}
# Mistral is intentionally cached on the data disk; make offline benchmarking
# independent of whichever shell launches this script.
HF_HOME=${HF_HOME:-/root/autodl-tmp/cache}
export HF_HOME

run_one() {
  local model="$1" config="$2" dtype="$3" prompt_style="$4"
  local root="outputs/checkpoints/${model}/halueval_qa_online_fare_strict"
  local analysis="outputs/analysis/${model}/halueval_qa_online_fare_strict"
  python scripts/benchmark_fare_overhead.py \
    --config "$config" \
    --data data/halueval_qa_online/train_questions.jsonl \
    --current-checkpoint "$root/fare_current/horizon_logreg_standardized.pt" \
    --probe-checkpoint "$root/fare_probe_matched/horizon_logreg_standardized.pt" \
    --out "$analysis/fare_inference_overhead.json" \
    --device "$DEVICE" --dtype "$dtype" --prompt-style "$prompt_style" \
    --max-new-tokens "$MAX_NEW_TOKENS" --samples "$SAMPLES" --warmup-samples "$WARMUP_SAMPLES"
}

run_one llama-2-7b-hf configs/llama2_7b_local_snapshot.yaml float16 qa
run_one qwen2-7b-instruct configs/qwen2_7b_instruct.yaml bfloat16 chat
run_one mistral-7b-instruct-v0.3 configs/mistral_7b_instruct_v0_3.yaml bfloat16 chat
