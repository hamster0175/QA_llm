#!/usr/bin/env bash
set -euo pipefail

# Training-free full-answer uncertainty baselines. These do not generate answers
# and do not call DeepSeek. They reuse existing online trajectory feature files.

run_one() {
  local model="$1"
  local dataset="$2"
  local features="$3"
  local calibration="${4:-}"
  local generations="${5:-}"
  local out_root="outputs/analysis/${model}/${dataset}_standardized_baselines"
  local out_json="${out_root}/full_answer_uncertainty_baselines.json"
  local out_csv="${out_root}/full_answer_uncertainty_baselines.csv"

  if [[ ! -f "$features" ]]; then
    echo "[skip] missing features: $features" >&2
    return 0
  fi

  mkdir -p "$out_root"
  local args=(
    -m qallmscan.online_external_baselines
    --features "$features"
    --out "$out_json"
    --out-csv "$out_csv"
  )
  if [[ -n "$calibration" && -f "$calibration" ]]; then
    args+=(--calibration-features "$calibration")
  fi
  if [[ -n "$generations" && -f "$generations" ]]; then
    args+=(--generations "$generations")
  fi

  echo "[run] ${model}/${dataset}"
  python "${args[@]}"
}

run_one \
  "llama-2-7b-hf" \
  "halueval" \
  "outputs/features/llama-2-7b-hf/halueval_qa_online/trajectory_v2/test.npz" \
  "" \
  "outputs/generations/halueval_qa_online/test_deepseek.jsonl"

run_one \
  "llama-2-7b-hf" \
  "triviaqa" \
  "outputs/features/llama-2-7b-hf/triviaqa_online_hidden_replay/trajectory_v2/test.npz" \
  "outputs/features/llama-2-7b-hf/triviaqa_online_hidden_replay/trajectory_v2/dev.npz" \
  "outputs/generations/triviaqa_online/test_deepseek.jsonl"

run_one \
  "llama-2-7b-hf" \
  "sciq" \
  "outputs/features/llama-2-7b-hf/sciq_online/trajectory_v2/test.npz" \
  "outputs/features/llama-2-7b-hf/sciq_online/trajectory_v2/dev.npz" \
  "outputs/generations/sciq_online/test_deepseek.jsonl"

run_one \
  "qwen2-7b-instruct" \
  "halueval" \
  "outputs/features/qwen2-7b-instruct/halueval_qa_online/trajectory_v2/test.npz" \
  "" \
  "outputs/generations/qwen2-7b-instruct/halueval_qa_online/test_deepseek.jsonl"

run_one \
  "qwen2-7b-instruct" \
  "triviaqa" \
  "outputs/features/qwen2-7b-instruct/triviaqa_online/trajectory_v2/test.npz" \
  "outputs/features/qwen2-7b-instruct/triviaqa_online/trajectory_v2/dev.npz" \
  "outputs/generations/qwen2-7b-instruct/triviaqa_online/test_deepseek.jsonl"

run_one \
  "qwen2-7b-instruct" \
  "sciq" \
  "outputs/features/qwen2-7b-instruct/sciq_online/trajectory_v2/test.npz" \
  "outputs/features/qwen2-7b-instruct/sciq_online/trajectory_v2/dev.npz" \
  "outputs/generations/qwen2-7b-instruct/sciq_online/test_deepseek.jsonl"

run_one \
  "mistral-7b-instruct-v0.3" \
  "halueval" \
  "outputs/features/mistral-7b-instruct-v0.3/halueval_qa_online/trajectory_v2/test.npz" \
  "" \
  "outputs/generations/mistral-7b-instruct-v0.3/halueval_qa_online/test_deepseek.jsonl"

run_one \
  "mistral-7b-instruct-v0.3" \
  "triviaqa" \
  "outputs/features/mistral-7b-instruct-v0.3/triviaqa_online/trajectory_v2/test.npz" \
  "outputs/features/mistral-7b-instruct-v0.3/triviaqa_online/trajectory_v2/dev.npz" \
  "outputs/generations/mistral-7b-instruct-v0.3/triviaqa_online/test_deepseek.jsonl"

python scripts/build_odd_hew_paper_tables.py
