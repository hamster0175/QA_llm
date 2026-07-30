#!/usr/bin/env bash
set -euo pipefail

# Runs A Stitch-style low-confidence trigger baselines from existing online features.
# No generation and no API judging are performed.

run_one() {
  local model="$1"
  local dataset="$2"
  local setting="$3"
  local dev_features="$4"
  local test_features="$5"
  local analysis_root="$6"

  dev_features=$(resolve_feature_path "$dev_features" dev)
  test_features=$(resolve_feature_path "$test_features" test)
  if [[ ! -f "$dev_features" ]]; then
    echo "[skip] missing dev/calibration features for $model $dataset $setting: $dev_features" >&2
    return 0
  fi
  if [[ ! -f "$test_features" ]]; then
    echo "[skip] missing test features for $model $dataset $setting: $test_features" >&2
    return 0
  fi

  mkdir -p "$analysis_root"
  local out_json="$analysis_root/low_confidence_triggers.json"
  local out_csv="$analysis_root/low_confidence_triggers.csv"
  if [[ -f "$out_json" && "${FORCE:-0}" != "1" ]]; then
    echo "[skip] existing $out_json"
    return 0
  fi
  echo "[run] low-confidence triggers: model=$model dataset=$dataset setting=$setting"
  python -m qallmscan.online_external_baselines \
    --features "$test_features" \
    --calibration-features "$dev_features" \
    --out "$out_json" \
    --out-csv "$out_csv"
}


resolve_feature_path() {
  local requested="$1"
  local split="$2"
  local dataset_root=""
  if [[ -f "$requested" ]]; then
    echo "$requested"
    return 0
  fi
  if [[ "$requested" == *online_scalar_trajectory_v2_no_length* ]]; then
    local no_length_fallback="${requested/online_scalar_trajectory_v2_no_length/online_scalar_trajectory_v2}"
    if [[ -f "$no_length_fallback" ]]; then
      echo "$no_length_fallback"
      return 0
    fi
  fi
  if [[ "$requested" == *selected_standardized_baselines* ]]; then
    local selected_fallback="${requested/selected_standardized_baselines/selected}"
    if [[ -f "$selected_fallback" ]]; then
      echo "$selected_fallback"
      return 0
    fi
    if [[ "$selected_fallback" == *online_scalar_trajectory_v2_no_length* ]]; then
      local selected_v2_fallback="${selected_fallback/online_scalar_trajectory_v2_no_length/online_scalar_trajectory_v2}"
      if [[ -f "$selected_v2_fallback" ]]; then
        echo "$selected_v2_fallback"
        return 0
      fi
    fi
  fi
  case "$requested" in
    */selected_standardized_baselines/*) dataset_root="${requested%%/selected_standardized_baselines/*}" ;;
    */selected/*) dataset_root="${requested%%/selected/*}" ;;
    */compact/*) dataset_root="${requested%%/compact/*}" ;;
  esac
  if [[ -n "$dataset_root" ]]; then
    local compact_candidate="$dataset_root/compact/${split}.npz"
    if [[ -f "$compact_candidate" ]]; then
      echo "$compact_candidate"
      return 0
    fi
    local dev_split_candidate="$dataset_root/dev_split/${split}.npz"
    if [[ -f "$dev_split_candidate" ]]; then
      echo "$dev_split_candidate"
      return 0
    fi
  fi
  echo "$requested"
}

# Llama2 full settings.
run_one llama2-7b-hf halueval full \
  outputs/features/llama-2-7b-hf/halueval_qa_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/dev.npz \
  outputs/features/llama-2-7b-hf/halueval_qa_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz \
  outputs/analysis/llama-2-7b-hf/halueval_qa_online_standardized_baselines
run_one llama2-7b-hf sciq full \
  outputs/features/llama-2-7b-hf/sciq_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/dev.npz \
  outputs/features/llama-2-7b-hf/sciq_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz \
  outputs/analysis/llama-2-7b-hf/sciq_online_standardized_baselines
run_one llama2-7b-hf triviaqa full \
  outputs/features/llama-2-7b-hf/triviaqa_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/dev.npz \
  outputs/features/llama-2-7b-hf/triviaqa_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz \
  outputs/analysis/llama-2-7b-hf/triviaqa_online_standardized_baselines
run_one llama2-7b-hf truthfulqa full \
  outputs/features/llama-2-7b-hf/truthfulqa_online_generation_full_standardized/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/dev.npz \
  outputs/features/llama-2-7b-hf/truthfulqa_online_generation_full_standardized/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz \
  outputs/analysis/llama-2-7b-hf/truthfulqa_online_generation_full_standardized_baselines

# Llama2 non-empty strict settings.
run_one llama2-7b-hf halueval non_empty_strict \
  outputs/features/llama-2-7b-hf/halueval_qa_online_non_empty_strict/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/dev.npz \
  outputs/features/llama-2-7b-hf/halueval_qa_online_non_empty_strict/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz \
  outputs/analysis/llama-2-7b-hf/halueval_qa_online_non_empty_strict
run_one llama2-7b-hf sciq non_empty_strict \
  outputs/features/llama-2-7b-hf/sciq_online_non_empty_strict/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/dev.npz \
  outputs/features/llama-2-7b-hf/sciq_online_non_empty_strict/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz \
  outputs/analysis/llama-2-7b-hf/sciq_online_non_empty_strict
run_one llama2-7b-hf triviaqa non_empty_strict \
  outputs/features/llama-2-7b-hf/triviaqa_online_non_empty_strict/compact/dev.npz \
  outputs/features/llama-2-7b-hf/triviaqa_online_non_empty_strict/compact/test.npz \
  outputs/analysis/llama-2-7b-hf/triviaqa_online_non_empty_strict

# Qwen2 same-model settings.
run_one qwen2-7b-instruct halueval full \
  outputs/features/qwen2-7b-instruct/halueval_qa_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/dev.npz \
  outputs/features/qwen2-7b-instruct/halueval_qa_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz \
  outputs/analysis/qwen2-7b-instruct/halueval_qa_online_standardized_baselines
run_one qwen2-7b-instruct triviaqa full \
  outputs/features/qwen2-7b-instruct/triviaqa_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/dev.npz \
  outputs/features/qwen2-7b-instruct/triviaqa_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz \
  outputs/analysis/qwen2-7b-instruct/triviaqa_online_standardized_baselines
run_one qwen2-7b-instruct sciq full \
  outputs/features/qwen2-7b-instruct/sciq_online/selected_standardized_baselines/online_scalar_trajectory_v2/dev.npz \
  outputs/features/qwen2-7b-instruct/sciq_online/selected_standardized_baselines/online_scalar_trajectory_v2/test.npz \
  outputs/analysis/qwen2-7b-instruct/sciq_online_standardized_baselines

# Mistral same-model settings.
run_one mistral-7b-instruct-v0.3 halueval full \
  outputs/features/mistral-7b-instruct-v0.3/halueval_qa_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/dev.npz \
  outputs/features/mistral-7b-instruct-v0.3/halueval_qa_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz \
  outputs/analysis/mistral-7b-instruct-v0.3/halueval_qa_online_standardized_baselines
run_one mistral-7b-instruct-v0.3 triviaqa full \
  outputs/features/mistral-7b-instruct-v0.3/triviaqa_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/dev.npz \
  outputs/features/mistral-7b-instruct-v0.3/triviaqa_online/selected_standardized_baselines/online_scalar_trajectory_v2_no_length/test.npz \
  outputs/analysis/mistral-7b-instruct-v0.3/triviaqa_online_standardized_baselines

echo "Low-confidence trigger baselines complete."
