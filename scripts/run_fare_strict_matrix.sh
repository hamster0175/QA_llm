#!/usr/bin/env bash
set -euo pipefail

# Run the strict FARE protocol after all three-model/four-dataset input cells
# have been collected.  This script never generates text or calls DeepSeek;
# it only derives effective-time features and trains/evaluates detectors.
DEVICE=${DEVICE:-cuda}
NUM_BOOTSTRAP=${NUM_BOOTSTRAP:-2000}
KEEP_DERIVED=${KEEP_DERIVED:-0}
DISK_SAFE=${DISK_SAFE:-0}
MODELS=${MODELS:-"llama-2-7b-hf qwen2-7b-instruct mistral-7b-instruct-v0.3"}
DATASETS=${DATASETS:-"halueval_qa_online triviaqa_online sciq_online truthfulqa_online_basic"}

resolve_generation_root() {
  local model="$1" dataset="$2"
  if [[ "$model" == "llama-2-7b-hf" ]]; then
    if [[ "$dataset" == "truthfulqa_online_basic" ]]; then
      printf '%s\n' "outputs/generations/llama-2-7b-hf/truthfulqa_online_basic"
    else
      printf '%s\n' "outputs/generations/$dataset"
    fi
  else
    printf '%s\n' "outputs/generations/$model/$dataset"
  fi
}

resolve_feature_root() {
  local model="$1" dataset="$2"
  if [[ "$model" == "llama-2-7b-hf" && "$dataset" == "halueval_qa_online" ]]; then
    printf '%s\n' "outputs/features/$model/${dataset}_fare_replay"
  elif [[ "$model" == "llama-2-7b-hf" && "$dataset" == "triviaqa_online" ]]; then
    printf '%s\n' "outputs/features/$model/${dataset}_fare_replay"
  elif [[ "$model" == "llama-2-7b-hf" && "$dataset" == "truthfulqa_online_basic" ]]; then
    printf '%s\n' "outputs/features/$model/${dataset}_fare_replay"
  else
    printf '%s\n' "outputs/features/$model/$dataset"
  fi
}

cell_complete() {
  local model="$1" dataset="$2"
  local results="outputs/results/$model/${dataset}_fare_strict"
  local analysis="outputs/analysis/$model/${dataset}_fare_strict"
  local method
  [[ -f "$analysis/summary.json" ]] || return 1
  for method in fare_prompt_scalar fare_prompt_probe fare_current fare_dynamics_only_matched fare_dynamics_matched fare_probe_matched fare_dynamics_time_shuffled; do
    [[ -f "$results/$method/answer_level.json" ]] || return 1
  done
}

for model in $MODELS; do
  for dataset in $DATASETS; do
    if cell_complete "$model" "$dataset"; then
      echo "[FARE strict] already complete: model=$model dataset=$dataset"
      continue
    fi
    feature_root=$(resolve_feature_root "$model" "$dataset")
    generation_root=$(resolve_generation_root "$model" "$dataset")
    echo "[FARE strict] model=$model dataset=$dataset feature_root=$feature_root generation_root=$generation_root"
    MODEL_SLUG="$model" \
      DATASET_SLUG="$dataset" \
      SOURCE_ROOT="$feature_root" \
      GENERATION_ROOT="$generation_root" \
      DEVICE="$DEVICE" \
      NUM_BOOTSTRAP="$NUM_BOOTSTRAP" \
      KEEP_DERIVED="$KEEP_DERIVED" \
      DISK_SAFE="$DISK_SAFE" \
      bash scripts/run_fare_strict_cell.sh
  done
done

python scripts/audit_fare_matrix.py \
  --root . \
  --out-json outputs/analysis/fare_matrix_audit.json \
  --out-csv outputs/analysis/fare_matrix_audit.csv

echo "Strict FARE matrix complete."
