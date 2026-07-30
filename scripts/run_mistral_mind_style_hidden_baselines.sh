#!/usr/bin/env bash
set -euo pipefail

MODEL_SLUG=${MODEL_SLUG:-mistral-7b-instruct-v0.3}
DEVICE=${DEVICE:-cuda}
NUM_BOOTSTRAP=${NUM_BOOTSTRAP:-2000}
PRIMARY_METHOD=${PRIMARY_METHOD:-online_scalar_trajectory_v2_no_length}

run_one() {
  local dataset_slug="$1"
  local standard_suffix="$2"

  MODEL_SLUG="$MODEL_SLUG" \
  DATASET_SLUG="$dataset_slug" \
  FEATURE_ROOT="outputs/features/$MODEL_SLUG/$dataset_slug" \
  PRIMARY_SELECTED_ROOT="outputs/features/$MODEL_SLUG/$dataset_slug/selected_standardized_baselines" \
  PRIMARY_CHECKPOINT_ROOT="outputs/checkpoints/$MODEL_SLUG/${dataset_slug}_standardized_baselines" \
  CHECKPOINT_ROOT="outputs/checkpoints/$MODEL_SLUG/${dataset_slug}_mind_hidden_baselines" \
  RESULT_ROOT="outputs/results/$MODEL_SLUG/${dataset_slug}_mind_hidden_baselines" \
  ANALYSIS_ROOT="outputs/analysis/$MODEL_SLUG/${dataset_slug}_mind_hidden_baselines" \
  WORK_ROOT="outputs/features/$MODEL_SLUG/$dataset_slug/mind_hidden_work" \
  PRIMARY_METHOD="$PRIMARY_METHOD" \
  DEVICE="$DEVICE" \
  NUM_BOOTSTRAP="$NUM_BOOTSTRAP" \
  bash scripts/run_mind_style_hidden_baselines.sh

  echo "Mistral hidden baselines complete for $standard_suffix"
}

run_one halueval_qa_online halueval
run_one triviaqa_online triviaqa
