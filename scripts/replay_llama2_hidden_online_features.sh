#!/usr/bin/env bash
set -euo pipefail

# Re-score existing judged Llama2 generations to recover online.hidden_* summary features.
# This does not generate new answers and does not call DeepSeek/API judging.

DEVICE=${DEVICE:-cuda}
DTYPE=${DTYPE:-float16}
BATCH_SIZE=${BATCH_SIZE:-1}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-64}
MODEL_CONFIG=${MODEL_CONFIG:-configs/llama2_7b_local_snapshot.yaml}
MODEL_SLUG=${MODEL_SLUG:-llama-2-7b-hf}
PROMPT_STYLE=${PROMPT_STYLE:-qa}
NUM_BOOTSTRAP=${NUM_BOOTSTRAP:-2000}

run_replay_split() {
  local generation_file="$1"
  local dataset_name="$2"
  local out_file="$3"
  if [[ -f "$out_file" && "${FORCE_REPLAY:-0}" != "1" ]]; then
    echo "[skip] existing replay features $out_file"
    return 0
  fi
  mkdir -p "$(dirname "$out_file")"
  python -m qallmscan.replay_online_features     --config "$MODEL_CONFIG"     --generations "$generation_file"     --out "$out_file"     --device "$DEVICE"     --dtype "$DTYPE"     --batch-size "$BATCH_SIZE"     --max-new-tokens "$MAX_NEW_TOKENS"     --dataset-name "$dataset_name"     --include-hidden     --prompt-style "$PROMPT_STYLE"
}

run_transform_split() {
  local raw_file="$1"
  local trajectory_file="$2"
  local compact_file="$3"
  mkdir -p "$(dirname "$trajectory_file")" "$(dirname "$compact_file")"
  if [[ ! -f "$trajectory_file" || "${FORCE_TRANSFORM:-0}" == "1" ]]; then
    python -m qallmscan online-feature-transforms trajectory       --features "$raw_file"       --out "$trajectory_file"
  fi
  if [[ ! -f "$compact_file" || "${FORCE_TRANSFORM:-0}" == "1" ]]; then
    python -m qallmscan online-feature-transforms compact-diagnostics       --features "$trajectory_file"       --out "$compact_file"
  fi
}

run_dataset() {
  local dataset_slug="$1"
  local generation_root="$2"
  local replay_feature_root="outputs/features/$MODEL_SLUG/${dataset_slug}_hidden_replay"
  local primary_feature_root="outputs/features/$MODEL_SLUG/$dataset_slug"
  local primary_checkpoint_root="outputs/checkpoints/$MODEL_SLUG/${dataset_slug}_standardized_baselines"

  if [[ ! -f "$generation_root/train_deepseek.jsonl" || ! -f "$generation_root/test_deepseek.jsonl" ]]; then
    echo "Missing judged train/test generations under $generation_root" >&2
    exit 1
  fi

  mkdir -p "$replay_feature_root/raw" "$replay_feature_root/trajectory_v2" "$replay_feature_root/compact"
  for split in train test; do
    run_replay_split       "$generation_root/${split}_deepseek.jsonl"       "$dataset_slug"       "$replay_feature_root/raw/${split}.npz"
    run_transform_split       "$replay_feature_root/raw/${split}.npz"       "$replay_feature_root/trajectory_v2/${split}.npz"       "$replay_feature_root/compact/${split}.npz"
  done
  if [[ -f "$generation_root/dev_deepseek.jsonl" ]]; then
    run_replay_split       "$generation_root/dev_deepseek.jsonl"       "$dataset_slug"       "$replay_feature_root/raw/dev.npz"
    run_transform_split       "$replay_feature_root/raw/dev.npz"       "$replay_feature_root/trajectory_v2/dev.npz"       "$replay_feature_root/compact/dev.npz"
  fi

  MODEL_SLUG="$MODEL_SLUG"   DATASET_SLUG="$dataset_slug"   FEATURE_ROOT="$replay_feature_root"   PRIMARY_SELECTED_ROOT="$primary_feature_root/selected_standardized_baselines"   PRIMARY_CHECKPOINT_ROOT="$primary_checkpoint_root"   CHECKPOINT_ROOT="outputs/checkpoints/$MODEL_SLUG/${dataset_slug}_mind_hidden_baselines"   RESULT_ROOT="outputs/results/$MODEL_SLUG/${dataset_slug}_mind_hidden_baselines"   ANALYSIS_ROOT="outputs/analysis/$MODEL_SLUG/${dataset_slug}_mind_hidden_baselines"   WORK_ROOT="$replay_feature_root/mind_hidden_work"   DEVICE="$DEVICE"   NUM_BOOTSTRAP="$NUM_BOOTSTRAP"   bash scripts/run_mind_style_hidden_baselines.sh
}

run_dataset halueval_qa_online outputs/generations/halueval_qa_online
run_dataset triviaqa_online outputs/generations/triviaqa_online

echo "Llama2 hidden replay and MIND-style baselines complete."
