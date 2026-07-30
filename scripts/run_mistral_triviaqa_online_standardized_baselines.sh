#!/usr/bin/env bash
set -euo pipefail

MODEL_CONFIG=${MODEL_CONFIG:-configs/mistral_7b_instruct_v0_3.yaml}
MODEL_SLUG=${MODEL_SLUG:-mistral-7b-instruct-v0.3}
DETECTOR_CONFIG=${DETECTOR_CONFIG:-configs/detector_horizon_logreg_standardized.yaml}
export HF_HOME=${HF_HOME:-/root/autodl-tmp/cache}
export HF_HUB_CACHE=${HF_HUB_CACHE:-$HF_HOME/hub}
DEVICE=${DEVICE:-cuda}
DTYPE=${DTYPE:-float16}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-64}
BATCH_SIZE=${BATCH_SIZE:-2}
SAVE_EVERY_BATCHES=${SAVE_EVERY_BATCHES:-25}
PROMPT_STYLE=${PROMPT_STYLE:-chat}
API_MAX_RETRIES=${API_MAX_RETRIES:-8}
API_TIMEOUT_SECONDS=${API_TIMEOUT_SECONDS:-90}
SEED=${SEED:-42}
TRAIN_LIMIT=${TRAIN_LIMIT:-2000}
DEV_LIMIT=${DEV_LIMIT:-1000}
TEST_LIMIT=${TEST_LIMIT:-1000}
NUM_BOOTSTRAP=${NUM_BOOTSTRAP:-2000}
DATA_ROOT=${DATA_ROOT:-data/triviaqa_online}
RAW_ROOT=${RAW_ROOT:-data/triviaqa_raw}
GEN_ROOT=${GEN_ROOT:-outputs/generations/$MODEL_SLUG/triviaqa_online}
FEATURE_ROOT=${FEATURE_ROOT:-outputs/features/$MODEL_SLUG/triviaqa_online}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-outputs/checkpoints/$MODEL_SLUG/triviaqa_online_standardized_baselines}
RESULT_ROOT=${RESULT_ROOT:-outputs/results/$MODEL_SLUG/triviaqa_online_standardized_baselines}
ANALYSIS_ROOT=${ANALYSIS_ROOT:-outputs/analysis/$MODEL_SLUG/triviaqa_online_standardized_baselines}
PRIMARY_METHOD=${PRIMARY_METHOD:-online_scalar_trajectory_v2}
SELECTED_ROOT=${SELECTED_ROOT:-$FEATURE_ROOT/selected_standardized_baselines}

mkdir -p \
  "$DATA_ROOT" "$RAW_ROOT" "$GEN_ROOT" \
  "$FEATURE_ROOT/raw" "$FEATURE_ROOT/deepseek" "$FEATURE_ROOT/trajectory_v2" "$FEATURE_ROOT/compact" \
  "$SELECTED_ROOT" "$CHECKPOINT_ROOT" "$RESULT_ROOT" "$ANALYSIS_ROOT"

count_lines() {
  local file="$1"
  if [[ -f "$file" ]]; then
    wc -l < "$file" | tr -d ' '
  else
    echo 0
  fi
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
    echo "[$(date '+%F %T')] Mistral TriviaQA $split DeepSeek judged: $done_count/$total"
    if [[ "$done_count" -ge "$total" ]]; then
      break
    fi
    python -m qallmscan judge-generations \
      --generations "$generations" \
      --out "$judged" \
      --timeout-seconds "$API_TIMEOUT_SECONDS" \
      --max-retries "$API_MAX_RETRIES"
  done
}

python -m qallmscan triviaqa-online-questions \
  --raw-out-dir "$RAW_ROOT" \
  --out-dir "$DATA_ROOT" \
  --train-limit "$TRAIN_LIMIT" \
  --dev-limit "$DEV_LIMIT" \
  --test-limit "$TEST_LIMIT" \
  --seed "$SEED"

for split in train dev test; do
  if [[ ! -f "$FEATURE_ROOT/compact/${split}.npz" ]]; then
    python -m qallmscan online-generation-features \
      --config "$MODEL_CONFIG" \
      --data "$DATA_ROOT/${split}_questions.jsonl" \
      --out "$FEATURE_ROOT/raw/${split}.npz" \
      --generations-out "$GEN_ROOT/${split}.jsonl" \
      --device "$DEVICE" \
      --dtype "$DTYPE" \
      --max-new-tokens "$MAX_NEW_TOKENS" \
      --capture-every 1 \
      --num-generations 1 \
      --batch-size "$BATCH_SIZE" \
      --save-every-batches "$SAVE_EVERY_BATCHES" \
      --prompt-style "$PROMPT_STYLE" \
      --label-source input \
      --dataset-name triviaqa_online \
      --resume

    judge_split_if_needed "$split"

    python -m qallmscan relabel-online-features \
      --features "$FEATURE_ROOT/raw/${split}.npz" \
      --judged-generations "$GEN_ROOT/${split}_deepseek.jsonl" \
      --out "$FEATURE_ROOT/deepseek/${split}.npz" \
      --require-all

    python -m qallmscan online-feature-transforms trajectory \
      --features "$FEATURE_ROOT/deepseek/${split}.npz" \
      --out "$FEATURE_ROOT/trajectory_v2/${split}.npz" \
      --recent-window 3

    python -m qallmscan online-feature-transforms compact-diagnostics \
      --features "$FEATURE_ROOT/trajectory_v2/${split}.npz" \
      --out "$FEATURE_ROOT/compact/${split}.npz"
  else
    echo "Compact Mistral TriviaQA features already exist for ${split}; skipping generation pipeline."
  fi
done

methods=(
  online_length_only
  online_uncertainty_only
  online_scalar_only
  online_trajectory_v2_only
  online_scalar_no_length
  online_scalar_trajectory_v2_no_length
  online_scalar_trajectory_v2
)

for method in "${methods[@]}"; do
  mkdir -p "$SELECTED_ROOT/$method" "$CHECKPOINT_ROOT/$method" "$RESULT_ROOT/$method"
  for split in train dev test; do
    out_file="$SELECTED_ROOT/$method/${split}.npz"
    if [[ ! -f "$out_file" ]]; then
      python -m qallmscan select-features \
        --features "$FEATURE_ROOT/compact/${split}.npz" \
        --selection "configs/feature_training/${method}.json" \
        --out "$out_file"
    fi
  done

  checkpoint="$CHECKPOINT_ROOT/$method/horizon_logreg_standardized.pt"
  result="$RESULT_ROOT/$method/answer_level.json"
  if [[ ! -f "$checkpoint" ]]; then
    python -m qallmscan train-horizon-detector \
      --config "$DETECTOR_CONFIG" \
      --features "$SELECTED_ROOT/$method/train.npz" \
      --dev "$SELECTED_ROOT/$method/dev.npz" \
      --out "$checkpoint" \
      --device "$DEVICE"
  fi
  python -m qallmscan.online_generation_analysis \
    --checkpoint "$checkpoint" \
    --features "$SELECTED_ROOT/$method/test.npz" \
    --calibration-features "$SELECTED_ROOT/$method/dev.npz" \
    --out "$result" \
    --device "$DEVICE"
done

shuffle_method="online_scalar_trajectory_v2_shuffled_label"
mkdir -p "$SELECTED_ROOT/$shuffle_method" "$CHECKPOINT_ROOT/$shuffle_method" "$RESULT_ROOT/$shuffle_method"
if [[ ! -f "$SELECTED_ROOT/$shuffle_method/train.npz" ]]; then
  python -m qallmscan online-feature-transforms shuffle-labels \
    --features "$SELECTED_ROOT/$PRIMARY_METHOD/train.npz" \
    --out "$SELECTED_ROOT/$shuffle_method/train.npz" \
    --seed "$SEED"
fi
for split in dev test; do
  if [[ ! -f "$SELECTED_ROOT/$shuffle_method/${split}.npz" ]]; then
    cp "$SELECTED_ROOT/$PRIMARY_METHOD/${split}.npz" "$SELECTED_ROOT/$shuffle_method/${split}.npz"
  fi
done
checkpoint="$CHECKPOINT_ROOT/$shuffle_method/horizon_logreg_standardized.pt"
result="$RESULT_ROOT/$shuffle_method/answer_level.json"
if [[ ! -f "$checkpoint" ]]; then
  python -m qallmscan train-horizon-detector \
    --config "$DETECTOR_CONFIG" \
    --features "$SELECTED_ROOT/$shuffle_method/train.npz" \
    --dev "$SELECTED_ROOT/$shuffle_method/dev.npz" \
    --out "$checkpoint" \
    --device "$DEVICE"
fi
python -m qallmscan.online_generation_analysis \
  --checkpoint "$checkpoint" \
  --features "$SELECTED_ROOT/$shuffle_method/test.npz" \
  --calibration-features "$SELECTED_ROOT/$shuffle_method/dev.npz" \
  --out "$result" \
  --device "$DEVICE"

for baseline in online_uncertainty_only online_length_only online_scalar_only online_scalar_no_length online_scalar_trajectory_v2_no_length online_trajectory_v2_only; do
  python -m qallmscan.online_bootstrap_compare \
    --baseline-checkpoint "$CHECKPOINT_ROOT/$baseline/horizon_logreg_standardized.pt" \
    --candidate-checkpoint "$CHECKPOINT_ROOT/$PRIMARY_METHOD/horizon_logreg_standardized.pt" \
    --features "$SELECTED_ROOT/$PRIMARY_METHOD/test.npz" \
    --baseline-features "$SELECTED_ROOT/$baseline/test.npz" \
    --candidate-features "$SELECTED_ROOT/$PRIMARY_METHOD/test.npz" \
    --out "$ANALYSIS_ROOT/bootstrap_${baseline}_vs_${PRIMARY_METHOD}.json" \
    --device "$DEVICE" \
    --resample-group question \
    --num-resamples "$NUM_BOOTSTRAP"
done

python -m qallmscan.online_result_table \
  --results-root "$RESULT_ROOT" \
  --out-json "$ANALYSIS_ROOT/summary.json" \
  --out-csv "$ANALYSIS_ROOT/summary.csv"

echo "Mistral TriviaQA standardized baseline matrix complete."
echo "Results: $RESULT_ROOT"
echo "Analysis: $ANALYSIS_ROOT"
