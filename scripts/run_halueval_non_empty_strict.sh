#!/usr/bin/env bash
set -euo pipefail

MODEL_CONFIG=${MODEL_CONFIG:-configs/llama2_7b.yaml}
DETECTOR_CONFIG=${DETECTOR_CONFIG:-configs/detector_horizon_logreg_standardized.yaml}
export HF_HOME=${HF_HOME:-/root/autodl-tmp/cache}
export HF_HUB_CACHE=${HF_HUB_CACHE:-$HF_HOME/hub}
DEVICE=${DEVICE:-cuda}
DTYPE=${DTYPE:-float16}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-64}
BATCH_SIZE=${BATCH_SIZE:-4}
SAVE_EVERY_BATCHES=${SAVE_EVERY_BATCHES:-25}
SEED=${SEED:-42}
DEV_FRACTION=${DEV_FRACTION:-0.2}
NUM_BOOTSTRAP=${NUM_BOOTSTRAP:-2000}
CLEAN_REBUILT_TRAIN_INTERMEDIATES=${CLEAN_REBUILT_TRAIN_INTERMEDIATES:-true}

DATA_ROOT=${DATA_ROOT:-data/halueval_qa_online}
GEN_ROOT=${GEN_ROOT:-outputs/generations/halueval_qa_online}
BASE_FEATURE_ROOT=${BASE_FEATURE_ROOT:-outputs/features/llama-2-7b-hf/halueval_qa_online}
REPLAY_FEATURE_ROOT=${REPLAY_FEATURE_ROOT:-$BASE_FEATURE_ROOT/replay_strict}

STRICT_FEATURE_ROOT=${STRICT_FEATURE_ROOT:-outputs/features/llama-2-7b-hf/halueval_qa_online_non_empty_strict}
STRICT_CHECKPOINT_ROOT=${STRICT_CHECKPOINT_ROOT:-outputs/checkpoints/llama-2-7b-hf/halueval_qa_online_non_empty_strict}
STRICT_RESULT_ROOT=${STRICT_RESULT_ROOT:-outputs/results/llama-2-7b-hf/halueval_qa_online_non_empty_strict}
STRICT_ANALYSIS_ROOT=${STRICT_ANALYSIS_ROOT:-outputs/analysis/halueval_qa_online_non_empty_strict}
PRIMARY_METHOD=${PRIMARY_METHOD:-online_scalar_trajectory_v2}

methods=(
  online_length_only
  online_uncertainty_only
  online_scalar_only
  online_trajectory_v2_only
  online_scalar_no_length
  online_scalar_trajectory_v2_no_length
  online_scalar_trajectory_v2
)

mkdir -p \
  "$DATA_ROOT" "$GEN_ROOT" \
  "$REPLAY_FEATURE_ROOT/scalar" "$REPLAY_FEATURE_ROOT/trajectory_v2" "$REPLAY_FEATURE_ROOT/compact" \
  "$STRICT_FEATURE_ROOT/compact" "$STRICT_FEATURE_ROOT/dev_split" "$STRICT_FEATURE_ROOT/selected" \
  "$STRICT_CHECKPOINT_ROOT" "$STRICT_RESULT_ROOT" "$STRICT_ANALYSIS_ROOT"

if [[ ! -f "$DATA_ROOT/train_questions.jsonl" ]]; then
  python -m qallmscan halueval-online-questions \
    --data data/halueval_qa/train.jsonl \
    --out "$DATA_ROOT/train_questions.jsonl"
fi
if [[ ! -f "$DATA_ROOT/test_questions.jsonl" ]]; then
  python -m qallmscan halueval-online-questions \
    --data data/halueval_qa/test.jsonl \
    --out "$DATA_ROOT/test_questions.jsonl"
fi

for split in train test; do
  if [[ ! -f "$GEN_ROOT/${split}_deepseek.jsonl" ]]; then
    echo "Missing judged HaluEval generations: $GEN_ROOT/${split}_deepseek.jsonl" >&2
    echo "This strict script never calls DeepSeek; run the standard HaluEval generation/judge flow first." >&2
    exit 1
  fi

  if [[ ! -f "$REPLAY_FEATURE_ROOT/compact/${split}.npz" ]]; then
    mkdir -p "$REPLAY_FEATURE_ROOT/scalar" "$REPLAY_FEATURE_ROOT/trajectory_v2" "$REPLAY_FEATURE_ROOT/compact"
    if [[ ! -f "$REPLAY_FEATURE_ROOT/scalar/${split}.npz" ]]; then
      python -m qallmscan.replay_online_features \
        --config "$MODEL_CONFIG" \
        --generations "$GEN_ROOT/${split}_deepseek.jsonl" \
        --out "$REPLAY_FEATURE_ROOT/scalar/${split}.npz" \
        --device "$DEVICE" \
        --dtype "$DTYPE" \
        --batch-size "$BATCH_SIZE" \
        --max-new-tokens "$MAX_NEW_TOKENS" \
        --dataset-name halueval_qa_online
    fi

    if [[ ! -f "$REPLAY_FEATURE_ROOT/trajectory_v2/${split}.npz" ]]; then
      python -m qallmscan online-feature-transforms trajectory \
        --features "$REPLAY_FEATURE_ROOT/scalar/${split}.npz" \
        --out "$REPLAY_FEATURE_ROOT/trajectory_v2/${split}.npz" \
        --recent-window 3
    fi

    python -m qallmscan online-feature-transforms compact-diagnostics \
      --features "$REPLAY_FEATURE_ROOT/trajectory_v2/${split}.npz" \
      --out "$REPLAY_FEATURE_ROOT/compact/${split}.npz"
  fi

  python -m qallmscan online-feature-transforms filter-generations \
    --features "$REPLAY_FEATURE_ROOT/compact/${split}.npz" \
    --generations "$GEN_ROOT/${split}_deepseek.jsonl" \
    --out "$STRICT_FEATURE_ROOT/compact/${split}.npz" \
    --min-answer-words 1 \
    --require-all
done

if [[ ! -f "$STRICT_FEATURE_ROOT/dev_split/train.npz" || ! -f "$STRICT_FEATURE_ROOT/dev_split/dev.npz" ]]; then
  python -m qallmscan online-feature-transforms split \
    --features "$STRICT_FEATURE_ROOT/compact/train.npz" \
    --train-out "$STRICT_FEATURE_ROOT/dev_split/train.npz" \
    --dev-out "$STRICT_FEATURE_ROOT/dev_split/dev.npz" \
    --dev-fraction "$DEV_FRACTION" \
    --group-by question \
    --seed "$SEED"
fi

for method in "${methods[@]}"; do
  mkdir -p "$STRICT_FEATURE_ROOT/selected/$method" "$STRICT_CHECKPOINT_ROOT/$method" "$STRICT_RESULT_ROOT/$method"
  for split in train dev test; do
    case "$split" in
      train) source_file="$STRICT_FEATURE_ROOT/dev_split/train.npz" ;;
      dev) source_file="$STRICT_FEATURE_ROOT/dev_split/dev.npz" ;;
      test) source_file="$STRICT_FEATURE_ROOT/compact/test.npz" ;;
    esac
    out_file="$STRICT_FEATURE_ROOT/selected/$method/${split}.npz"
    if [[ ! -f "$out_file" ]]; then
      python -m qallmscan select-features \
        --features "$source_file" \
        --selection "configs/feature_training/${method}.json" \
        --out "$out_file"
    fi
  done

  checkpoint="$STRICT_CHECKPOINT_ROOT/$method/horizon_logreg_standardized.pt"
  result="$STRICT_RESULT_ROOT/$method/answer_level.json"
  if [[ ! -f "$checkpoint" ]]; then
    python -m qallmscan train-horizon-detector \
      --config "$DETECTOR_CONFIG" \
      --features "$STRICT_FEATURE_ROOT/selected/$method/train.npz" \
      --dev "$STRICT_FEATURE_ROOT/selected/$method/dev.npz" \
      --out "$checkpoint" \
      --device "$DEVICE"
  fi
  python -m qallmscan.online_generation_analysis \
    --checkpoint "$checkpoint" \
    --features "$STRICT_FEATURE_ROOT/selected/$method/test.npz" \
    --calibration-features "$STRICT_FEATURE_ROOT/selected/$method/dev.npz" \
    --out "$result" \
    --device "$DEVICE"
done

shuffle_method="online_scalar_trajectory_v2_shuffled_label"
mkdir -p "$STRICT_FEATURE_ROOT/selected/$shuffle_method" "$STRICT_CHECKPOINT_ROOT/$shuffle_method" "$STRICT_RESULT_ROOT/$shuffle_method"
if [[ ! -f "$STRICT_FEATURE_ROOT/selected/$shuffle_method/train.npz" ]]; then
  python -m qallmscan online-feature-transforms shuffle-labels \
    --features "$STRICT_FEATURE_ROOT/selected/$PRIMARY_METHOD/train.npz" \
    --out "$STRICT_FEATURE_ROOT/selected/$shuffle_method/train.npz" \
    --seed "$SEED"
fi
for split in dev test; do
  if [[ ! -f "$STRICT_FEATURE_ROOT/selected/$shuffle_method/${split}.npz" ]]; then
    cp "$STRICT_FEATURE_ROOT/selected/$PRIMARY_METHOD/${split}.npz" "$STRICT_FEATURE_ROOT/selected/$shuffle_method/${split}.npz"
  fi
done
checkpoint="$STRICT_CHECKPOINT_ROOT/$shuffle_method/horizon_logreg_standardized.pt"
result="$STRICT_RESULT_ROOT/$shuffle_method/answer_level.json"
if [[ ! -f "$checkpoint" ]]; then
  python -m qallmscan train-horizon-detector \
    --config "$DETECTOR_CONFIG" \
    --features "$STRICT_FEATURE_ROOT/selected/$shuffle_method/train.npz" \
    --dev "$STRICT_FEATURE_ROOT/selected/$shuffle_method/dev.npz" \
    --out "$checkpoint" \
    --device "$DEVICE"
fi
python -m qallmscan.online_generation_analysis \
  --checkpoint "$checkpoint" \
  --features "$STRICT_FEATURE_ROOT/selected/$shuffle_method/test.npz" \
  --calibration-features "$STRICT_FEATURE_ROOT/selected/$shuffle_method/dev.npz" \
  --out "$result" \
  --device "$DEVICE"

for baseline in online_uncertainty_only online_length_only online_scalar_only online_scalar_no_length online_scalar_trajectory_v2_no_length online_trajectory_v2_only; do
  python -m qallmscan.online_bootstrap_compare \
    --baseline-checkpoint "$STRICT_CHECKPOINT_ROOT/$baseline/horizon_logreg_standardized.pt" \
    --candidate-checkpoint "$STRICT_CHECKPOINT_ROOT/$PRIMARY_METHOD/horizon_logreg_standardized.pt" \
    --features "$STRICT_FEATURE_ROOT/selected/$PRIMARY_METHOD/test.npz" \
    --baseline-features "$STRICT_FEATURE_ROOT/selected/$baseline/test.npz" \
    --candidate-features "$STRICT_FEATURE_ROOT/selected/$PRIMARY_METHOD/test.npz" \
    --out "$STRICT_ANALYSIS_ROOT/bootstrap_${baseline}_vs_${PRIMARY_METHOD}.json" \
    --device "$DEVICE" \
    --resample-group question \
    --num-resamples "$NUM_BOOTSTRAP"
done

python -m qallmscan.generation_failure_baseline \
  --generations "$GEN_ROOT/test_deepseek.jsonl" \
  --out "$STRICT_ANALYSIS_ROOT/generation_failure_oracle_baselines.json"

python -m qallmscan.online_result_table \
  --results-root "$STRICT_RESULT_ROOT" \
  --out-json "$STRICT_ANALYSIS_ROOT/summary.json" \
  --out-csv "$STRICT_ANALYSIS_ROOT/summary.csv"

echo "HaluEval non-empty strict experiment complete: $STRICT_RESULT_ROOT"
