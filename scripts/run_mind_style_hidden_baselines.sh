#!/usr/bin/env bash
set -euo pipefail

# MIND-style hidden-summary real-time probe baseline.
# It trains horizon-aware detectors on existing online.hidden_* summary features.

DEVICE=${DEVICE:-cuda}
SEED=${SEED:-42}
DEV_FRACTION=${DEV_FRACTION:-0.2}
NUM_BOOTSTRAP=${NUM_BOOTSTRAP:-2000}
DETECTOR_CONFIG=${DETECTOR_CONFIG:-configs/detector_horizon_logreg_standardized.yaml}
PRIMARY_METHOD=${PRIMARY_METHOD:-online_scalar_trajectory_v2_no_length}
CLEAN_SELECTED_TRAIN_DEV=${CLEAN_SELECTED_TRAIN_DEV:-0}
CLEAN_WORK_SPLIT=${CLEAN_WORK_SPLIT:-0}
FORCE_RESULT=${FORCE_RESULT:-0}

MODEL_SLUG=${MODEL_SLUG:?Set MODEL_SLUG, e.g. llama-2-7b-hf or qwen2-7b-instruct}
DATASET_SLUG=${DATASET_SLUG:?Set DATASET_SLUG, e.g. halueval_qa_online or triviaqa_online}
FEATURE_ROOT=${FEATURE_ROOT:-outputs/features/$MODEL_SLUG/$DATASET_SLUG}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-outputs/checkpoints/$MODEL_SLUG/${DATASET_SLUG}_mind_hidden_baselines}
RESULT_ROOT=${RESULT_ROOT:-outputs/results/$MODEL_SLUG/${DATASET_SLUG}_mind_hidden_baselines}
ANALYSIS_ROOT=${ANALYSIS_ROOT:-outputs/analysis/$MODEL_SLUG/${DATASET_SLUG}_mind_hidden_baselines}
WORK_ROOT=${WORK_ROOT:-$FEATURE_ROOT/mind_hidden_work}
PRIMARY_SELECTED_ROOT=${PRIMARY_SELECTED_ROOT:-$FEATURE_ROOT/selected_standardized_baselines}
PRIMARY_CHECKPOINT_ROOT=${PRIMARY_CHECKPOINT_ROOT:-outputs/checkpoints/$MODEL_SLUG/${DATASET_SLUG}_standardized_baselines}

mkdir -p "$WORK_ROOT" "$CHECKPOINT_ROOT" "$RESULT_ROOT" "$ANALYSIS_ROOT"

choose_source_features() {
  local split="$1"
  local candidates=(
    "$FEATURE_ROOT/compact/${split}.npz"
    "$FEATURE_ROOT/trajectory_v2/${split}.npz"
    "$FEATURE_ROOT/deepseek/${split}.npz"
    "$FEATURE_ROOT/replay_full/trajectory_v2/${split}.npz"
    "$FEATURE_ROOT/replay_full/dev_split/${split}.npz"
    "$FEATURE_ROOT/replay_full/compact/${split}.npz"
    "$FEATURE_ROOT/replay_strict/trajectory_v2/${split}.npz"
    "$FEATURE_ROOT/replay_strict/compact/${split}.npz"
    "$FEATURE_ROOT/compact/$PRIMARY_METHOD/${split}.npz"
    "$FEATURE_ROOT/dev_split/$PRIMARY_METHOD/${split}.npz"
  )
  local candidate
  for candidate in "${candidates[@]}"; do
    if [[ -f "$candidate" ]]; then
      echo "$candidate"
      return 0
    fi
  done
  echo ""
}

has_hidden_features() {
  local features="$1"
  python - "$features" <<'PYHIDDEN'
from pathlib import Path
import sys
from qallmscan.pipeline.feature_store import load_feature_records
records = load_feature_records(Path(sys.argv[1]))
names = [str(name) for name in records[0]["feature_names"]]
raise SystemExit(0 if any(name.startswith("online.hidden_") for name in names) else 1)
PYHIDDEN
}

TRAIN_SOURCE=$(choose_source_features train)
DEV_SOURCE=$(choose_source_features dev)
TEST_SOURCE=$(choose_source_features test)

if [[ -z "$TRAIN_SOURCE" || -z "$TEST_SOURCE" ]]; then
  echo "Missing train/test source features under $FEATURE_ROOT. Expected compact/, trajectory_v2/, or deepseek/." >&2
  exit 1
fi
if ! has_hidden_features "$TRAIN_SOURCE"; then
  echo "Source features do not contain online.hidden_*: $TRAIN_SOURCE" >&2
  echo "Re-run online-generation-features for this dataset/model, then relabel with existing *_deepseek.jsonl." >&2
  exit 1
fi
if ! has_hidden_features "$TEST_SOURCE"; then
  echo "Source features do not contain online.hidden_*: $TEST_SOURCE" >&2
  exit 1
fi

if [[ -z "$DEV_SOURCE" ]]; then
  if [[ ! -f "$WORK_ROOT/train.npz" || ! -f "$WORK_ROOT/dev.npz" ]]; then
    python -m qallmscan online-feature-transforms split \
      --features "$TRAIN_SOURCE" \
      --train-out "$WORK_ROOT/train.npz" \
      --dev-out "$WORK_ROOT/dev.npz" \
      --dev-fraction "$DEV_FRACTION" \
      --group-by question \
      --seed "$SEED"
  fi
  TRAIN_SOURCE="$WORK_ROOT/train.npz"
  DEV_SOURCE="$WORK_ROOT/dev.npz"
fi

methods=(
  online_hidden_only
  online_hidden_plus_scalar
  online_hidden_plus_odd_hew
)

for method in "${methods[@]}"; do
  mkdir -p "$WORK_ROOT/selected/$method" "$CHECKPOINT_ROOT/$method" "$RESULT_ROOT/$method"
  for split in train dev test; do
    case "$split" in
      train) source_file="$TRAIN_SOURCE" ;;
      dev) source_file="$DEV_SOURCE" ;;
      test) source_file="$TEST_SOURCE" ;;
    esac
    out_file="$WORK_ROOT/selected/$method/${split}.npz"
    if [[ ! -f "$out_file" ]]; then
      python -m qallmscan select-features \
        --features "$source_file" \
        --selection "configs/feature_training/${method}.json" \
        --out "$out_file"
    fi
  done

  checkpoint="$CHECKPOINT_ROOT/$method/horizon_logreg_standardized.pt"
  result="$RESULT_ROOT/$method/answer_level.json"
  if [[ ! -f "$checkpoint" ]]; then
    python -m qallmscan train-horizon-detector \
      --config "$DETECTOR_CONFIG" \
      --features "$WORK_ROOT/selected/$method/train.npz" \
      --dev "$WORK_ROOT/selected/$method/dev.npz" \
      --out "$checkpoint" \
      --device "$DEVICE"
  fi
  if [[ ! -f "$result" || "$FORCE_RESULT" == "1" ]]; then
    python -m qallmscan.online_generation_analysis \
      --checkpoint "$checkpoint" \
      --features "$WORK_ROOT/selected/$method/test.npz" \
      --calibration-features "$WORK_ROOT/selected/$method/dev.npz" \
      --out "$result" \
      --device "$DEVICE"
  fi

  if [[ "$CLEAN_SELECTED_TRAIN_DEV" == "1" ]]; then
    rm -f "$WORK_ROOT/selected/$method/train.npz" "$WORK_ROOT/selected/$method/dev.npz"
  fi
done

run_bootstrap_compare() {
  local baseline_checkpoint="$1"
  local candidate_checkpoint="$2"
  local features="$3"
  local baseline_features="$4"
  local candidate_features="$5"
  local out="$6"
  if [[ -f "$out" && "${FORCE_BOOTSTRAP:-0}" != "1" ]]; then
    echo "[skip] existing bootstrap $out"
    return 0
  fi
  python -m qallmscan.online_bootstrap_compare \
    --baseline-checkpoint "$baseline_checkpoint" \
    --candidate-checkpoint "$candidate_checkpoint" \
    --features "$features" \
    --baseline-features "$baseline_features" \
    --candidate-features "$candidate_features" \
    --out "$out" \
    --device "$DEVICE" \
    --resample-group question \
    --num-resamples "$NUM_BOOTSTRAP"
}

ensure_primary_selected_test() {
  local out_file="$PRIMARY_SELECTED_ROOT/$PRIMARY_METHOD/test.npz"
  if [[ -f "$out_file" ]]; then
    return 0
  fi
  local source_file=""
  local candidates=(
    "outputs/features/$MODEL_SLUG/$DATASET_SLUG/compact/test.npz"
    "outputs/features/$MODEL_SLUG/$DATASET_SLUG/trajectory_v2/test.npz"
    "outputs/features/$MODEL_SLUG/$DATASET_SLUG/deepseek/test.npz"
    "$FEATURE_ROOT/compact/test.npz"
    "$FEATURE_ROOT/trajectory_v2/test.npz"
    "$FEATURE_ROOT/deepseek/test.npz"
  )
  local candidate
  for candidate in "${candidates[@]}"; do
    if [[ -f "$candidate" ]]; then
      source_file="$candidate"
      break
    fi
  done
  if [[ -z "$source_file" ]]; then
    return 1
  fi
  mkdir -p "$PRIMARY_SELECTED_ROOT/$PRIMARY_METHOD"
  python -m qallmscan select-features \
    --features "$source_file" \
    --selection "configs/feature_training/${PRIMARY_METHOD}.json" \
    --out "$out_file"
}

primary_checkpoint="$PRIMARY_CHECKPOINT_ROOT/$PRIMARY_METHOD/horizon_logreg_standardized.pt"
primary_test="$PRIMARY_SELECTED_ROOT/$PRIMARY_METHOD/test.npz"
ensure_primary_selected_test || true
if [[ -f "$primary_checkpoint" && -f "$primary_test" ]]; then
  for baseline in online_hidden_only online_hidden_plus_scalar; do
    run_bootstrap_compare \
      "$CHECKPOINT_ROOT/$baseline/horizon_logreg_standardized.pt" \
      "$primary_checkpoint" \
      "$primary_test" \
      "$WORK_ROOT/selected/$baseline/test.npz" \
      "$primary_test" \
      "$ANALYSIS_ROOT/bootstrap_${baseline}_vs_${PRIMARY_METHOD}.json"
  done
  run_bootstrap_compare \
    "$primary_checkpoint" \
    "$CHECKPOINT_ROOT/online_hidden_plus_odd_hew/horizon_logreg_standardized.pt" \
    "$WORK_ROOT/selected/online_hidden_plus_odd_hew/test.npz" \
    "$primary_test" \
    "$WORK_ROOT/selected/online_hidden_plus_odd_hew/test.npz" \
    "$ANALYSIS_ROOT/bootstrap_${PRIMARY_METHOD}_vs_online_hidden_plus_odd_hew.json"
else
  echo "Skipping hidden bootstrap against primary; missing $primary_checkpoint or $primary_test" >&2
fi

run_bootstrap_compare \
  "$CHECKPOINT_ROOT/online_hidden_plus_scalar/horizon_logreg_standardized.pt" \
  "$CHECKPOINT_ROOT/online_hidden_plus_odd_hew/horizon_logreg_standardized.pt" \
  "$WORK_ROOT/selected/online_hidden_plus_odd_hew/test.npz" \
  "$WORK_ROOT/selected/online_hidden_plus_scalar/test.npz" \
  "$WORK_ROOT/selected/online_hidden_plus_odd_hew/test.npz" \
  "$ANALYSIS_ROOT/bootstrap_online_hidden_plus_scalar_vs_online_hidden_plus_odd_hew.json"

if [[ "$CLEAN_WORK_SPLIT" == "1" ]]; then
  rm -f "$WORK_ROOT/train.npz" "$WORK_ROOT/dev.npz"
fi

python -m qallmscan.online_result_table \
  --results-root "$RESULT_ROOT" \
  --out-json "$ANALYSIS_ROOT/summary.json" \
  --out-csv "$ANALYSIS_ROOT/summary.csv"

echo "MIND-style hidden-summary baselines complete: $RESULT_ROOT"
