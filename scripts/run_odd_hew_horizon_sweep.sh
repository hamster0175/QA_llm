#!/usr/bin/env bash
set -euo pipefail

# Small targeted training sweep for ODD-HEW Lite/Probe.
#
# This script does not generate answers and does not call DeepSeek. It only
# retrains horizon-aware detectors on existing selected online features using
# different early-horizon losses/aggregators.

DEVICE=${DEVICE:-cuda}
SEED=${SEED:-42}
DETECTOR_CONFIG=${DETECTOR_CONFIG:-configs/detector_horizon_logreg_standardized.yaml}
NUM_BOOTSTRAP=${NUM_BOOTSTRAP:-0}
FORCE_TRAIN=${FORCE_TRAIN:-0}
FORCE_ANALYSIS=${FORCE_ANALYSIS:-1}
VARIANTS=${VARIANTS:-default_mean train_top3 early_heavy_top3 early_heavy_max early_heavy_mean alert_rank_w005 alert_rank_w010 alert_rank_w020}

MODEL_SLUG=${MODEL_SLUG:?Set MODEL_SLUG, e.g. llama-2-7b-hf}
DATASET_SLUG=${DATASET_SLUG:?Set DATASET_SLUG, e.g. halueval_qa_online}
METHOD_LABEL=${METHOD_LABEL:?Set METHOD_LABEL, e.g. lite_no_length or probe}
FEATURE_DIR=${FEATURE_DIR:?Set FEATURE_DIR to selected feature directory containing train/dev/test.npz}

SELECTION_CONFIG=${SELECTION_CONFIG:-}
SOURCE_ROOT=${SOURCE_ROOT:-}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-outputs/checkpoints/$MODEL_SLUG/${DATASET_SLUG}_horizon_sweep/$METHOD_LABEL}
RESULT_ROOT=${RESULT_ROOT:-outputs/results/$MODEL_SLUG/${DATASET_SLUG}_horizon_sweep/$METHOD_LABEL}
ANALYSIS_ROOT=${ANALYSIS_ROOT:-outputs/analysis/$MODEL_SLUG/${DATASET_SLUG}_horizon_sweep/$METHOD_LABEL}

mkdir -p "$FEATURE_DIR" "$CHECKPOINT_ROOT" "$RESULT_ROOT" "$ANALYSIS_ROOT"

rebuild_selected_if_needed() {
  local split="$1"
  local out_file="$FEATURE_DIR/${split}.npz"
  if [[ -f "$out_file" ]]; then
    return 0
  fi
  if [[ -z "$SOURCE_ROOT" || -z "$SELECTION_CONFIG" ]]; then
    echo "Missing $out_file and SOURCE_ROOT/SELECTION_CONFIG were not provided." >&2
    exit 1
  fi
  local source_file=""
  local candidate
  for candidate in \
    "$SOURCE_ROOT/compact/${split}.npz" \
    "$SOURCE_ROOT/trajectory_v2/${split}.npz" \
    "$SOURCE_ROOT/deepseek/${split}.npz" \
    "$SOURCE_ROOT/replay_full/trajectory_v2/${split}.npz" \
    "$SOURCE_ROOT/replay_full/compact/${split}.npz"
  do
    if [[ -f "$candidate" ]]; then
      source_file="$candidate"
      break
    fi
  done
  if [[ -z "$source_file" ]]; then
    echo "Could not rebuild $out_file; no source feature found under $SOURCE_ROOT for split=$split." >&2
    exit 1
  fi
  echo "[select] $source_file -> $out_file"
  python -m qallmscan select-features \
    --features "$source_file" \
    --selection "$SELECTION_CONFIG" \
    --out "$out_file"
}

for split in train dev test; do
  rebuild_selected_if_needed "$split"
done

run_variant() {
  local name="$1"
  shift
  local checkpoint="$CHECKPOINT_ROOT/$name/horizon_logreg_standardized.pt"
  local result="$RESULT_ROOT/$name/answer_level.json"
  mkdir -p "$CHECKPOINT_ROOT/$name" "$RESULT_ROOT/$name"

  if [[ ! -f "$checkpoint" || "$FORCE_TRAIN" == "1" ]]; then
    echo "[train] $MODEL_SLUG/$DATASET_SLUG/$METHOD_LABEL/$name"
    python -m qallmscan train-horizon-detector \
      --config "$DETECTOR_CONFIG" \
      --features "$FEATURE_DIR/train.npz" \
      --dev "$FEATURE_DIR/dev.npz" \
      --out "$checkpoint" \
      --device "$DEVICE" \
      "$@"
  else
    echo "[skip] checkpoint exists: $checkpoint"
  fi

  if [[ ! -f "$result" || "$FORCE_ANALYSIS" == "1" ]]; then
    echo "[analyse] $MODEL_SLUG/$DATASET_SLUG/$METHOD_LABEL/$name"
    python -m qallmscan.online_generation_analysis \
      --checkpoint "$checkpoint" \
      --features "$FEATURE_DIR/test.npz" \
      --calibration-features "$FEATURE_DIR/dev.npz" \
      --out "$result" \
      --device "$DEVICE"
  fi
}

declare -a completed_variants=()
for variant in $VARIANTS; do
  case "$variant" in
    default_mean)
      run_variant default_mean
      ;;
    train_top3)
      run_variant train_top3 --aggregator topk_mean --top-k 3
      ;;
    early_heavy_top3)
      run_variant early_heavy_top3 --aggregator topk_mean --top-k 3 --horizon-weights 4 3 2 1
      ;;
    early_heavy_max)
      run_variant early_heavy_max --aggregator max --horizon-weights 4 3 2 1
      ;;
    early_heavy_mean)
      run_variant early_heavy_mean --aggregator mean --horizon-weights 4 3 2 1
      ;;
    alert_rank_w005)
      run_variant alert_rank_w005 --aggregator topk_mean --top-k 3 --horizon-weights 4 3 2 1 --alert-ranking-weight 0.05 --alert-ranking-horizons 0.25 0.5 --alert-aggregator max
      ;;
    alert_rank_w010)
      run_variant alert_rank_w010 --aggregator topk_mean --top-k 3 --horizon-weights 4 3 2 1 --alert-ranking-weight 0.10 --alert-ranking-horizons 0.25 0.5 --alert-aggregator max
      ;;
    alert_rank_w020)
      run_variant alert_rank_w020 --aggregator topk_mean --top-k 3 --horizon-weights 4 3 2 1 --alert-ranking-weight 0.20 --alert-ranking-horizons 0.25 0.5 --alert-aggregator max
      ;;
    *)
      echo "Unknown sweep variant: $variant" >&2
      exit 1
      ;;
  esac
  completed_variants+=("$variant")
done

paper_args=()
for variant in "${completed_variants[@]}"; do
  if [[ -f "$RESULT_ROOT/$variant/answer_level.json" ]]; then
    paper_args+=(--result "$variant=$RESULT_ROOT/$variant/answer_level.json")
  fi
done
python -m qallmscan.online_paper_tables \
  "${paper_args[@]}" \
  --out-json "$ANALYSIS_ROOT/horizon_sweep_summary.json" \
  --out-csv "$ANALYSIS_ROOT/horizon_sweep_summary.csv"

if [[ "$NUM_BOOTSTRAP" != "0" ]]; then
  baseline="$CHECKPOINT_ROOT/default_mean/horizon_logreg_standardized.pt"
  for candidate in "${completed_variants[@]}"; do
    if [[ "$candidate" == "default_mean" ]]; then
      continue
    fi
    python -m qallmscan.online_bootstrap_compare \
      --baseline-checkpoint "$baseline" \
      --candidate-checkpoint "$CHECKPOINT_ROOT/$candidate/horizon_logreg_standardized.pt" \
      --features "$FEATURE_DIR/test.npz" \
      --out "$ANALYSIS_ROOT/bootstrap_default_mean_vs_${candidate}.json" \
      --device "$DEVICE" \
      --resample-group question \
      --num-resamples "$NUM_BOOTSTRAP"
  done
fi

echo "ODD-HEW horizon sweep complete: $ANALYSIS_ROOT/horizon_sweep_summary.csv"
