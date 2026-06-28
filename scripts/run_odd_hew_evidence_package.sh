#!/usr/bin/env bash
set -euo pipefail

DEVICE=${DEVICE:-cuda}
DETECTOR_CONFIG=${DETECTOR_CONFIG:-configs/detector_horizon_logreg_standardized.yaml}
NUM_BOOTSTRAP=${NUM_BOOTSTRAP:-2000}
SEED=${SEED:-42}

SCI_DATASET=${SCI_DATASET:-sciq_online}
SCI_FEATURE_ROOT=${SCI_FEATURE_ROOT:-outputs/features/llama-2-7b-hf/$SCI_DATASET}
SCI_SELECTED_ROOT=${SCI_SELECTED_ROOT:-$SCI_FEATURE_ROOT/selected_standardized_baselines}
SCI_CHECKPOINT_ROOT=${SCI_CHECKPOINT_ROOT:-outputs/checkpoints/llama-2-7b-hf/sciq_online_standardized_baselines}
SCI_RESULT_ROOT=${SCI_RESULT_ROOT:-outputs/results/llama-2-7b-hf/sciq_online_standardized_baselines}
SCI_ANALYSIS_ROOT=${SCI_ANALYSIS_ROOT:-outputs/analysis/sciq_online_standardized_baselines}
SCI_GENERATION_TEST=${SCI_GENERATION_TEST:-outputs/generations/sciq_online/test_deepseek.jsonl}
PRIMARY_METHOD=${PRIMARY_METHOD:-online_scalar_trajectory_v2}

mkdir -p "$SCI_SELECTED_ROOT" "$SCI_CHECKPOINT_ROOT" "$SCI_RESULT_ROOT" "$SCI_ANALYSIS_ROOT"

ablation_methods=(
  online_scalar_trajectory_v2_no_traj_nll
  online_scalar_trajectory_v2_no_traj_entropy
  online_scalar_trajectory_v2_no_traj_margin
  online_scalar_trajectory_v2_no_length
)

for method in "${ablation_methods[@]}"; do
  echo "[ODD-HEW] Preparing SciQ ablation: $method"
  mkdir -p "$SCI_SELECTED_ROOT/$method" "$SCI_CHECKPOINT_ROOT/$method" "$SCI_RESULT_ROOT/$method"
  for split in train dev test; do
    out_file="$SCI_SELECTED_ROOT/$method/${split}.npz"
    if [[ ! -f "$out_file" ]]; then
      python -m qallmscan select-features \
        --features "$SCI_FEATURE_ROOT/compact/${split}.npz" \
        --selection "configs/feature_training/${method}.json" \
        --out "$out_file"
    fi
  done

  checkpoint="$SCI_CHECKPOINT_ROOT/$method/horizon_logreg_standardized.pt"
  if [[ ! -f "$checkpoint" ]]; then
    python -m qallmscan train-horizon-detector \
      --config "$DETECTOR_CONFIG" \
      --features "$SCI_SELECTED_ROOT/$method/train.npz" \
      --dev "$SCI_SELECTED_ROOT/$method/dev.npz" \
      --out "$checkpoint" \
      --device "$DEVICE"
  fi

  python -m qallmscan.online_generation_analysis \
    --checkpoint "$checkpoint" \
    --features "$SCI_SELECTED_ROOT/$method/test.npz" \
    --calibration-features "$SCI_SELECTED_ROOT/$method/dev.npz" \
    --out "$SCI_RESULT_ROOT/$method/answer_level.json" \
    --device "$DEVICE"

  python -m qallmscan.online_bootstrap_compare \
    --baseline-checkpoint "$checkpoint" \
    --candidate-checkpoint "$SCI_CHECKPOINT_ROOT/$PRIMARY_METHOD/horizon_logreg_standardized.pt" \
    --features "$SCI_SELECTED_ROOT/$PRIMARY_METHOD/test.npz" \
    --baseline-features "$SCI_SELECTED_ROOT/$method/test.npz" \
    --candidate-features "$SCI_SELECTED_ROOT/$PRIMARY_METHOD/test.npz" \
    --out "$SCI_ANALYSIS_ROOT/bootstrap_${method}_vs_${PRIMARY_METHOD}.json" \
    --device "$DEVICE" \
    --resample-group question \
    --num-resamples "$NUM_BOOTSTRAP"
done

echo "[ODD-HEW] Exporting SciQ interpretability and feature importance"
python -m qallmscan.online_interpretability \
  --result "$SCI_RESULT_ROOT/$PRIMARY_METHOD/answer_level.json" \
  --out-dir "outputs/analysis/interpretability/sciq_online/$PRIMARY_METHOD" \
  --generations "$SCI_GENERATION_TEST" \
  --device "$DEVICE"

python -m qallmscan.online_feature_importance \
  --checkpoint "$SCI_CHECKPOINT_ROOT/$PRIMARY_METHOD/horizon_logreg_standardized.pt" \
  --out-dir "outputs/analysis/feature_importance/sciq_online/$PRIMARY_METHOD"

HAL_FEATURE_ROOT=${HAL_FEATURE_ROOT:-outputs/features/llama-2-7b-hf/halueval_qa_online}
HAL_SELECTED_ROOT=${HAL_SELECTED_ROOT:-$HAL_FEATURE_ROOT/selected_standardized_baselines}
HAL_CHECKPOINT=${HAL_CHECKPOINT:-outputs/checkpoints/llama-2-7b-hf/halueval_qa_online_standardized_baselines/$PRIMARY_METHOD/horizon_logreg_standardized.pt}
HAL_RESULT=${HAL_RESULT:-outputs/results/llama-2-7b-hf/halueval_qa_online_standardized_baselines/$PRIMARY_METHOD/answer_level.json}
HAL_GENERATION_TEST=${HAL_GENERATION_TEST:-outputs/generations/halueval_qa_online/test_deepseek.jsonl}

if [[ -f "$HAL_CHECKPOINT" && -f "$HAL_RESULT" && -f "$HAL_FEATURE_ROOT/trajectory_v2/test.npz" ]]; then
  echo "[ODD-HEW] Exporting available HaluEval interpretability artifacts"
  mkdir -p "$HAL_SELECTED_ROOT/$PRIMARY_METHOD"
  if [[ ! -f "$HAL_SELECTED_ROOT/$PRIMARY_METHOD/test.npz" ]]; then
    python -m qallmscan select-features \
      --features "$HAL_FEATURE_ROOT/trajectory_v2/test.npz" \
      --selection "configs/feature_training/${PRIMARY_METHOD}.json" \
      --out "$HAL_SELECTED_ROOT/$PRIMARY_METHOD/test.npz"
  fi
  generation_args=()
  if [[ -f "$HAL_GENERATION_TEST" ]]; then
    generation_args=(--generations "$HAL_GENERATION_TEST")
  fi
  python -m qallmscan.online_interpretability \
    --result "$HAL_RESULT" \
    --features "$HAL_SELECTED_ROOT/$PRIMARY_METHOD/test.npz" \
    --checkpoint "$HAL_CHECKPOINT" \
    --out-dir "outputs/analysis/interpretability/halueval_qa_online/$PRIMARY_METHOD" \
    "${generation_args[@]}" \
    --device "$DEVICE"

  python -m qallmscan.online_feature_importance \
    --checkpoint "$HAL_CHECKPOINT" \
    --out-dir "outputs/analysis/feature_importance/halueval_qa_online/$PRIMARY_METHOD"
else
  echo "[ODD-HEW] HaluEval train/dev selected features are not available; skipped HaluEval ablation and exported no HaluEval interpretability."
fi

python -m qallmscan.online_result_table \
  --results-root "$SCI_RESULT_ROOT" \
  --out-json "$SCI_ANALYSIS_ROOT/summary_with_ablation.json" \
  --out-csv "$SCI_ANALYSIS_ROOT/summary_with_ablation.csv"

echo "ODD-HEW evidence package complete."
