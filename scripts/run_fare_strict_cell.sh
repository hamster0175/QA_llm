#!/usr/bin/env bash
set -euo pipefail

# Offline strict FARE experiment for one judged model/dataset cell.
# No text generation and no API judging occur in this script.
MODEL_SLUG=${MODEL_SLUG:?Set MODEL_SLUG}
DATASET_SLUG=${DATASET_SLUG:?Set DATASET_SLUG}
DEVICE=${DEVICE:-cuda}
NUM_BOOTSTRAP=${NUM_BOOTSTRAP:-2000}
KEEP_DERIVED=${KEEP_DERIVED:-0}
DISK_SAFE=${DISK_SAFE:-0}
DETECTOR_CONFIG=${DETECTOR_CONFIG:-configs/detector_token_checkpoint_logreg_standardized.yaml}
SOURCE_ROOT=${SOURCE_ROOT:-outputs/features/$MODEL_SLUG/$DATASET_SLUG}
GENERATION_ROOT=${GENERATION_ROOT:-outputs/generations/$MODEL_SLUG/$DATASET_SLUG}
WORK_ROOT=${WORK_ROOT:-outputs/features/$MODEL_SLUG/${DATASET_SLUG}_fare_strict}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-outputs/checkpoints/$MODEL_SLUG/${DATASET_SLUG}_fare_strict}
RESULT_ROOT=${RESULT_ROOT:-outputs/results/$MODEL_SLUG/${DATASET_SLUG}_fare_strict}
ANALYSIS_ROOT=${ANALYSIS_ROOT:-outputs/analysis/$MODEL_SLUG/${DATASET_SLUG}_fare_strict}
CHECKPOINTS=(1 2 4 8 16)
WEIGHTS=(4 3 2 1 1 1)
HORIZONS=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0)

for required in "$SOURCE_ROOT/deepseek/train.npz" "$SOURCE_ROOT/deepseek/test.npz" "$GENERATION_ROOT/train_deepseek.jsonl" "$GENERATION_ROOT/test_deepseek.jsonl"; do
  [[ -f "$required" ]] || { echo "Missing strict input: $required" >&2; exit 2; }
done
mkdir -p "$WORK_ROOT"/{effective,compact,trajectory,prompt_frozen,trajectory_shuffled,split,selected} "$CHECKPOINT_ROOT" "$RESULT_ROOT" "$ANALYSIS_ROOT"
splits=(train test)
if [[ -f "$SOURCE_ROOT/deepseek/dev.npz" && -f "$GENERATION_ROOT/dev_deepseek.jsonl" ]]; then splits=(train dev test); fi
for split in "${splits[@]}"; do
  effective="$WORK_ROOT/effective/$split.npz"; compact="$WORK_ROOT/compact/$split.npz"; trajectory="$WORK_ROOT/trajectory/$split.npz"; frozen="$WORK_ROOT/prompt_frozen/$split.npz"
  [[ -f "$effective" ]] || python -m qallmscan online-feature-transforms effective-time --features "$SOURCE_ROOT/deepseek/$split.npz" --generations "$GENERATION_ROOT/${split}_deepseek.jsonl" --out "$effective" --require-all
  if [[ "$DISK_SAFE" == 1 ]]; then
    [[ -f "$compact" ]] || python -m qallmscan online-feature-transforms compact-diagnostics --features "$effective" --out "$compact"
    rm -f "$effective"
    base="$compact"
  else
    base="$effective"
  fi
  [[ -f "$trajectory" ]] || python -m qallmscan online-feature-transforms trajectory --features "$base" --out "$trajectory" --recent-window 3 --time-axis step --early-token-checkpoints "${CHECKPOINTS[@]}"
  [[ -f "$frozen" ]] || python -m qallmscan online-feature-transforms freeze-prefix --features "$base" --out "$frozen" --source-step 1
done
if [[ ! -f "$WORK_ROOT/trajectory/dev.npz" ]]; then
  python -m qallmscan online-feature-transforms split --features "$WORK_ROOT/trajectory/train.npz" --train-out "$WORK_ROOT/split/train.npz" --dev-out "$WORK_ROOT/split/dev.npz" --dev-fraction 0.2 --seed 42 --group-by question
  python -m qallmscan online-feature-transforms split --features "$WORK_ROOT/prompt_frozen/train.npz" --train-out "$WORK_ROOT/split/prompt_train.npz" --dev-out "$WORK_ROOT/split/prompt_dev.npz" --dev-fraction 0.2 --seed 42 --group-by question
  traj_train="$WORK_ROOT/split/train.npz"; traj_dev="$WORK_ROOT/split/dev.npz"; prompt_train="$WORK_ROOT/split/prompt_train.npz"; prompt_dev="$WORK_ROOT/split/prompt_dev.npz"
else
  traj_train="$WORK_ROOT/trajectory/train.npz"; traj_dev="$WORK_ROOT/trajectory/dev.npz"; prompt_train="$WORK_ROOT/prompt_frozen/train.npz"; prompt_dev="$WORK_ROOT/prompt_frozen/dev.npz"
fi
traj_test="$WORK_ROOT/trajectory/test.npz"; prompt_test="$WORK_ROOT/prompt_frozen/test.npz"
for split in train dev test; do
  src="$traj_train"; [[ "$split" == dev ]] && src="$traj_dev"; [[ "$split" == test ]] && src="$traj_test"
  shuffled="$WORK_ROOT/trajectory_shuffled/$split.npz"
  [[ -f "$shuffled" ]] || python -m qallmscan online-feature-transforms trajectory --features "$src" --out "$shuffled" --recent-window 3 --time-axis step --early-token-checkpoints "${CHECKPOINTS[@]}" --shuffle-prefix-order --seed 20260722
done

run_method() {
  local method="$1" selection="$2" train="$3" dev="$4" test="$5"
  local selected="$WORK_ROOT/selected/$method" checkpoint="$CHECKPOINT_ROOT/$method/horizon_logreg_standardized.pt" result="$RESULT_ROOT/$method/answer_level.json"
  mkdir -p "$selected" "$(dirname "$checkpoint")" "$(dirname "$result")"
  for item in "train:$train" "dev:$dev" "test:$test"; do
    local split=${item%%:*} source=${item#*:}
    [[ -f "$selected/$split.npz" ]] || python -m qallmscan select-features --features "$source" --selection "$selection" --out "$selected/$split.npz"
  done
  [[ -f "$checkpoint" ]] || python -m qallmscan train-horizon-detector --config "$DETECTOR_CONFIG" --features "$selected/train.npz" --dev "$selected/dev.npz" --out "$checkpoint" --device "$DEVICE" --token-checkpoints "${CHECKPOINTS[@]}" --checkpoint-weights "${WEIGHTS[@]}"
  python -m qallmscan.online_generation_analysis --checkpoint "$checkpoint" --features "$selected/test.npz" --calibration-features "$selected/dev.npz" --out "$result" --device "$DEVICE" --token-checkpoints "${CHECKPOINTS[@]}" --horizons "${HORIZONS[@]}"
}
run_method fare_prompt_scalar configs/feature_training/fare_prompt_scalar.json "$prompt_train" "$prompt_dev" "$prompt_test"
run_method fare_prompt_probe configs/feature_training/fare_prompt_probe.json "$prompt_train" "$prompt_dev" "$prompt_test"
run_method fare_current configs/feature_training/fare_current.json "$traj_train" "$traj_dev" "$traj_test"
run_method fare_dynamics_only_matched configs/feature_training/fare_dynamics_only_matched.json "$traj_train" "$traj_dev" "$traj_test"
run_method fare_dynamics_matched configs/feature_training/fare_dynamics_matched.json "$traj_train" "$traj_dev" "$traj_test"
run_method fare_probe_matched configs/feature_training/fare_probe_matched.json "$traj_train" "$traj_dev" "$traj_test"
run_method fare_dynamics_time_shuffled configs/feature_training/fare_dynamics_matched.json "$WORK_ROOT/trajectory_shuffled/train.npz" "$WORK_ROOT/trajectory_shuffled/dev.npz" "$WORK_ROOT/trajectory_shuffled/test.npz"

python -m qallmscan.online_external_baselines --features "$WORK_ROOT/selected/fare_current/test.npz" --calibration-features "$WORK_ROOT/selected/fare_current/dev.npz" --generations "$GENERATION_ROOT/test_deepseek.jsonl" --out "$ANALYSIS_ROOT/low_confidence_triggers.json" --out-csv "$ANALYSIS_ROOT/low_confidence_triggers.csv" --token-checkpoints "${CHECKPOINTS[@]}" --horizons "${HORIZONS[@]}"
python -m qallmscan.analysis.fare_score_export --checkpoint "$CHECKPOINT_ROOT/fare_current/horizon_logreg_standardized.pt" --features "$WORK_ROOT/selected/fare_current/test.npz" --out "$ANALYSIS_ROOT/fare_current_scores.jsonl" --device "$DEVICE"
python -m qallmscan.analysis.fare_action_table --checkpoint "$CHECKPOINT_ROOT/fare_current/horizon_logreg_standardized.pt" --features "$WORK_ROOT/selected/fare_current/test.npz" --calibration-features "$WORK_ROOT/selected/fare_current/dev.npz" --out-json "$ANALYSIS_ROOT/fare_current_action_table.json" --out-csv "$ANALYSIS_ROOT/fare_current_action_table.csv" --token-checkpoints "${CHECKPOINTS[@]}" --target-fpr 0.10 --device "$DEVICE"
python -m qallmscan.analysis.fare_trigger_bootstrap --checkpoint "$CHECKPOINT_ROOT/fare_current/horizon_logreg_standardized.pt" --features "$WORK_ROOT/selected/fare_current/test.npz" --out "$ANALYSIS_ROOT/fare_current_vs_triggers_bootstrap.json" --device "$DEVICE" --token-checkpoints "${CHECKPOINTS[@]}" --num-resamples "$NUM_BOOTSTRAP"
for method in fare_prompt_scalar fare_prompt_probe fare_dynamics_only_matched fare_dynamics_matched fare_probe_matched fare_dynamics_time_shuffled; do
  python -m qallmscan.online_bootstrap_compare --baseline-checkpoint "$CHECKPOINT_ROOT/fare_current/horizon_logreg_standardized.pt" --candidate-checkpoint "$CHECKPOINT_ROOT/$method/horizon_logreg_standardized.pt" --features "$WORK_ROOT/selected/$method/test.npz" --baseline-features "$WORK_ROOT/selected/fare_current/test.npz" --candidate-features "$WORK_ROOT/selected/$method/test.npz" --out "$ANALYSIS_ROOT/bootstrap_${method}_vs_fare_current.json" --device "$DEVICE" --num-resamples "$NUM_BOOTSTRAP" --resample-group question --token-checkpoints "${CHECKPOINTS[@]}" --aggregators top3_mean --skip-fraction-metrics
done
python -m qallmscan.online_interpretability --result "$RESULT_ROOT/fare_current/answer_level.json" --features "$WORK_ROOT/selected/fare_current/test.npz" --checkpoint "$CHECKPOINT_ROOT/fare_current/horizon_logreg_standardized.pt" --generations "$GENERATION_ROOT/test_deepseek.jsonl" --out-dir "$ANALYSIS_ROOT/interpretability_fare_current" --device "$DEVICE" --curve-bins 16 --token-checkpoints "${CHECKPOINTS[@]}"
python -m qallmscan.online_result_table --results-root "$RESULT_ROOT" --out-json "$ANALYSIS_ROOT/summary.json" --out-csv "$ANALYSIS_ROOT/summary.csv"
if [[ "$KEEP_DERIVED" == 0 ]]; then rm -rf "$WORK_ROOT/effective" "$WORK_ROOT/compact" "$WORK_ROOT/trajectory" "$WORK_ROOT/prompt_frozen" "$WORK_ROOT/trajectory_shuffled" "$WORK_ROOT/split" "$WORK_ROOT/selected"; fi
echo "FARE strict cell complete: $MODEL_SLUG / $DATASET_SLUG"
