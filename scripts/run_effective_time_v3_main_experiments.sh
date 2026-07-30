#!/usr/bin/env bash
set -euo pipefail

DEVICE=${DEVICE:-cuda}
KEEP_DERIVED=${KEEP_DERIVED:-0}
NUM_BOOTSTRAP=${NUM_BOOTSTRAP:-2000}
MODELS=${MODELS:-"qwen2-7b-instruct mistral-7b-instruct-v0.3"}
DATASETS=${DATASETS:-"halueval_qa_online triviaqa_online"}
DETECTOR_CONFIG=${DETECTOR_CONFIG:-configs/detector_token_checkpoint_logreg_standardized.yaml}
TOKEN_CHECKPOINTS=(1 2 4 8 16)
CHECKPOINT_WEIGHTS=(4 3 2 1 1 1)
FRACTION_HORIZONS=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0)
METHODS=(online_scalar_trajectory_v2_no_length online_hidden_plus_odd_hew_no_length)

for model in $MODELS; do
  for dataset in $DATASETS; do
    source_root="outputs/features/$model/$dataset"
    generation_root="outputs/generations/$model/$dataset"
    work_root="outputs/features/$model/${dataset}_effective_v3"
    checkpoint_root="outputs/checkpoints/$model/${dataset}_effective_v3"
    result_root="outputs/results/$model/${dataset}_effective_v3"
    analysis_root="outputs/analysis/$model/${dataset}_effective_v3"
    mkdir -p "$work_root/effective" "$work_root/trajectory" "$work_root/split" \
      "$work_root/selected" "$checkpoint_root" "$result_root" "$analysis_root"

    splits=(train test)
    if [[ -f "$source_root/deepseek/dev.npz" && -f "$generation_root/dev_deepseek.jsonl" ]]; then
      splits=(train dev test)
    fi
    for split in "${splits[@]}"; do
      effective="$work_root/effective/$split.npz"
      trajectory="$work_root/trajectory/$split.npz"
      if [[ ! -f "$effective" ]]; then
        python -m qallmscan online-feature-transforms effective-time \
          --features "$source_root/deepseek/$split.npz" \
          --generations "$generation_root/${split}_deepseek.jsonl" \
          --out "$effective" --require-all
      fi
      if [[ ! -f "$trajectory" ]]; then
        python -m qallmscan online-feature-transforms trajectory \
          --features "$effective" --out "$trajectory" --recent-window 3 \
          --time-axis step --early-token-checkpoints "${TOKEN_CHECKPOINTS[@]}"
      fi
    done

    if [[ ! -f "$work_root/trajectory/dev.npz" ]]; then
      python -m qallmscan online-feature-transforms split \
        --features "$work_root/trajectory/train.npz" \
        --train-out "$work_root/split/train.npz" \
        --dev-out "$work_root/split/dev.npz" \
        --dev-fraction 0.2 --seed 42 --group-by question
      train_source="$work_root/split/train.npz"
      dev_source="$work_root/split/dev.npz"
    else
      train_source="$work_root/trajectory/train.npz"
      dev_source="$work_root/trajectory/dev.npz"
    fi
    test_source="$work_root/trajectory/test.npz"

    for method in "${METHODS[@]}"; do
      selected="$work_root/selected/$method"
      checkpoint="$checkpoint_root/$method/horizon_logreg_standardized.pt"
      result="$result_root/$method/answer_level.json"
      mkdir -p "$selected" "$(dirname "$checkpoint")" "$(dirname "$result")"
      for spec in "train:$train_source" "dev:$dev_source" "test:$test_source"; do
        split=${spec%%:*}
        source=${spec#*:}
        if [[ ! -f "$selected/$split.npz" ]]; then
          python -m qallmscan select-features \
            --features "$source" \
            --selection "configs/feature_training/$method.json" \
            --out "$selected/$split.npz"
        fi
      done
      if [[ ! -f "$checkpoint" ]]; then
        python -m qallmscan train-horizon-detector \
          --config "$DETECTOR_CONFIG" \
          --features "$selected/train.npz" --dev "$selected/dev.npz" \
          --out "$checkpoint" --device "$DEVICE" \
          --token-checkpoints "${TOKEN_CHECKPOINTS[@]}" \
          --checkpoint-weights "${CHECKPOINT_WEIGHTS[@]}"
      fi
      python -m qallmscan.online_generation_analysis \
        --checkpoint "$checkpoint" --features "$selected/test.npz" \
        --calibration-features "$selected/dev.npz" --out "$result" \
        --device "$DEVICE" --token-checkpoints "${TOKEN_CHECKPOINTS[@]}" \
        --horizons "${FRACTION_HORIZONS[@]}"

      interpretability="$analysis_root/interpretability/$method"
      python -m qallmscan.online_interpretability \
        --result "$result" --out-dir "$interpretability" \
        --generations "$generation_root/test_deepseek.jsonl" \
        --device "$DEVICE" --token-checkpoints "${TOKEN_CHECKPOINTS[@]}" \
        --horizons "${FRACTION_HORIZONS[@]}" --case-token-checkpoint 2
      python -m qallmscan.online_feature_importance \
        --checkpoint "$checkpoint" --out-dir "$analysis_root/feature_importance/$method"
    done

    lite_method=online_scalar_trajectory_v2_no_length
    probe_method=online_hidden_plus_odd_hew_no_length
    python -m qallmscan.online_external_baselines \
      --features "$work_root/selected/$lite_method/test.npz" \
      --calibration-features "$work_root/selected/$lite_method/dev.npz" \
      --generations "$generation_root/test_deepseek.jsonl" \
      --out "$analysis_root/strict_low_confidence_triggers.json" \
      --out-csv "$analysis_root/strict_low_confidence_triggers.csv" \
      --token-checkpoints "${TOKEN_CHECKPOINTS[@]}" --horizons "${FRACTION_HORIZONS[@]}"
    for method in "$lite_method" "$probe_method"; do
      python scripts/bootstrap_fixed_token_trigger_v3.py \
        --candidate-checkpoint "$checkpoint_root/$method/horizon_logreg_standardized.pt" \
        --candidate-features "$work_root/selected/$method/test.npz" \
        --trigger-features "$work_root/selected/$lite_method/test.npz" \
        --out "$analysis_root/bootstrap_${method}_vs_high_entropy_fixed_token.json" \
        --device "$DEVICE" --num-resamples "$NUM_BOOTSTRAP" \
        --token-checkpoints "${TOKEN_CHECKPOINTS[@]}"
    done
    python -m qallmscan.online_bootstrap_compare \
      --baseline-checkpoint "$checkpoint_root/$lite_method/horizon_logreg_standardized.pt" \
      --candidate-checkpoint "$checkpoint_root/$probe_method/horizon_logreg_standardized.pt" \
      --features "$work_root/selected/$probe_method/test.npz" \
      --baseline-features "$work_root/selected/$lite_method/test.npz" \
      --candidate-features "$work_root/selected/$probe_method/test.npz" \
      --out "$analysis_root/bootstrap_probe_vs_lite_fixed_token.json" \
      --device "$DEVICE" --num-resamples "$NUM_BOOTSTRAP" \
      --resample-group question --token-checkpoints "${TOKEN_CHECKPOINTS[@]}" \
      --aggregators top3_mean --skip-fraction-metrics

    python -m qallmscan.online_result_table \
      --results-root "$result_root" \
      --out-json "$analysis_root/summary.json" --out-csv "$analysis_root/summary.csv"

    if [[ "$KEEP_DERIVED" == "0" ]]; then
      rm -rf "$work_root/effective" "$work_root/trajectory" "$work_root/split"
    fi
  done
done
