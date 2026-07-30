#!/usr/bin/env bash
set -euo pipefail

DEVICE=${DEVICE:-cuda}
NUM_BOOTSTRAP=${NUM_BOOTSTRAP:-2000}
MODELS=${MODELS:-"qwen2-7b-instruct mistral-7b-instruct-v0.3"}
DATASETS=${DATASETS:-"halueval_qa_online triviaqa_online"}
TOKEN_CHECKPOINTS=(1 2 4 8 16)
FRACTION_HORIZONS=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0)
METHODS=${METHODS:-"online_scalar_trajectory_v2_no_length online_hidden_plus_odd_hew_no_length online_hidden_plus_trajectory_no_length"}
RUN_TRIGGERS=${RUN_TRIGGERS:-1}
RUN_BOOTSTRAP=${RUN_BOOTSTRAP:-1}
REFRESH_RESULTS=${REFRESH_RESULTS:-1}

for model in $MODELS; do
  for dataset in $DATASETS; do
    feature_root="outputs/features/$model/${dataset}_effective_v3/selected"
    checkpoint_root="outputs/checkpoints/$model/${dataset}_effective_v3"
    result_root="outputs/results/$model/${dataset}_effective_v3"
    analysis_root="outputs/analysis/$model/${dataset}_effective_v3"
    generation_root="outputs/generations/$model/$dataset"
    mkdir -p "$result_root" "$analysis_root"

    for method in $METHODS; do
      selected="$feature_root/$method"
      checkpoint="$checkpoint_root/$method/horizon_logreg_standardized.pt"
      result="$result_root/$method/answer_level.json"
      for required in "$selected/test.npz" "$checkpoint"; do
        if [[ ! -f "$required" ]]; then
          echo "Missing v3 evidence input: $required" >&2
          exit 2
        fi
      done

      mkdir -p "$(dirname "$result")"
      if [[ "$REFRESH_RESULTS" == "1" || ! -f "$result" ]]; then
        if [[ ! -f "$selected/dev.npz" ]]; then
          echo "Missing v3 calibration input required to refresh result: $selected/dev.npz" >&2
          exit 2
        fi
        python -m qallmscan.online_generation_analysis \
          --checkpoint "$checkpoint" --features "$selected/test.npz" \
          --calibration-features "$selected/dev.npz" --out "$result" \
          --device "$DEVICE" --token-checkpoints "${TOKEN_CHECKPOINTS[@]}" \
          --horizons "${FRACTION_HORIZONS[@]}"
      fi
      python -m qallmscan.online_interpretability \
        --result "$result" --out-dir "$analysis_root/interpretability/$method" \
        --generations "$generation_root/test_deepseek.jsonl" \
        --device "$DEVICE" --token-checkpoints "${TOKEN_CHECKPOINTS[@]}" \
        --horizons "${FRACTION_HORIZONS[@]}" --case-token-checkpoint 2
      python -m qallmscan.online_feature_importance \
        --checkpoint "$checkpoint" --out-dir "$analysis_root/feature_importance/$method"
    done

    lite=online_scalar_trajectory_v2_no_length
    probe=online_hidden_plus_odd_hew_no_length
    if [[ "$RUN_TRIGGERS" == "1" ]]; then
      python -m qallmscan.online_external_baselines \
        --features "$feature_root/$lite/test.npz" \
        --calibration-features "$feature_root/$lite/dev.npz" \
        --generations "$generation_root/test_deepseek.jsonl" \
        --out "$analysis_root/strict_low_confidence_triggers.json" \
        --out-csv "$analysis_root/strict_low_confidence_triggers.csv" \
        --token-checkpoints "${TOKEN_CHECKPOINTS[@]}" --horizons "${FRACTION_HORIZONS[@]}"
    fi

    if [[ "$RUN_BOOTSTRAP" == "1" ]]; then
      for method in "$lite" "$probe"; do
        python scripts/bootstrap_fixed_token_trigger_v3.py \
          --candidate-checkpoint "$checkpoint_root/$method/horizon_logreg_standardized.pt" \
          --candidate-features "$feature_root/$method/test.npz" \
          --trigger-features "$feature_root/$lite/test.npz" \
          --out "$analysis_root/bootstrap_${method}_vs_high_entropy_fixed_token.json" \
          --device "$DEVICE" --num-resamples "$NUM_BOOTSTRAP" \
          --token-checkpoints "${TOKEN_CHECKPOINTS[@]}"
      done

      python -m qallmscan.online_bootstrap_compare \
        --baseline-checkpoint "$checkpoint_root/$lite/horizon_logreg_standardized.pt" \
        --candidate-checkpoint "$checkpoint_root/$probe/horizon_logreg_standardized.pt" \
        --features "$feature_root/$probe/test.npz" \
        --baseline-features "$feature_root/$lite/test.npz" \
        --candidate-features "$feature_root/$probe/test.npz" \
        --out "$analysis_root/bootstrap_probe_vs_lite_fixed_token.json" \
        --device "$DEVICE" --num-resamples "$NUM_BOOTSTRAP" \
        --resample-group question --token-checkpoints "${TOKEN_CHECKPOINTS[@]}" \
        --aggregators top3_mean --skip-fraction-metrics
    fi

    python -m qallmscan.online_result_table \
      --results-root "$result_root" \
      --out-json "$analysis_root/summary.json" --out-csv "$analysis_root/summary.csv"
  done
done
