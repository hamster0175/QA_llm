#!/usr/bin/env bash
set -euo pipefail

DEVICE=${DEVICE:-cpu}
NUM_BOOTSTRAP=${NUM_BOOTSTRAP:-2000}
FORCE=${FORCE:-0}
MODELS=${MODELS:-"qwen2-7b-instruct mistral-7b-instruct-v0.3"}
DATASETS=${DATASETS:-"halueval_qa_online triviaqa_online"}
TOKEN_CHECKPOINTS=(1 2 4 8 16)

comparisons=(
  "online_uncertainty_only:online_hidden_plus_odd_hew_no_length:probe_vs_current_uncertainty"
  "online_scalar_no_length:online_hidden_plus_odd_hew_no_length:probe_vs_current_state"
  "online_trajectory_v2_only:online_hidden_plus_odd_hew_no_length:probe_vs_trajectory_only"
  "online_uncertainty_only:online_scalar_trajectory_v2_no_length:lite_vs_current_uncertainty"
  "online_trajectory_v2_only:online_scalar_trajectory_v2_no_length:lite_vs_trajectory_only"
  "online_hidden_plus_odd_hew_no_length:online_hidden_plus_trajectory_no_length:hidden_trajectory_vs_probe"
  "online_trajectory_v2_only:online_hidden_plus_trajectory_no_length:hidden_trajectory_vs_trajectory_only"
)

for model in $MODELS; do
  for dataset in $DATASETS; do
    feature_root="outputs/features/$model/${dataset}_effective_v3/selected"
    checkpoint_root="outputs/checkpoints/$model/${dataset}_effective_v3"
    analysis_root="outputs/analysis/$model/${dataset}_effective_v3"
    mkdir -p "$analysis_root"
    for spec in "${comparisons[@]}"; do
      baseline=${spec%%:*}
      remainder=${spec#*:}
      candidate=${remainder%%:*}
      name=${remainder#*:}
      baseline_checkpoint="$checkpoint_root/$baseline/horizon_logreg_standardized.pt"
      candidate_checkpoint="$checkpoint_root/$candidate/horizon_logreg_standardized.pt"
      baseline_features="$feature_root/$baseline/test.npz"
      candidate_features="$feature_root/$candidate/test.npz"
      output_path="$analysis_root/bootstrap_${name}_fixed_token.json"
      if [[ "$FORCE" != "1" && -f "$output_path" ]]; then
        if python -c 'import json,sys; d=json.load(open(sys.argv[1])); a=d.get("answer_level", {}); raise SystemExit(0 if all(k in a for k in ("last", "mean", "top3_mean")) else 1)' "$output_path"; then
          echo "Skipping completed bootstrap comparison: $output_path"
          continue
        fi
      fi
      for required in "$baseline_checkpoint" "$candidate_checkpoint" "$baseline_features" "$candidate_features"; do
        if [[ ! -f "$required" ]]; then
          echo "Missing strict ablation bootstrap input: $required" >&2
          exit 2
        fi
      done
      python -m qallmscan.online_bootstrap_compare \
        --baseline-checkpoint "$baseline_checkpoint" \
        --candidate-checkpoint "$candidate_checkpoint" \
        --features "$candidate_features" \
        --baseline-features "$baseline_features" \
        --candidate-features "$candidate_features" \
        --out "$output_path" \
        --device "$DEVICE" --num-resamples "$NUM_BOOTSTRAP" \
        --resample-group question --token-checkpoints "${TOKEN_CHECKPOINTS[@]}" \
        --aggregators last mean top3_mean --skip-fraction-metrics
    done
  done
done
