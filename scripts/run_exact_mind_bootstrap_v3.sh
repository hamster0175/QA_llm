#!/usr/bin/env bash
set -euo pipefail

MODELS=${MODELS:-"qwen2-7b-instruct mistral-7b-instruct-v0.3"}
DATASETS=${DATASETS:-"halueval_qa_online triviaqa_online"}
DEVICE=${DEVICE:-cpu}
NUM_BOOTSTRAP=${NUM_BOOTSTRAP:-2000}
FORCE=${FORCE:-0}

for model in $MODELS; do
  for dataset in $DATASETS; do
    candidate_checkpoint="outputs/checkpoints/$model/${dataset}_effective_v3/online_hidden_plus_odd_hew_no_length/horizon_logreg_standardized.pt"
    candidate_features="outputs/features/$model/${dataset}_effective_v3/selected/online_hidden_plus_odd_hew_no_length/test.npz"
    mind_scores="outputs/baselines/exact_mind/$model/scores/${dataset}_test.jsonl"
    out="outputs/analysis/$model/${dataset}_effective_v3/bootstrap_probe_vs_exact_mind_fixed_token.json"
    for required in "$candidate_checkpoint" "$candidate_features" "$mind_scores"; do
      if [[ ! -f "$required" ]]; then
        echo "Missing exact MIND bootstrap input: $required" >&2
        exit 2
      fi
    done
    if [[ "$FORCE" == "1" || ! -f "$out" ]]; then
      python scripts/bootstrap_exact_mind_v3.py \
        --candidate-checkpoint "$candidate_checkpoint" \
        --candidate-features "$candidate_features" \
        --mind-scores "$mind_scores" --out "$out" \
        --device "$DEVICE" --num-resamples "$NUM_BOOTSTRAP"
    fi
  done
done
