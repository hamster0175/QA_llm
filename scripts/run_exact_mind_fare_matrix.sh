#!/usr/bin/env bash
set -euo pipefail

# Exact MIND adaptation for the same generated answers used by strict FARE.
# MIND remains trained on its original Wikipedia pseudo pairs; only evaluation
# targets the final DeepSeek-labelled QA outcome at fixed visible-token points.
DEVICE=${DEVICE:-cuda}
PYTHON=${PYTHON:-/root/miniconda3/envs/scanenv/bin/python}
HF_HOME=${HF_HOME:-/root/autodl-tmp/cache}
MIND_SOURCE=${MIND_SOURCE:-data/mind_official/source}
MIND_COMMIT=${MIND_COMMIT:-3573342d20db0feb6658a26347337ea8a4217526}
MODELS=${MODELS:-"llama-2-7b-hf qwen2-7b-instruct mistral-7b-instruct-v0.3"}
DATASETS=${DATASETS:-"halueval_qa_online triviaqa_online sciq_online truthfulqa_online_basic"}
PSEUDO_TRAIN_PAIRS=${PSEUDO_TRAIN_PAIRS:-2658}
PSEUDO_VALID_PAIRS=${PSEUDO_VALID_PAIRS:-475}
PSEUDO_TEST_PAIRS=${PSEUDO_TEST_PAIRS:-475}
MIN_PAIR_FRACTION_PERCENT=${MIN_PAIR_FRACTION_PERCENT:-90}
BATCH_SIZE=${BATCH_SIZE:-2}
SEEDS=${SEEDS:-"13 42 100 2026 3407"}

export HF_HOME
[[ -x "$PYTHON" ]] || { echo "Python executable not found: $PYTHON" >&2; exit 2; }
[[ -d "$MIND_SOURCE/.git" ]] || { echo "Exact MIND source is missing: $MIND_SOURCE" >&2; exit 2; }
git -C "$MIND_SOURCE" cat-file -e "$MIND_COMMIT^{commit}" 2>/dev/null
git -C "$MIND_SOURCE" checkout --detach "$MIND_COMMIT"

model_settings() {
  case "$1" in
    llama-2-7b-hf) printf '%s|%s|%s\n' "configs/llama2_7b_local_snapshot.yaml" "float16" "qa" ;;
    qwen2-7b-instruct) printf '%s|%s|%s\n' "configs/qwen2_7b_instruct.yaml" "bfloat16" "chat" ;;
    mistral-7b-instruct-v0.3) printf '%s|%s|%s\n' "configs/mistral_7b_instruct_v0_3.yaml" "float16" "chat" ;;
    *) echo "Unsupported Exact MIND model: $1" >&2; return 2 ;;
  esac
}

generation_root() {
  local model="$1" dataset="$2"
  if [[ "$model" == "llama-2-7b-hf" && "$dataset" != "truthfulqa_online_basic" ]]; then
    printf '%s\n' "outputs/generations/$dataset"
  else
    printf '%s\n' "outputs/generations/$model/$dataset"
  fi
}

feature_root() {
  local model="$1" dataset="$2"
  if [[ "$model" == "llama-2-7b-hf" && "$dataset" =~ ^(halueval_qa_online|triviaqa_online|truthfulqa_online_basic)$ ]]; then
    printf '%s\n' "outputs/features/$model/${dataset}_fare_replay"
  else
    printf '%s\n' "outputs/features/$model/$dataset"
  fi
}

calibration_split() {
  local dataset="$1"
  if [[ "$dataset" == "triviaqa_online" || "$dataset" == "sciq_online" ]]; then
    printf '%s\n' dev
  else
    printf '%s\n' train
  fi
}

calibration_limit() {
  case "$1" in
    halueval_qa_online) printf '%s\n' 1600 ;;
    truthfulqa_online_basic) printf '%s\n' 131 ;;
    *) printf '%s\n' "" ;;
  esac
}

for model in $MODELS; do
  IFS='|' read -r model_config dtype prompt_style <<< "$(model_settings "$model")"
  root="outputs/baselines/exact_mind_fare/$model"
  mkdir -p "$root/pairs" "$root/features" "$root/checkpoints" "$root/scores" "$root/results"

  for split_spec in "train:$PSEUDO_TRAIN_PAIRS" "valid:$PSEUDO_VALID_PAIRS" "test:$PSEUDO_TEST_PAIRS"; do
    split=${split_spec%%:*}; target=${split_spec#*:}; minimum_pairs=$((target * MIN_PAIR_FRACTION_PERCENT / 100))
    pairs="$root/pairs/$split.jsonl"; features="$root/features/$split.npz"
    if [[ ! -f "$pairs" || $(wc -l < "$pairs") -lt $minimum_pairs ]]; then
      "$PYTHON" -m qallmscan.mind_pseudo_data --config "$model_config" --wiki "$MIND_SOURCE/auto-labeled/wiki/wiki_${split}.json" --out "$pairs" --device "$DEVICE" --dtype "$dtype" --prompt-style "$prompt_style" --target-pairs "$target" --resume
    fi
    [[ -f "$features" ]] || "$PYTHON" -m qallmscan.mind_baseline extract-pseudo-features --config "$model_config" --pairs "$pairs" --out "$features" --device "$DEVICE" --dtype "$dtype" --batch-size "$BATCH_SIZE"
  done

  for seed in $SEEDS; do
    checkpoint="$root/checkpoints/seed_${seed}.pt"
    [[ -f "$checkpoint" ]] || "$PYTHON" -m qallmscan.mind_baseline train --train "$root/features/train.npz" --train-extra "$root/features/valid.npz" --valid "$root/features/test.npz" --out "$checkpoint" --device "$DEVICE" --seed "$seed"
  done
  primary_checkpoint="$root/checkpoints/seed_42.pt"
  additional_checkpoints=()
  for seed in $SEEDS; do [[ "$seed" == 42 ]] || additional_checkpoints+=("$root/checkpoints/seed_${seed}.pt"); done

  for dataset in $DATASETS; do
    gen_root=$(generation_root "$model" "$dataset")
    feat_root=$(feature_root "$model" "$dataset")
    calibration=$(calibration_split "$dataset")
    limit=$(calibration_limit "$dataset")
    calibration_scores="$root/scores/${dataset}_calibration.jsonl"
    if [[ ! -f "$calibration_scores" ]]; then
      args=(--config "$model_config" --checkpoint "$primary_checkpoint" --additional-checkpoints "${additional_checkpoints[@]}" --generations "$gen_root/${calibration}_deepseek.jsonl" --out "$calibration_scores" --online-features "$feat_root/deepseek/${calibration}.npz" --device "$DEVICE" --dtype "$dtype" --batch-size "$BATCH_SIZE" --prompt-style "$prompt_style")
      [[ -z "$limit" ]] || args+=(--limit "$limit")
      "$PYTHON" -m qallmscan.mind_baseline score-qa "${args[@]}"
    fi
    scores="$root/scores/${dataset}_test.jsonl"; result="$root/results/${dataset}_test.json"
    if [[ ! -f "$scores" ]]; then
      "$PYTHON" -m qallmscan.mind_baseline score-qa --config "$model_config" --checkpoint "$primary_checkpoint" --additional-checkpoints "${additional_checkpoints[@]}" --generations "$gen_root/test_deepseek.jsonl" --out "$scores" --online-features "$feat_root/deepseek/test.npz" --device "$DEVICE" --dtype "$dtype" --batch-size "$BATCH_SIZE" --prompt-style "$prompt_style"
    fi
    "$PYTHON" -m qallmscan.mind_baseline analyze --scores "$scores" --calibration-scores "$calibration_scores" --out "$result" --token-checkpoints 1 2 4 8 16 --fixed-fprs 0.05 0.1 0.2
    fare_analysis="outputs/analysis/$model/${dataset}_fare_strict"
    fare_scores="$fare_analysis/fare_current_scores.jsonl"
    if [[ -f "$fare_scores" ]]; then
      "$PYTHON" -m qallmscan.analysis.fare_mind_bootstrap \
        --fare-scores "$fare_scores" --mind-scores "$scores" \
        --out "$fare_analysis/fare_current_vs_exact_mind_bootstrap.json" \
        --token-checkpoints 1 2 4 8 16 --num-resamples 2000
    else
      echo "Missing FARE score ledger for paired Exact-MIND comparison: $fare_scores" >&2
      exit 2
    fi
  done
done

echo "Exact MIND FARE matrix complete."
