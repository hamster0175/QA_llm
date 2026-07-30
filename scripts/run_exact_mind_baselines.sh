#!/usr/bin/env bash
set -euo pipefail

DEVICE=${DEVICE:-cuda}
PYTHON=${PYTHON:-/root/miniconda3/envs/scanenv/bin/python}
HF_HOME=${HF_HOME:-/root/autodl-tmp/cache}
MIND_SOURCE=${MIND_SOURCE:-data/mind_official/source}
MIND_COMMIT=${MIND_COMMIT:-3573342d20db0feb6658a26347337ea8a4217526}
MODELS=${MODELS:-"qwen2-7b-instruct mistral-7b-instruct-v0.3"}
DATASETS=${DATASETS:-"halueval_qa_online triviaqa_online"}
PSEUDO_TRAIN_PAIRS=${PSEUDO_TRAIN_PAIRS:-2658}
PSEUDO_VALID_PAIRS=${PSEUDO_VALID_PAIRS:-475}
PSEUDO_TEST_PAIRS=${PSEUDO_TEST_PAIRS:-475}
MIN_PAIR_FRACTION_PERCENT=${MIN_PAIR_FRACTION_PERCENT:-90}
BATCH_SIZE=${BATCH_SIZE:-2}
SEEDS=${SEEDS:-"13 42 100 2026 3407"}

export HF_HOME
if [[ ! -x "$PYTHON" ]]; then
  echo "Python executable not found: $PYTHON" >&2
  exit 2
fi
if [[ ! -d "$MIND_SOURCE/.git" ]]; then
  mkdir -p "$(dirname "$MIND_SOURCE")"
  git clone https://github.com/oneal2000/MIND.git "$MIND_SOURCE"
fi
if ! git -C "$MIND_SOURCE" cat-file -e "$MIND_COMMIT^{commit}" 2>/dev/null; then
  git -C "$MIND_SOURCE" fetch --depth 1 origin "$MIND_COMMIT"
fi
git -C "$MIND_SOURCE" checkout --detach "$MIND_COMMIT"

for model in $MODELS; do
  case "$model" in
    qwen2-7b-instruct)
      model_config=configs/qwen2_7b_instruct.yaml
      dtype=bfloat16
      ;;
    mistral-7b-instruct-v0.3)
      model_config=configs/mistral_7b_instruct_v0_3.yaml
      dtype=float16
      ;;
    *)
      echo "Unsupported exact MIND model: $model" >&2
      exit 2
      ;;
  esac
  root="outputs/baselines/exact_mind/$model"
  mkdir -p "$root/pairs" "$root/features" "$root/checkpoints" "$root/scores" "$root/results"
  for split_spec in "train:$PSEUDO_TRAIN_PAIRS" "valid:$PSEUDO_VALID_PAIRS" "test:$PSEUDO_TEST_PAIRS"; do
    split=${split_spec%%:*}
    target=${split_spec#*:}
    minimum_pairs=$((target * MIN_PAIR_FRACTION_PERCENT / 100))
    pairs="$root/pairs/$split.jsonl"
    features="$root/features/$split.npz"
    if [[ ! -f "$pairs" || $(wc -l < "$pairs") -lt $minimum_pairs ]]; then
      "$PYTHON" -m qallmscan.mind_pseudo_data \
        --config "$model_config" \
        --wiki "$MIND_SOURCE/auto-labeled/wiki/wiki_${split}.json" \
        --out "$pairs" --device "$DEVICE" --dtype "$dtype" \
        --prompt-style chat --target-pairs "$target" --resume
    fi
    if [[ ! -f "$features" ]]; then
      "$PYTHON" -m qallmscan.mind_baseline extract-pseudo-features \
        --config "$model_config" --pairs "$pairs" --out "$features" \
        --device "$DEVICE" --dtype "$dtype" --batch-size "$BATCH_SIZE"
    fi
  done

  for seed in $SEEDS; do
    checkpoint="$root/checkpoints/seed_${seed}.pt"
    if [[ ! -f "$checkpoint" ]]; then
      "$PYTHON" -m qallmscan.mind_baseline train \
        --train "$root/features/train.npz" \
        --train-extra "$root/features/valid.npz" \
        --valid "$root/features/test.npz" \
        --out "$checkpoint" --device "$DEVICE" --seed "$seed"
    fi
  done

  primary_checkpoint="$root/checkpoints/seed_42.pt"
  additional_checkpoints=()
  for seed in $SEEDS; do
    if [[ "$seed" != "42" ]]; then
      additional_checkpoints+=("$root/checkpoints/seed_${seed}.pt")
    fi
  done
  for dataset in $DATASETS; do
    generation_root="outputs/generations/$model/$dataset"
    if [[ "$dataset" == "halueval_qa_online" ]]; then
      calibration_generation="$generation_root/train_deepseek.jsonl"
      calibration_split=train
      calibration_limit=1600
      splits=(test)
    else
      calibration_generation="$generation_root/dev_deepseek.jsonl"
      calibration_split=dev
      calibration_limit=""
      splits=(test)
    fi
    calibration_scores="$root/scores/${dataset}_dev.jsonl"
    if [[ ! -f "$calibration_scores" ]]; then
      args=(--config "$model_config" --checkpoint "$primary_checkpoint" \
        --additional-checkpoints "${additional_checkpoints[@]}" \
        --generations "$calibration_generation" --out "$calibration_scores" \
        --online-features "outputs/features/$model/$dataset/deepseek/${calibration_split}.npz" \
        --device "$DEVICE" --dtype "$dtype" --batch-size "$BATCH_SIZE" --prompt-style chat)
      if [[ -n "$calibration_limit" ]]; then args+=(--limit "$calibration_limit"); fi
      "$PYTHON" -m qallmscan.mind_baseline score-qa "${args[@]}"
    fi
    for split in "${splits[@]}"; do
      scores="$root/scores/${dataset}_${split}.jsonl"
      result="$root/results/${dataset}_${split}.json"
      if [[ ! -f "$scores" ]]; then
        "$PYTHON" -m qallmscan.mind_baseline score-qa \
          --config "$model_config" --checkpoint "$primary_checkpoint" \
          --additional-checkpoints "${additional_checkpoints[@]}" \
          --generations "$generation_root/${split}_deepseek.jsonl" --out "$scores" \
          --online-features "outputs/features/$model/$dataset/deepseek/${split}.npz" \
          --device "$DEVICE" --dtype "$dtype" --batch-size "$BATCH_SIZE" --prompt-style chat
      fi
      "$PYTHON" -m qallmscan.mind_baseline analyze \
        --scores "$scores" --calibration-scores "$calibration_scores" --out "$result" \
        --token-checkpoints 1 2 4 8 16 --fixed-fprs 0.05 0.1 0.2
    done
  done
done
