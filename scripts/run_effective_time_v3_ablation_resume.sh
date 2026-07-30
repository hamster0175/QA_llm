#!/usr/bin/env bash
set -euo pipefail

DEVICE=${DEVICE:-cuda}
MODELS=${MODELS:-"qwen2-7b-instruct mistral-7b-instruct-v0.3"}
DATASETS=${DATASETS:-"halueval_qa_online triviaqa_online"}
DETECTOR_CONFIG=${DETECTOR_CONFIG:-configs/detector_token_checkpoint_logreg_standardized.yaml}
CLEAN_SELECTED_TRAIN_DEV=${CLEAN_SELECTED_TRAIN_DEV:-1}
INCLUDE_SHUFFLED=${INCLUDE_SHUFFLED:-1}
RUN_BASE_METHODS=${RUN_BASE_METHODS:-1}
TOKEN_CHECKPOINTS=(1 2 4 8 16)
CHECKPOINT_WEIGHTS=(4 3 2 1 1 1)
FRACTION_HORIZONS=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0)
METHOD_LIST=${METHOD_LIST:-"online_uncertainty_only online_scalar_no_length online_trajectory_v2_only online_hidden_plus_trajectory_no_length"}
read -r -a METHODS <<< "$METHOD_LIST"

for model in $MODELS; do
  for dataset in $DATASETS; do
    source_root="outputs/features/$model/$dataset"
    generation_root="outputs/generations/$model/$dataset"
    work_root="outputs/features/$model/${dataset}_effective_v3"
    checkpoint_root="outputs/checkpoints/$model/${dataset}_effective_v3"
    result_root="outputs/results/$model/${dataset}_effective_v3"
    mkdir -p "$work_root/effective" "$work_root/trajectory" "$work_root/split" "$work_root/selected"

    splits=(train test)
    if [[ -f "$source_root/deepseek/dev.npz" ]]; then splits=(train dev test); fi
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
      if [[ ! -f "$work_root/split/train.npz" || ! -f "$work_root/split/dev.npz" ]]; then
        python -m qallmscan online-feature-transforms split \
          --features "$work_root/trajectory/train.npz" \
          --train-out "$work_root/split/train.npz" --dev-out "$work_root/split/dev.npz" \
          --dev-fraction 0.2 --seed 42 --group-by question
      fi
      train_source="$work_root/split/train.npz"
      dev_source="$work_root/split/dev.npz"
    else
      train_source="$work_root/trajectory/train.npz"
      dev_source="$work_root/trajectory/dev.npz"
    fi
    test_source="$work_root/trajectory/test.npz"

    shuffled_source="$work_root/split/train_shuffled_labels.npz"
    shuffled_dev_source="$work_root/split/dev_shuffled_labels.npz"
    if [[ "$INCLUDE_SHUFFLED" == "1" && ! -f "$shuffled_source" ]]; then
      python -m qallmscan online-feature-transforms shuffle-labels \
        --features "$train_source" --out "$shuffled_source" --seed 42
    fi
    if [[ "$INCLUDE_SHUFFLED" == "1" && ! -f "$shuffled_dev_source" ]]; then
      python -m qallmscan online-feature-transforms shuffle-labels \
        --features "$dev_source" --out "$shuffled_dev_source" --seed 43
    fi

    run_methods=()
    if [[ "$RUN_BASE_METHODS" == "1" ]]; then
      run_methods=("${METHODS[@]}")
    fi
    if [[ "$INCLUDE_SHUFFLED" == "1" ]]; then
      run_methods+=(online_scalar_trajectory_v2_shuffled_label)
    fi
    for method in "${run_methods[@]}"; do
      selection_method="$method"
      selected_train_source="$train_source"
      selected_training_dev_source="$dev_source"
      if [[ "$method" == "online_scalar_trajectory_v2_shuffled_label" ]]; then
        selection_method=online_scalar_trajectory_v2_no_length
        selected_train_source="$shuffled_source"
        selected_training_dev_source="$shuffled_dev_source"
      fi
      selected="$work_root/selected/$method"
      checkpoint="$checkpoint_root/$method/horizon_logreg_standardized.pt"
      result="$result_root/$method/answer_level.json"
      mkdir -p "$selected" "$(dirname "$checkpoint")" "$(dirname "$result")"
      for spec in "train:$selected_train_source" "dev:$dev_source" "test:$test_source"; do
        split=${spec%%:*}
        source=${spec#*:}
        if [[ ! -f "$selected/$split.npz" ]]; then
          python -m qallmscan select-features \
            --features "$source" --selection "configs/feature_training/$selection_method.json" \
            --out "$selected/$split.npz"
        fi
      done
      training_dev="$selected/dev.npz"
      if [[ "$method" == "online_scalar_trajectory_v2_shuffled_label" ]]; then
        training_dev="$selected/dev_train_shuffled.npz"
        if [[ ! -f "$training_dev" ]]; then
          python -m qallmscan select-features \
            --features "$selected_training_dev_source" \
            --selection "configs/feature_training/$selection_method.json" \
            --out "$training_dev"
        fi
      fi
      if [[ ! -f "$checkpoint" ]]; then
        python -m qallmscan train-horizon-detector \
          --config "$DETECTOR_CONFIG" --features "$selected/train.npz" --dev "$training_dev" \
          --out "$checkpoint" --device "$DEVICE" \
          --token-checkpoints "${TOKEN_CHECKPOINTS[@]}" \
          --checkpoint-weights "${CHECKPOINT_WEIGHTS[@]}"
      fi
      python -m qallmscan.online_generation_analysis \
        --checkpoint "$checkpoint" --features "$selected/test.npz" \
        --calibration-features "$selected/dev.npz" --out "$result" --device "$DEVICE" \
        --token-checkpoints "${TOKEN_CHECKPOINTS[@]}" --horizons "${FRACTION_HORIZONS[@]}"
      if [[ "$CLEAN_SELECTED_TRAIN_DEV" == "1" ]]; then
        rm -f "$selected/train.npz" "$selected/dev.npz" "$selected/dev_train_shuffled.npz"
      fi
    done

    rm -rf "$work_root/effective" "$work_root/trajectory" "$work_root/split"
  done
done
