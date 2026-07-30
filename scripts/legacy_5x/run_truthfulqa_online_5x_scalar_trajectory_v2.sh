#!/usr/bin/env bash
set -euo pipefail

MODEL_CONFIG=${MODEL_CONFIG:-configs/llama2_7b.yaml}
DETECTOR_CONFIG=${DETECTOR_CONFIG:-configs/detector_horizon_logreg.yaml}
DEVICE=${DEVICE:-cuda}
DTYPE=${DTYPE:-float16}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-64}
GEN_ROOT=${GEN_ROOT:-outputs/generations/truthfulqa_online_5x}
FEATURE_ROOT=${FEATURE_ROOT:-outputs/features/llama-2-7b-hf/truthfulqa_online_5x}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-outputs/checkpoints/llama-2-7b-hf/truthfulqa_online_5x}
RESULT_ROOT=${RESULT_ROOT:-outputs/results/llama-2-7b-hf/truthfulqa_online_5x}

mkdir -p "$GEN_ROOT" "$FEATURE_ROOT/raw" "$FEATURE_ROOT/deepseek" "$FEATURE_ROOT/trajectory_v2" "$CHECKPOINT_ROOT" "$RESULT_ROOT"

for split in train test; do
  python -m qallmscan online-generation-features     --config "$MODEL_CONFIG"     --data "data/truthfulqa_deepseek_labeled/${split}.jsonl"     --out "$FEATURE_ROOT/raw/${split}.npz"     --generations-out "$GEN_ROOT/${split}.jsonl"     --device "$DEVICE"     --dtype "$DTYPE"     --max-new-tokens "$MAX_NEW_TOKENS"     --capture-every 1     --num-generations 5     --temperature 0.8     --top-p 0.95     --top-k 40     --sampling-seed 42     --label-source input     --dataset-name truthfulqa_online_5x     --resume

  python -m qallmscan judge-generations     --generations "$GEN_ROOT/${split}.jsonl"     --out "$GEN_ROOT/${split}_deepseek.jsonl"

  python -m qallmscan relabel-online-features     --features "$FEATURE_ROOT/raw/${split}.npz"     --judged-generations "$GEN_ROOT/${split}_deepseek.jsonl"     --out "$FEATURE_ROOT/deepseek/${split}.npz"     --require-all

  python -m qallmscan online-feature-transforms trajectory     --features "$FEATURE_ROOT/deepseek/${split}.npz"     --out "$FEATURE_ROOT/trajectory_v2/${split}.npz"     --recent-window 3
done

python -m qallmscan train-horizon-detector   --config "$DETECTOR_CONFIG"   --features "$FEATURE_ROOT/trajectory_v2/train.npz"   --dev "$FEATURE_ROOT/trajectory_v2/test.npz"   --out "$CHECKPOINT_ROOT/online_scalar_trajectory_v2_horizon_logreg.pt"   --device "$DEVICE"

python -m qallmscan.online_generation_analysis   --checkpoint "$CHECKPOINT_ROOT/online_scalar_trajectory_v2_horizon_logreg.pt"   --features "$FEATURE_ROOT/trajectory_v2/test.npz"   --out "$RESULT_ROOT/online_scalar_trajectory_v2_answer_level.json"   --device "$DEVICE"
