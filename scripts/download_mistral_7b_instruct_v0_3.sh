#!/usr/bin/env bash
set -euo pipefail

export HF_HOME=${HF_HOME:-/root/autodl-tmp/cache}
export HF_HUB_CACHE=${HF_HUB_CACHE:-$HF_HOME/hub}
MODEL_ID=${MODEL_ID:-mistralai/Mistral-7B-Instruct-v0.3}
MAX_WORKERS=${MAX_WORKERS:-2}
LOCAL_DIR=${LOCAL_DIR:-}
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}

mkdir -p "$HF_HOME" "$HF_HUB_CACHE"

args=(
  "$MODEL_ID"
  --max-workers "$MAX_WORKERS" \
  --include "model-*.safetensors" \
  --include "model.safetensors.index.json" \
  --include "config.json" \
  --include "generation_config.json" \
  --include "tokenizer*" \
  --include "special_tokens_map.json" \
  --include "tokenizer_config.json"
)

if [[ -n "$LOCAL_DIR" ]]; then
  mkdir -p "$LOCAL_DIR"
  args+=(--local-dir "$LOCAL_DIR")
fi

hf download "${args[@]}"

if [[ -n "$LOCAL_DIR" ]]; then
  echo "Downloaded $MODEL_ID into local dir: $LOCAL_DIR"
else
  echo "Downloaded $MODEL_ID into HF cache: $HF_HUB_CACHE"
fi
