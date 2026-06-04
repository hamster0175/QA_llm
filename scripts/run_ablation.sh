#!/usr/bin/env bash
set -euo pipefail

python -m qallmscan.ablation \
  --configs \
    configs/ablations/full.yaml \
    configs/ablations/wo_layer_ce.yaml \
    configs/ablations/wo_token_ce.yaml \
    configs/ablations/wo_margin.yaml \
    configs/ablations/wo_edge.yaml \
    configs/ablations/all_answer_tokens.yaml \
    configs/ablations/first_token_baseline.yaml \
  --train-data data/debug_train.jsonl \
  --dev-data data/debug_dev.jsonl \
  --test-data data/debug_test.jsonl \
  --out-dir outputs/ablations
