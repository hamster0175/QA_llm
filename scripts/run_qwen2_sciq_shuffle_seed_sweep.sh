#!/usr/bin/env bash
set -euo pipefail

DEVICE=${DEVICE:-cuda}
SEEDS=${SEEDS:-"13 42 100 2026 3407"}
DETECTOR_CONFIG=${DETECTOR_CONFIG:-configs/detector_horizon_logreg_standardized.yaml}
FEATURE_ROOT=${FEATURE_ROOT:-outputs/features/qwen2-7b-instruct/sciq_online/selected_standardized_baselines}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-outputs/checkpoints/qwen2-7b-instruct/sciq_online_shuffle_seed_sweep}
RESULT_ROOT=${RESULT_ROOT:-outputs/results/qwen2-7b-instruct/sciq_online_shuffle_seed_sweep}
ANALYSIS_ROOT=${ANALYSIS_ROOT:-outputs/analysis/qwen2-7b-instruct/sciq_online_shuffle_seed_sweep}
PRIMARY_METHOD=${PRIMARY_METHOD:-online_scalar_trajectory_v2}

mkdir -p "$CHECKPOINT_ROOT" "$RESULT_ROOT" "$ANALYSIS_ROOT"

for seed in $SEEDS; do
  method="${PRIMARY_METHOD}_shuffled_label_seed_${seed}"
  selected_dir="$FEATURE_ROOT/$method"
  mkdir -p "$selected_dir" "$CHECKPOINT_ROOT/$method" "$RESULT_ROOT/$method"
  if [[ ! -f "$selected_dir/train.npz" ]]; then
    python -m qallmscan online-feature-transforms shuffle-labels       --features "$FEATURE_ROOT/$PRIMARY_METHOD/train.npz"       --out "$selected_dir/train.npz"       --seed "$seed"
  fi
  for split in dev test; do
    if [[ ! -f "$selected_dir/${split}.npz" ]]; then
      cp "$FEATURE_ROOT/$PRIMARY_METHOD/${split}.npz" "$selected_dir/${split}.npz"
    fi
  done
  checkpoint="$CHECKPOINT_ROOT/$method/horizon_logreg_standardized.pt"
  if [[ ! -f "$checkpoint" ]]; then
    python -m qallmscan train-horizon-detector       --config "$DETECTOR_CONFIG"       --features "$selected_dir/train.npz"       --dev "$selected_dir/dev.npz"       --out "$checkpoint"       --device "$DEVICE"
  fi
  python -m qallmscan.online_generation_analysis     --checkpoint "$checkpoint"     --features "$selected_dir/test.npz"     --calibration-features "$selected_dir/dev.npz"     --out "$RESULT_ROOT/$method/answer_level.json"     --device "$DEVICE"
  python -m qallmscan.online_shuffle_leakage_diagnosis     --train-features "$FEATURE_ROOT/$PRIMARY_METHOD/train.npz"     --shuffled-train-features "$selected_dir/train.npz"     --test-features "$FEATURE_ROOT/$PRIMARY_METHOD/test.npz"     --shuffled-result "$RESULT_ROOT/$method/answer_level.json"     --out "$ANALYSIS_ROOT/${method}_diagnosis.json"
done

python - <<'SUMMARY'
import csv,json
from pathlib import Path
root=Path('outputs/results/qwen2-7b-instruct/sciq_online_shuffle_seed_sweep')
analysis=Path('outputs/analysis/qwen2-7b-instruct/sciq_online_shuffle_seed_sweep')
rows=[]
for p in sorted(root.glob('*/answer_level.json')):
    m=json.load(open(p))
    seed=p.parent.name.rsplit('_',1)[-1]
    diag_path=analysis/f'{p.parent.name}_diagnosis.json'
    diag=json.load(open(diag_path)) if diag_path.exists() else {}
    rows.append({
        'seed': seed,
        'method': p.parent.name,
        'answer_top3_auroc': m['answer_level']['top3_mean']['auroc'],
        'early25_top3_auroc': m['early_warning']['0.25']['top3_mean']['auroc'],
        'answer_last_auroc': m['answer_level']['last']['auroc'],
        'unchanged_fraction': diag.get('label_shuffle',{}).get('unchanged_fraction'),
        'shared_final_step_hashes': diag.get('feature_duplicate_check',{}).get('num_shared_final_step_hashes'),
        'verdict': diag.get('verdict'),
    })
summary={
    'rows': rows,
    'mean_answer_top3_auroc': sum(r['answer_top3_auroc'] for r in rows)/len(rows) if rows else None,
    'mean_early25_top3_auroc': sum(r['early25_top3_auroc'] for r in rows)/len(rows) if rows else None,
    'num_seeds': len(rows),
    'instability_warning': any(r['answer_top3_auroc'] > 0.58 for r in rows),
}
analysis.mkdir(parents=True, exist_ok=True)
(analysis/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
with (analysis/'summary.csv').open('w', newline='') as f:
    writer=csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ['seed'])
    writer.writeheader(); writer.writerows(rows)
print(json.dumps(summary, ensure_ascii=False, indent=2))
SUMMARY
