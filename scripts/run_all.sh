#!/usr/bin/env bash
# Run every stage of every model, then the cross-model comparison.
# Usage: bash scripts/run_all.sh [--data PATH] [--out DIR]
set -euo pipefail
for model in lr lasso rf; do
  for stage in stage1_baseline stage2_tuning_calibration stage3_bootstrap_dca stage4_explainability; do
    python "models/${model}/${stage}.py" "$@"
  done
done
python models/compare/feature_importance.py "$@"
