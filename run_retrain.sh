#!/usr/bin/env bash
# Retraining: retrain the selected model of each stock on recent prices, then make the forecasts.
set -euo pipefail
cd "$(dirname "$0")"
PY=~/workspace/kfupm/ics619/.venv/bin/python

{
  echo "== $(date '+%F %T')"
  $PY pipeline/2_train.py --retrain
  $PY pipeline/4_forecast.py
  echo "== finished $(date '+%F %T')"
} 2>&1 | tee -a results_pipeline/train.log
