#!/usr/bin/env bash
# Retraining: retrain the selected model of each stock on recent prices, then make the forecasts.
# Activate the Python environment before running.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1

{
  echo "== $(date '+%F %T')"
  python pipeline/3_train.py --retrain
  python pipeline/5_forecast.py
  echo "== finished $(date '+%F %T')"
} 2>&1 | tee -a results_pipeline/train.log
