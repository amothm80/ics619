#!/usr/bin/env bash
# First training: train the networks, select the best model of each stock, retrain it on recent prices,
# then make the forecasts.
# Activate the Python environment before running.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
mkdir -p results_pipeline

{
  echo "== $(date '+%F %T')"
  python pipeline/2_train.py
  python pipeline/3_select.py
  python pipeline/2_train.py --retrain
  python pipeline/4_forecast.py
  echo "== finished $(date '+%F %T')"
} 2>&1 | tee -a results_pipeline/train.log
