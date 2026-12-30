#!/usr/bin/env bash
# First training: clean the prices, train the networks, select the best model of each stock, retrain it on recent prices,
# then make the forecasts.
# Activate the Python environment before running.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
mkdir -p results_pipeline

{
  echo "== $(date '+%F %T')"
  python pipeline/preprocess.py
  python pipeline/train.py
  python pipeline/select_model.py
  python pipeline/train.py --retrain
  python pipeline/forecast.py
  echo "== finished $(date '+%F %T')"
} 2>&1 | tee -a results_pipeline/train.log
