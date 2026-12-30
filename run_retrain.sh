#!/usr/bin/env bash
# Monthly: compare the version in use with the shadow, retrain the selected model of each stock as the new shadow,
# then make the forecasts.
# Activate the Python environment before running.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1

{
  echo "== $(date '+%F %T')"
  python pipeline/compare.py
  python pipeline/train.py --retrain
  python pipeline/forecast.py
  echo "== finished $(date '+%F %T')"
} 2>&1 | tee -a results_pipeline/train.log
