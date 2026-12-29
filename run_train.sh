#!/usr/bin/env bash
# First training: train the networks, select the best model of each stock, then make the forecasts.
set -euo pipefail
cd "$(dirname "$0")"
PY=~/workspace/kfupm/ics619/.venv/bin/python
mkdir -p results_pipeline

{
  echo "== $(date '+%F %T')"
  $PY pipeline/2_train.py
  $PY pipeline/3_select.py
  $PY pipeline/4_forecast.py
  echo "== finished $(date '+%F %T')"
} 2>&1 | tee -a results_pipeline/train.log
