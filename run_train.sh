#!/usr/bin/env bash
# Retrain and re-pick engines: train (skips tickers already done), select, then forecast with the new models.
# Pass tickers to limit the run, e.g.  ./run_train.sh ADC "EMAAR EC"
set -euo pipefail
cd "$(dirname "$0")"

{
  echo "== $(date '+%F %T')"
  .venv/bin/python pipeline/2_train.py ${@:+--tickers "$@"}
  .venv/bin/python pipeline/3_select.py
  .venv/bin/python pipeline/4_forecast.py
} 2>&1 | tee -a results_pipeline/train.log