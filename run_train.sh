#!/usr/bin/env bash
# Train (skips tickers already done), select a model per ticker, then forecast with the new models.
# Pass tickers to limit the run, e.g.  ./run_train.sh ADC "EMAAR EC"   or every ticker:  ./run_train.sh all
set -euo pipefail
cd "$(dirname "$0")"
PY=~/workspace/kfupm/ics619/.venv/bin/python      # the venv still lives in the old WSL folder

{
  echo "== $(date '+%F %T')"
  $PY pipeline/2_train.py ${@:+--tickers "$@"}
  $PY pipeline/3_select.py
  $PY pipeline/4_forecast.py
  echo "== finished $(date '+%F %T')"
} 2>&1 | tee -a results_pipeline/train.log
