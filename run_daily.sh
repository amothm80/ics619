#!/usr/bin/env bash
# Daily run after midnight: download the prices, then make the forecasts.
# cron:  0 0 * * 1-5  /mnt/c/Users/amo19/workspace/ics619/app/run_daily.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=~/workspace/kfupm/ics619/.venv/bin/python

{
  echo "== $(date '+%F %T')"
  $PY pipeline/1_fetch.py || echo "fetch: some stocks failed, see above"
  $PY pipeline/4_forecast.py
} 2>&1 | tee -a data/daily.log
