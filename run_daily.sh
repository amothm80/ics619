#!/usr/bin/env bash
# Daily run after midnight: download the prices, then make the forecasts.
# cron:  0 0 * * 1-5  . <venv>/bin/activate && <app folder>/run_daily.sh
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1

{
  echo "== $(date '+%F %T')"
  python pipeline/1_fetch.py || echo "fetch: some stocks failed, see above"
  python pipeline/4_forecast.py
} 2>&1 | tee -a data/daily.log
