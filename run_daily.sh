#!/usr/bin/env bash
# Daily run after the Tadawul close: fetch prices, then forecast with the trained models.
# cron (WSL), Sunday to Thursday at 18:00:  0 18 * * 0-4  ~/workspace/kfupm/ics619/run_daily.sh
set -euo pipefail
cd "$(dirname "$0")"

{
  echo "== $(date '+%F %T')"
  # A ticker that fails to download keeps its previous prices, so the others still get forecast
  ~/workspace/kfupm/ics619/.venv/bin/python pipeline/1_fetch.py || echo "fetch: some tickers failed, see above"
  ~/workspace/kfupm/ics619/.venv/bin/python pipeline/4_forecast.py
} 2>&1 | tee -a data/daily.log
