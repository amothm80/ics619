#!/usr/bin/env bash
# Daily run after midnight: download the prices, clean them, retrain the stocks whose prices were rescaled after a share
# change, make the forecasts, and publish them on GitHub.
# cron:  15 0 * * 1-5  . <venv>/bin/activate && <app folder>/run_daily.sh
#        0 7 * * 1-5   . <venv>/bin/activate && <app folder>/run_daily.sh
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1

{
  echo "== $(date '+%F %T')"
  python pipeline/fetch.py || echo "fetch: some stocks failed, see above"
  python pipeline/preprocess.py
  python pipeline/train.py --rescaled
  python pipeline/forecast.py
  git add data/recent_prices.csv data/share_changes.csv data/wrong_prices.csv data/price_checks.csv results_pipeline/versions/in_use.csv results_pipeline/forecasts.csv results_pipeline/forecast_history
  git diff --cached --quiet || git commit -m "Forecasts of $(date '+%F')"
  git push
  echo "== finished $(date '+%F %T')"
} 2>&1 | tee -a data/daily.log
