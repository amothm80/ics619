#!/usr/bin/env bash
# Monthly: compare the version in use with the shadow, retrain the selected model of each stock as the new shadow,
# make the forecasts, and publish them on GitHub.
# cron:  0 2 1 * *  . <venv>/bin/activate && <app folder>/run_retrain.sh
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1

{
  echo "== $(date '+%F %T')"
  python pipeline/compare.py
  python pipeline/train.py --retrain
  python pipeline/forecast.py
  git add results_pipeline/versions/in_use.csv results_pipeline/forecasts.csv results_pipeline/forecast_history
  git diff --cached --quiet || git commit -m "Monthly retraining of $(date '+%F')"
  git push
  echo "== finished $(date '+%F %T')"
} 2>&1 | tee -a results_pipeline/train.log
