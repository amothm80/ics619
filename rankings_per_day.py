"""Wilcoxon ranking per company and forecast day (as described in the paper).

Input: one file per ticker, <results_dir>/<TICKER>_preds.npz, holding
  y_true            actual closes, shape (n_windows, 5), in SAR
  <model name>      that model's forecasts, same shape, one array per model
Output: wilcoxon_per_day_pairs.csv and wilcoxon_per_day_ranking.csv in results_dir.
"""
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

HERE = os.path.dirname(os.path.abspath(__file__))      # paths work from any working directory
RESULTS_DIR = Path(HERE, sys.argv[1] if len(sys.argv) > 1 else "results")
EXCLUDE = {"Naive", "RW drift", "ARIMA"}   # models left out of the ranking
BLOCK = 5                                  # non-overlapping block length
ALPHA = 0.05


def block_rmse(y_true, y_pred):
    """RMSE over consecutive non-overlapping blocks of BLOCK forecasts."""
    n = len(y_true) // BLOCK * BLOCK
    err = (y_pred[:n] - y_true[:n]) ** 2
    return np.sqrt(err.reshape(-1, BLOCK).mean(axis=1))


rows = []
for path in sorted(RESULTS_DIR.glob("*_preds.npz")):
    ticker = path.stem.removesuffix("_preds")
    data = np.load(path)
    y_true = data["y_true"]
    models = [m for m in data.files if m != "y_true" and m not in EXCLUDE]
    for day in range(y_true.shape[1]):
        rmse = {m: block_rmse(y_true[:, day], data[m][:, day]) for m in models}
        for a, b in combinations(models, 2):
            try:
                p = wilcoxon(rmse[a], rmse[b]).pvalue
            except ValueError:             # identical forecasts
                p = 1.0
            rows.append((ticker, day + 1, a, b, p, rmse[a].mean(), rmse[b].mean()))

if not rows:
    sys.exit(f"No *_preds.npz files found in {RESULTS_DIR}")

pairs = pd.DataFrame(rows, columns=["ticker", "day", "model_a", "model_b", "p", "rmse_a", "rmse_b"])
# one Holm correction over all tests, as in the paper
pairs["significant"] = multipletests(pairs["p"], alpha=ALPHA, method="holm")[0]

names = sorted(set(pairs["model_a"]) | set(pairs["model_b"]))
score = pd.DataFrame(0, index=names, columns=["win", "loss", "tie"])
for r in pairs.itertuples():
    if not r.significant:
        score.loc[[r.model_a, r.model_b], "tie"] += 1
    else:
        winner, loser = (r.model_a, r.model_b) if r.rmse_a < r.rmse_b else (r.model_b, r.model_a)
        score.loc[winner, "win"] += 1
        score.loc[loser, "loss"] += 1

decided = score["win"] + score["loss"]
score["win_rate_%"] = (100 * score["win"] / decided.where(decided > 0)).round(1)
score = score.sort_values(["win_rate_%", "win"], ascending=False)

pairs.to_csv(RESULTS_DIR / "wilcoxon_per_day_pairs.csv", index=False)
score.to_csv(RESULTS_DIR / "wilcoxon_per_day_ranking.csv")
print(score.to_string())