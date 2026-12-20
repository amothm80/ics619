#!/usr/bin/env python3
"""Step 3: pick each ticker's engine on validation and report how it did on test.

Engine = the paper model (B, G, L, 4 averages, 12 stacking ensembles) with the lowest validation RMSE.
Test results are reported only, never used to choose. Writes <results>/engines.csv.
"""
import os, glob, json, argparse
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root

ap = argparse.ArgumentParser(description='Pick each ticker\'s engine on validation RMSE.')
ap.add_argument('--results', default='results_pipeline', help='results folder from step 2 (default: results_pipeline/)')
results = os.path.join(ROOT, ap.parse_args().results)

rows = []
for path in sorted(glob.glob(f'{results}/*_preds.npz')):
    name = os.path.basename(path)[:-len('_preds.npz')]
    val = pd.read_csv(f'{results}/{name}_val.csv', index_col=0)['RMSE']
    test = pd.read_csv(f'{results}/{name}_test.csv', index_col=0)['RMSE']
    engine = val[[k in ('B', 'G', 'L') or k.startswith(('AVG', 'STK')) for k in val.index]].idxmin()
    p = np.load(path)
    last = p['Naive'][:, 0]                      # Naive forecasts the last close
    moved = p['y_true'][:, -1] != last
    hit = (np.sign(p[engine][:, -1] - last) == np.sign(p['y_true'][:, -1] - last))[moved].mean()
    with open(f'{results}/models/{name}/config.json') as f:
        sym = json.load(f)['symbol']
    rows.append({'ticker': name, 'symbol': sym, 'engine': engine,
                 'val_rmse': val[engine], 'val_rmse_naive': val['Naive'],
                 'test_rmse': test[engine], 'test_rmse_naive': test['Naive'],
                 'test_skill': 1 - test[engine] / test['Naive'], 'test_direction_d5': hit})

df = pd.DataFrame(rows)
df.to_csv(f'{results}/engines.csv', index=False)
print(df.to_string(index=False, float_format='%.3f'))