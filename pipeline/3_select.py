#!/usr/bin/env python3
"""Step 3: select each stock's model by its validation error and write <results>/engines.csv."""
import argparse
import os
import pandas as pd
from common import MODELS, ROOT, STOCKS


def select_model(name, results):
    """Return the stock's best model: the one with the lowest validation RMSE."""
    errors = pd.read_csv(f'{results}/first_training/{name}_val.csv', index_col=0)
    candidates = errors.loc[list(MODELS), 'RMSE']
    model = candidates.idxmin()
    return {'ticker': name,
            'symbol': STOCKS[name],
            'engine': model,
            'val_rmse': candidates[model]}


parser = argparse.ArgumentParser(description='Select the model of each stock by its validation error.')
parser.add_argument('--results', default='results_pipeline', help='results folder (default: results_pipeline)')
args = parser.parse_args()
results = os.path.join(ROOT, args.results)

rows = []
for name in STOCKS:
    if os.path.exists(f'{results}/first_training/{name}_val.csv'):
        rows.append(select_model(name, results))
selected = pd.DataFrame(rows)
selected.to_csv(f'{results}/engines.csv', index=False)
print(selected.round(3).to_string(index=False))
