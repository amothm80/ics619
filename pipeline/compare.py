#!/usr/bin/env python3
"""Compare the version in use with the shadow version of each stock on their saved forecasts.

Run once a month, before retraining. Both versions are scored on the days that both have forecast and whose real close
is known. Day 1 is the first trading day after the forecast, so holidays do not matter. The shadow takes the place of
the version in use if its RMSE is lower. Nothing changes for a stock with fewer than MIN_DAYS days of forecasts. The
result is saved in <results>/comparisons/<date>.csv.
"""
import argparse
import glob
import os
import sys
import numpy as np
import pandas as pd
from common import ROOT, STOCKS, load_prices, read_versions

MIN_DAYS = 10


def read_history(results):
    """Return all saved forecasts in one table."""
    paths = glob.glob(f'{results}/forecast_history/*.csv')
    if len(paths) == 0:
        print('There are no saved forecasts to compare yet.')
        sys.exit()
    tables = []
    for path in paths:
        tables.append(pd.read_csv(path, parse_dates=['last_date', 'date']))
    history = pd.concat(tables)
    return history.drop_duplicates(['ticker', 'version', 'last_date', 'day'])


def match_forecasts(history, version, shadow, closes):
    """Return the forecasts of both versions next to the real closes, for the days that have all three."""
    keys = ['last_date', 'day']
    in_use = history[history['version'] == version].set_index(keys)['forecast']
    in_shadow = history[history['version'] == shadow].set_index(keys)['forecast']
    matched = pd.DataFrame({'in_use': in_use, 'shadow': in_shadow})
    actual = []
    for last_date, day in matched.index:
        later_closes = closes[closes.index > last_date]
        if len(later_closes) >= day:
            actual.append(later_closes.iloc[day - 1])
        else:
            actual.append(np.nan)
    matched['actual'] = actual
    return matched.dropna()


def rmse(forecast, actual):
    """Return the root mean squared error in SAR."""
    return np.sqrt(np.mean((forecast - actual) ** 2))


parser = argparse.ArgumentParser(description='Compare the version in use with the shadow version of each stock.')
parser.add_argument('--results', default='results_pipeline', help='results folder (default: results_pipeline)')
parser.add_argument('--data', default='data/clean', help='folder with the clean prices (default: data/clean)')
args = parser.parse_args()
results = os.path.join(ROOT, args.results)
prices_folder = os.path.join(ROOT, args.data)

history = read_history(results)
versions = read_versions(results)

rows = []
for name in versions.index:
    version = versions.loc[name, 'version']
    shadow = versions.loc[name, 'shadow']
    if pd.isna(shadow):
        print(name, 'not compared: no shadow')
        continue
    closes = load_prices(STOCKS[name], prices_folder)['close']
    matched = match_forecasts(history[history['ticker'] == name], version, shadow, closes)
    days = matched.index.get_level_values('last_date').nunique()
    if days < MIN_DAYS:
        print(name, f'not compared: only {days} days of forecasts')
        continue
    in_use_rmse = rmse(matched['in_use'], matched['actual'])
    shadow_rmse = rmse(matched['shadow'], matched['actual'])
    switch = shadow_rmse < in_use_rmse
    if switch:
        versions.loc[name, ['version', 'shadow']] = [shadow, version]
    rows.append({'ticker': name,
                 'version': version,
                 'shadow': shadow,
                 'days': days,
                 'in_use_rmse': in_use_rmse,
                 'shadow_rmse': shadow_rmse,
                 'switch': switch})

if rows:
    comparison = pd.DataFrame(rows)
    latest_date = history['last_date'].max().date()
    os.makedirs(f'{results}/comparisons', exist_ok=True)
    comparison.to_csv(f'{results}/comparisons/{latest_date}.csv', index=False)
    versions.to_csv(f'{results}/versions/in_use.csv')
    print(comparison.round(3).to_string(index=False))
