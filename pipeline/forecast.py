#!/usr/bin/env python3
"""Forecast the next 5 closes of every stock with two versions of its model: the one in use and the shadow.

versions/in_use.csv lists both versions. The forecasts of the version in use go to <results>/forecasts.csv, which the
app shows. The forecasts of both go to <results>/forecast_history/<date of the latest prices>.csv, for compare.py.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import argparse
import json
import warnings
import joblib
import numpy as np
import pandas as pd
from tensorflow import keras
from common import HORIZON, MODELS, ROOT, WINDOW
from common import compute_indicators, load_prices, model_folder, read_versions

warnings.filterwarnings('ignore')

TRADING_DAYS = 'Sun Mon Tue Wed Thu'
DAILY_LIMIT = 0.10


def forecast_closes(folder, letters, indicators):
    """Return the next 5 closes in SAR, averaged over the given networks."""
    feature_scaler = joblib.load(f'{folder}/x_scaler.joblib')
    close_scaler = joblib.load(f'{folder}/y_scaler.joblib')
    last_days = indicators.tail(WINDOW)
    inputs = np.array([feature_scaler.transform(last_days)])
    total = 0
    for letter in letters:
        network = keras.models.load_model(f'{folder}/{letter}.keras', compile=False)
        total = total + network.predict(inputs, verbose=0)
    average = total / len(letters)
    prices = close_scaler.inverse_transform(average.reshape(-1, 1))
    return prices[:, 0]


def training_range(folder, prices):
    """Return the lowest and highest close that a model has learned from."""
    with open(f'{folder}/config.json') as file:
        config = json.load(file)
    closes = prices.loc[:config['train_end'], 'close']
    return closes.min(), closes.max()


def limit_daily_moves(closes, last_close):
    """Keep each forecast within 10% of the close before it."""
    limited = []
    previous = last_close
    for close in closes:
        lowest = previous * (1 - DAILY_LIMIT)
        highest = previous * (1 + DAILY_LIMIT)
        previous = np.clip(close, lowest, highest)
        limited.append(previous)
    return np.array(limited)


def versions_to_run(name, versions):
    """Return the versions of a stock to forecast with. A stock may have no shadow."""
    if name not in versions.index:
        return {'in use': 'original'}
    if pd.isna(versions.loc[name, 'shadow']):
        return {'in use': versions.loc[name, 'version']}
    return {'in use': versions.loc[name, 'version'], 'shadow': versions.loc[name, 'shadow']}


def next_trading_days(last_date):
    """Return the 5 trading days after the given date."""
    tomorrow = last_date + pd.Timedelta(days=1)
    return pd.bdate_range(tomorrow, periods=HORIZON, freq='C', weekmask=TRADING_DAYS)


def forecast_stock(name, symbol, model, versions, prices_folder, results):
    """Return the forecasts of a stock with both versions of its model, one row per version and day."""
    rows = []
    keras.backend.clear_session()
    prices = load_prices(symbol, prices_folder)
    indicators = compute_indicators(prices)
    last_date = indicators.index[-1]
    last_close = indicators['close'].iloc[-1]
    dates = next_trading_days(last_date)
    versions_of_stock = versions_to_run(name, versions)
    for role in versions_of_stock:
        version = versions_of_stock[role]
        folder = model_folder(name, version, results)
        lowest, highest = training_range(folder, prices)
        closes = forecast_closes(folder, MODELS[model], indicators)
        closes = limit_daily_moves(closes, last_close)
        for i in range(HORIZON):
            rows.append({'ticker': name,
                         'symbol': symbol,
                         'engine': model,
                         'version': version,
                         'role': role,
                         'last_date': last_date.date(),
                         'last_close': last_close,
                         'training_low': lowest,
                         'training_high': highest,
                         'day': i + 1,
                         'date': dates[i].date(),
                         'forecast': closes[i]})
        print(name, last_date.date(), model, closes.round(2), version, role)
    return rows


parser = argparse.ArgumentParser(description='Forecast the next 5 closes of every stock.')
parser.add_argument('--results', default='results_pipeline', help='results folder (default: results_pipeline)')
parser.add_argument('--data', default='data/clean', help='folder with the clean prices (default: data/clean)')
args = parser.parse_args()
results = os.path.join(ROOT, args.results)
prices_folder = os.path.join(ROOT, args.data)

selected = pd.read_csv(f'{results}/engines.csv', index_col='ticker')
versions = read_versions(results)

rows = []
failed = []
for name in selected.index:
    try:
        symbol = selected.loc[name, 'symbol']
        model = selected.loc[name, 'engine']
        rows = rows + forecast_stock(name, symbol, model, versions, prices_folder, results)
    except Exception as error:
        failed.append(name)
        print(f'{name} FAILED: {error}')

forecasts = pd.DataFrame(rows)

history = forecasts.drop(columns=['training_low', 'training_high'])
latest_date = forecasts['last_date'].max()
os.makedirs(f'{results}/forecast_history', exist_ok=True)
history.to_csv(f'{results}/forecast_history/{latest_date}.csv', index=False)

shown = forecasts[forecasts['role'] == 'in use']
shown = shown.drop(columns='role')
if failed:
    print('kept the last forecast of:', failed)
    previous = pd.read_csv(f'{results}/forecasts.csv')
    shown = pd.concat([shown, previous[previous['ticker'].isin(failed)]])
shown.to_csv(f'{results}/forecasts.csv', index=False)
