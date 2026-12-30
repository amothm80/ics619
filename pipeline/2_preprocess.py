#!/usr/bin/env python3
"""Step 2: clean the raw prices of every stock.

Writes the clean prices to data/clean/<symbol>.csv, for training and forecasting, and the last year of all stocks to
data/recent_prices.csv, for the chart in the app.
"""
import argparse
import os
import numpy as np
import pandas as pd
from common import PRICES, ROOT, START, STOCKS

# Share changes that Yahoo missed.
# When a company changes its number of shares, its price moves to a new level, for example from 9.55 to 15.85.
# Yahoo normally rescales the older prices to the new level. For these stocks it did not, so we do it here.
# Each entry is a stock's symbol and the first day at the new level. The ratio is calculated from the prices.
SHARE_CHANGE_DATES = {
    1213: ['2021-11-07', '2023-12-11', '2026-08-17'],
    2001: ['2026-07-30'],
    2110: ['2018-04-03'],
    2130: ['2025-11-02'],
    2160: ['2024-02-12'],
    2360: ['2026-06-15'],
    4007: ['2014-07-22', '2015-04-16'],
    4070: ['2021-07-15'],
    4160: ['2024-06-03'],
    4323: ['2024-05-01'],
    6012: ['2021-07-14'],
    6020: ['2017-02-14'],
    7030: ['2015-03-05', '2018-05-07'],
    7040: ['2017-04-11'],
    8050: ['2024-12-03'],
    8120: ['2017-05-23'],
    8160: ['2016-08-03'],
    8180: ['2024-06-23'],
    8310: ['2017-02-20', '2019-01-29', '2022-05-30'],
    8311: ['2016-10-19'],
}

# Wrong prices that last several days.
# On these days Yahoo shows a price on a different scale, for example 64.20, then about 19 for a week, then 65.70.
# The days are removed. Each entry is a stock's symbol, the first wrong day and the last wrong day.
WRONG_PRICE_PERIODS = {
    1201: ['2024-02-07', '2024-02-13'],
    1213: ['2026-07-13', '2026-07-14'],
    1301: ['2020-09-16', '2020-09-17'],
    2370: ['2013-08-28', '2013-09-02'],
    6050: ['2026-08-25', '2026-09-02'],
}

# Largest move in one day that can be real: the market's limit of 10%, plus 0.5% for rounding.
MAX_DAILY_MOVE = 0.105


def remove_wrong_periods(prices, symbol):
    """Remove the periods of several days in which Yahoo's prices are wrong."""
    if symbol not in WRONG_PRICE_PERIODS:
        return prices
    first_day, last_day = WRONG_PRICE_PERIODS[symbol]
    wrong = (prices.index >= first_day) & (prices.index <= last_day)
    return prices[~wrong]


def remove_wrong_prices(prices):
    """Remove days whose price moves more than the daily limit and is back to normal the next day."""
    close = prices['close']
    yesterday = close.shift(1)
    tomorrow = close.shift(-1)
    move_today = (close / yesterday - 1).abs()
    move_tomorrow = (tomorrow / close - 1).abs()
    move_without_today = (tomorrow / yesterday - 1).abs()
    big_move = (move_today > MAX_DAILY_MOVE) | (move_tomorrow > MAX_DAILY_MOVE)
    comes_back = move_without_today <= MAX_DAILY_MOVE
    wrong = big_move & comes_back
    return prices[~wrong]


def adjust_share_changes(prices, symbol):
    """Rescale the prices before each share change to the price level after it."""
    if symbol not in SHARE_CHANGE_DATES:
        return prices
    for date in SHARE_CHANGE_DATES[symbol]:
        before = prices.index < date
        after = prices.index >= date
        last_close_before = prices.loc[before, 'close'].iloc[-1]
        first_close_after = prices.loc[after, 'close'].iloc[0]
        ratio = first_close_after / last_close_before
        prices.loc[before, PRICES] = prices.loc[before, PRICES] * ratio
        prices.loc[before, 'volume'] = prices.loc[before, 'volume'] / ratio
    return prices


def clean_prices(symbol, folder):
    """Read a stock's raw prices and return them clean, indexed by date."""
    prices = pd.read_csv(f'{folder}/{symbol}.SR.csv', parse_dates=['date'], index_col='date')
    prices.columns = prices.columns.str.lower()
    prices['volume'] = prices['volume'].astype(float)
    prices = prices.loc[START:]
    prices = prices[prices['volume'] > 0]
    prices = prices[prices['close'].notna()]
    prices = remove_wrong_periods(prices, symbol)
    prices = remove_wrong_prices(prices)
    prices = adjust_share_changes(prices, symbol)
    previous_close = prices['close'].shift(1).fillna(prices['close'])
    higher_close = np.maximum(previous_close, prices['close'])
    lower_close = np.minimum(previous_close, prices['close'])
    prices['open'] = prices['open'].fillna(previous_close)
    prices['high'] = prices['high'].fillna(higher_close)
    prices['low'] = prices['low'].fillna(lower_close)
    return prices[PRICES + ['volume']]


def last_year(prices, name):
    """Return the last year of a stock's prices, rounded, with the stock's name."""
    year_ago = prices.index[-1] - pd.DateOffset(years=1)
    recent = prices[prices.index > year_ago].round(2)
    recent.insert(0, 'ticker', name)
    return recent


parser = argparse.ArgumentParser(description='Clean the raw prices of every stock.')
parser.add_argument('--raw', default='data/prices', help='folder with the raw prices (default: data/prices)')
parser.add_argument('--out', default='data/clean', help='folder for the clean prices (default: data/clean)')
args = parser.parse_args()
raw_folder = os.path.join(ROOT, args.raw)
clean_folder = os.path.join(ROOT, args.out)
os.makedirs(clean_folder, exist_ok=True)

recent_prices = []
for name in STOCKS:
    symbol = STOCKS[name]
    if not os.path.exists(f'{raw_folder}/{symbol}.SR.csv'):
        print(name, 'skipped: no raw prices')
        continue
    prices = clean_prices(symbol, raw_folder)
    prices.to_csv(f'{clean_folder}/{symbol}.csv')
    recent_prices.append(last_year(prices, name))
    print(name, len(prices), 'days, up to', prices.index[-1].date())

pd.concat(recent_prices).to_csv(f'{ROOT}/data/recent_prices.csv')
