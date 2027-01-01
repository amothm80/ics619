#!/usr/bin/env python3
"""Clean the raw prices of every stock.

Writes the clean prices to data/clean/<symbol>.csv, for training and forecasting, and the last year of all stocks to
data/recent_prices.csv, for the chart in the app. Share changes that Yahoo missed are read from data/share_changes.csv,
and new ones above 30% are added to it. Everything that needs a manual check is logged in data/price_checks.csv.
"""
import argparse
import os
import numpy as np
import pandas as pd
from common import PRICES, ROOT, START, STOCKS

# Share changes that Yahoo missed.
# When a company changes its number of shares, its price moves to a new level, for example from 9.55 to 15.85.
# Yahoo normally rescales the older prices to the new level. For the stocks in this file it did not, so we do it here.
# Each line is a stock's symbol and the first day at the new level. The ratio is calculated from the prices.
SHARE_CHANGES_FILE = f'{ROOT}/data/share_changes.csv'

# Wrong prices that last several days.
# On these days Yahoo shows a price on a different scale, for example 64.20, then about 19 for a week, then 65.70.
# The days are removed. Each line is a stock's symbol, the first wrong day and the last wrong day. Added by hand only.
WRONG_PRICES_FILE = f'{ROOT}/data/wrong_prices.csv'

# Log of the corrections and unusual moves of the last days, to be verified by hand.
CHECKS_FILE = f'{ROOT}/data/price_checks.csv'

# Largest move in one day that can be real: the market's limit of 10%, plus 0.5% for rounding.
MAX_DAILY_MOVE = 0.105

# A move above this is treated as a share change that Yahoo missed.
MIN_SHARE_CHANGE = 0.30

# Only the last days are checked. Older prices were already checked by hand.
CHECK_DAYS = 10


def add_line(path, values):
    """Add a line to a CSV file."""
    with open(path, 'a') as file:
        file.write(','.join(values) + '\n')


def log_check(name, symbol, date, move, action):
    """Add a line to the log for a manual check. Return False if it is already there."""
    checks = pd.read_csv(CHECKS_FILE)
    same = (checks['symbol'] == symbol) & (checks['date'] == date) & (checks['action'] == action)
    if same.any():
        return False
    print(f'CHECK {name}: {move:+.1%} on {date}, {action}')
    add_line(CHECKS_FILE, [name, str(symbol), date, f'{move:+.1%}', action, ''])
    return True


def remove_wrong_periods(prices, symbol):
    """Remove the periods of several days in which Yahoo's prices are wrong."""
    periods = pd.read_csv(WRONG_PRICES_FILE)
    periods = periods[periods['symbol'] == symbol]
    for first_day, last_day in zip(periods['first_day'], periods['last_day']):
        wrong = (prices.index >= first_day) & (prices.index <= last_day)
        prices = prices[~wrong]
    return prices


def remove_wrong_prices(prices, name, symbol):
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
    for day in prices.index[-CHECK_DAYS:]:
        if wrong[day]:
            move = close[day] / yesterday[day] - 1
            log_check(name, symbol, str(day.date()), move, 'wrong price removed')
    return prices[~wrong]


def adjust_share_changes(prices, symbol):
    """Rescale the prices before each share change to the price level after it."""
    changes = pd.read_csv(SHARE_CHANGES_FILE)
    dates = changes.loc[changes['symbol'] == symbol, 'date']
    for date in dates:
        before = prices.index < date
        after = prices.index >= date
        last_close_before = prices.loc[before, 'close'].iloc[-1]
        first_close_after = prices.loc[after, 'close'].iloc[0]
        ratio = first_close_after / last_close_before
        already_rescaled = abs(ratio - 1) <= MAX_DAILY_MOVE
        if already_rescaled:
            continue
        prices.loc[before, PRICES] = prices.loc[before, PRICES] * ratio
        prices.loc[before, 'volume'] = prices.loc[before, 'volume'] / ratio
    return prices


def check_last_days(prices, name, symbol):
    """Log the moves above the daily limit, and add those above 30% to the share changes."""
    moves = prices['close'].pct_change().tail(CHECK_DAYS)
    for day in moves.index:
        move = moves[day]
        date = str(day.date())
        if abs(move) > MIN_SHARE_CHANGE:
            is_new = log_check(name, symbol, date, move, 'share change added')
            if is_new:
                add_line(SHARE_CHANGES_FILE, [str(symbol), date, 'detected'])
        elif abs(move) > MAX_DAILY_MOVE:
            log_check(name, symbol, date, move, 'not changed: please check')


def clean_prices(name, symbol, folder):
    """Read a stock's raw prices and return them clean, indexed by date."""
    prices = pd.read_csv(f'{folder}/{symbol}.SR.csv', parse_dates=['date'], index_col='date')
    prices.columns = prices.columns.str.lower()
    prices['volume'] = prices['volume'].astype(float)
    prices = prices.loc[START:]
    prices = prices[prices['volume'] > 0]
    prices = prices[prices['close'].notna()]
    prices = remove_wrong_periods(prices, symbol)
    prices = remove_wrong_prices(prices, name, symbol)
    prices = adjust_share_changes(prices, symbol)
    check_last_days(prices, name, symbol)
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
    prices = clean_prices(name, symbol, raw_folder)
    prices.to_csv(f'{clean_folder}/{symbol}.csv')
    recent_prices.append(last_year(prices, name))
    print(name, len(prices), 'days, up to', prices.index[-1].date())

pd.concat(recent_prices).to_csv(f'{ROOT}/data/recent_prices.csv')
