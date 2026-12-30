"""Settings and functions shared by the pipeline scripts."""
import os
import numpy as np
import pandas as pd
import pandas_ta_classic  # noqa: F401

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

stock_list = pd.read_csv(f'{ROOT}/data/tasi_symbols.csv', index_col='name')
STOCKS = stock_list['code'].to_dict()

SHARE_CHANGES = {1213: ['2021-11-07', '2023-12-11', '2026-08-17'], 2001: ['2026-07-30'], 2110: ['2018-04-03'],
                 2130: ['2025-11-02'], 2160: ['2024-02-12'], 2210: ['2017-05-16'], 2360: ['2026-06-15'],
                 4007: ['2014-07-22', '2015-04-16'], 4070: ['2021-07-15'], 4160: ['2024-06-03'], 4323: ['2024-05-01'],
                 6012: ['2021-07-14'], 6020: ['2017-02-14'], 7030: ['2015-03-05', '2018-05-07'], 7040: ['2017-04-11'],
                 8050: ['2024-12-03'], 8120: ['2017-05-23'], 8160: ['2016-08-03'], 8180: ['2024-06-23'],
                 8310: ['2017-02-20', '2019-01-29', '2022-05-30'], 8311: ['2016-10-19']}

WRONG_PERIODS = {1201: ['2024-02-07', '2024-02-13'],
                 1213: ['2026-07-13', '2026-07-14'],
                 1301: ['2020-09-16', '2020-09-17'],
                 2370: ['2013-08-28', '2013-09-02'],
                 6050: ['2026-08-25', '2026-09-02']}

PRICES = ['open', 'high', 'low', 'close']
INDICATORS = ['alma', 'decay', 'dema', 'ema', 'fwma', 'hma', 'hl2', 'hlc3', 'hwma', 'jma', 'kama', 'linreg', 'median',
              'midpoint', 'midprice', 'pwma', 'quantile', 'rma', 'sinwma', 'sma', 'ssf', 'swma', 't3', 'tema', 'trima',
              'vwap', 'vwma', 'wcp', 'wma', 'zlma']

START = '2013-06-29'
MAX_DAILY_MOVE = 0.105
WINDOW = 5
HORIZON = 5

MODELS = {'B': ['B'],
          'G': ['G'],
          'L': ['L'],
          'AVG(B,G,L)': ['B', 'G', 'L'],
          'AVG(B,G)': ['B', 'G'],
          'AVG(B,L)': ['B', 'L'],
          'AVG(G,L)': ['G', 'L']}


def remove_wrong_periods(prices, symbol):
    """Remove the periods of several days in which Yahoo's prices are wrong."""
    if symbol not in WRONG_PERIODS:
        return prices
    first_day, last_day = WRONG_PERIODS[symbol]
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
    if symbol not in SHARE_CHANGES:
        return prices
    for date in SHARE_CHANGES[symbol]:
        before = prices.index < date
        after = prices.index >= date
        last_close_before = prices.loc[before, 'close'].iloc[-1]
        first_close_after = prices.loc[after, 'close'].iloc[0]
        ratio = first_close_after / last_close_before
        prices.loc[before, PRICES] = prices.loc[before, PRICES] * ratio
        prices.loc[before, 'volume'] = prices.loc[before, 'volume'] / ratio
    return prices


def load_prices(symbol, folder):
    """Return a stock's clean daily prices, indexed by date."""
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
    return prices


def compute_indicators(prices):
    """Return the 34 features (4 prices and 30 indicators) for every day that has all of them."""
    columns = [prices[PRICES]]
    for name in INDICATORS:
        indicator = prices.ta(kind=name, length=5)
        columns.append(indicator)
    features = pd.concat(columns, axis=1)
    features.columns = features.columns.str.lower()
    features = features.replace([np.inf, -np.inf], np.nan)
    return features.dropna()


def version_in_use(name, results):
    """Return the version a stock uses: 'original' until a retrained version replaces it."""
    path = f'{results}/versions/in_use.csv'
    if not os.path.exists(path):
        return 'original'
    in_use = pd.read_csv(path, index_col='ticker')
    if name not in in_use.index:
        return 'original'
    return in_use.loc[name, 'version']


def model_folder(name, version, results):
    """Return the folder that holds a stock's models in the given version."""
    if version == 'original':
        return f'{results}/models/{name}'
    return f'{results}/versions/{version}/models/{name}'
