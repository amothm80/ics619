"""Settings and functions shared by the pipeline scripts."""
import os
import numpy as np
import pandas as pd
import pandas_ta_classic  # noqa: F401

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

stock_list = pd.read_csv(f'{ROOT}/data/tasi_symbols.csv', index_col='name')
STOCKS = stock_list['code'].to_dict()

PRICES = ['open', 'high', 'low', 'close']
INDICATORS = ['alma', 'decay', 'dema', 'ema', 'fwma', 'hma', 'hl2', 'hlc3', 'hwma', 'jma', 'kama', 'linreg', 'median',
              'midpoint', 'midprice', 'pwma', 'quantile', 'rma', 'sinwma', 'sma', 'ssf', 'swma', 't3', 'tema', 'trima',
              'vwap', 'vwma', 'wcp', 'wma', 'zlma']

START = '2013-06-29'
WINDOW = 5
HORIZON = 5

MODELS = {'B': ['B'],
          'G': ['G'],
          'L': ['L'],
          'AVG(B,G,L)': ['B', 'G', 'L'],
          'AVG(B,G)': ['B', 'G'],
          'AVG(B,L)': ['B', 'L'],
          'AVG(G,L)': ['G', 'L']}


def load_prices(symbol, folder):
    """Return a stock's clean daily prices, indexed by date."""
    path = f'{folder}/{symbol}.csv'
    return pd.read_csv(path, parse_dates=['date'], index_col='date', float_precision='round_trip')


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
