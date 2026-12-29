#!/usr/bin/env python3
"""Step 1: download each stock's daily Yahoo prices into data/prices/<symbol>.SR.csv."""
import argparse
import os
import sys
import pandas as pd
import yfinance as yf
from common import ROOT, STOCKS


def download_prices(symbol):
    """Return a stock's daily prices up to the latest trading day."""
    stock = yf.Ticker(f'{symbol}.SR')
    prices = stock.history(period='max', auto_adjust=False)
    prices.index = prices.index.tz_localize(None).normalize()
    prices.index.name = 'date'
    last_day = prices.index[-1]
    if pd.isna(prices.loc[last_day, 'Close']):
        latest_price = stock.fast_info['last_price']
        prices.loc[last_day, 'Close'] = latest_price
        prices.loc[last_day, 'Adj Close'] = latest_price
    return prices


parser = argparse.ArgumentParser(description='Download the daily prices of each stock.')
parser.add_argument('--tickers', nargs='+', default=list(STOCKS), choices=list(STOCKS), metavar='NAME',
                    help='trading names (default: all ten stocks)')
parser.add_argument('--out', default='data/prices', help='folder for the price files (default: data/prices)')
args = parser.parse_args()
prices_folder = os.path.join(ROOT, args.out)
os.makedirs(prices_folder, exist_ok=True)

failed = []
for name in args.tickers:
    symbol = STOCKS[name]
    try:
        prices = download_prices(symbol)
        prices.to_csv(f'{prices_folder}/{symbol}.SR.csv')
        print(name, prices.index[-1].date(), round(prices['Close'].iloc[-1], 2))
    except Exception as error:
        failed.append(name)
        print(name, 'FAILED:', error)

if failed:
    sys.exit(f'Failed: {failed}')
