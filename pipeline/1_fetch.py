#!/usr/bin/env python3
"""Step 1: download each ticker's daily Yahoo history into data/prices/<symbol>.SR.csv."""
import os, sys, argparse
import pandas as pd
import yfinance as yf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The ten paper tickers keep the names their models and results are saved under
PAPER = {'ADC': 2140, 'ALRAJHI': 1120, 'EMAAR EC': 4220, 'FITAIHI': 4180, 'GACO': 6020,
         'SARCO': 2030, 'SEC': 5110, 'SPIMACO': 2070, 'STC': 7010, 'TASNEE': 2060}
tasi = pd.read_csv(f'{ROOT}/data/tasi_symbols.csv')
SYMBOLS = PAPER | {name: code for name, code in zip(tasi['name'], tasi['code']) if code not in PAPER.values()}

ap = argparse.ArgumentParser(description='Download daily Yahoo prices for each ticker.')
ap.add_argument('--tickers', nargs='+', default=list(PAPER), choices=[*SYMBOLS, 'all'], metavar='NAME',
                help="trading names, or 'all' for every ticker in data/tasi_symbols.csv (default: the ten paper tickers)")
ap.add_argument('--out', default=f'{ROOT}/data/prices', help='folder for the CSVs (default: data/prices/)')
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

now = pd.Timestamp.now(tz='Asia/Riyadh')
today = now.normalize().tz_localize(None)
failed = []
for name in SYMBOLS if 'all' in args.tickers else args.tickers:
    sym = SYMBOLS[name]
    try:
        ticker = yf.Ticker(f'{sym}.SR')
        df = ticker.history(period='max', auto_adjust=False)
        if df.empty:
            raise RuntimeError('Yahoo returned no data')
        df.index = df.index.tz_localize(None).normalize().rename('date')
        # Until the closing auction is over, today's bar holds the live price, not a close
        if now.hour < 16:
            df = df[df.index < today]
        # Yahoo publishes the last session's close late; fast_info already has it
        filled = pd.isna(df['Close'].iloc[-1])
        if filled:
            df.loc[df.index[-1], ['Close', 'Adj Close']] = ticker.fast_info['last_price']
    except Exception as e:      # Yahoo is the external boundary: report and carry on with the rest
        failed.append(name)
        print(f'{name:10s} FAILED: {e}')
        continue
    df.to_csv(f'{args.out}/{sym}.SR.csv')
    note = '  (close from fast_info)' if filled else ''
    print(f'{name:10s} {df.index[-1].date()}  {df["Close"].iloc[-1]:.2f}{note}')

if failed:
    sys.exit(f'Failed ({len(failed)}): {failed}')