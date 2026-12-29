#!/usr/bin/env python3
"""Step 4: forecast the next 5 closes for every ticker with the 7 candidates.

Reads data/prices/ (step 1), <results>/engines.csv (step 3) and each ticker's models (step 2).
Writes <results>/forecasts.csv: one row per ticker, engine and day ahead, with an 80% range
taken from that engine's errors on the test period. `chosen` marks the ticker's engine.
The engine's forecast comes from the version in <results>/versions/in_use.csv ('original' = the models of step 2).
"""
import os, argparse, warnings
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'   # inference is tiny; the GPU is reserved for training runs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import joblib
import numpy as np
import pandas as pd
import pandas_ta_classic  # noqa: F401  registers the DataFrame.ta accessor
from tensorflow import keras

warnings.filterwarnings('ignore')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES = ['open', 'high', 'low', 'close',
    'alma_5_6.0_0.85', 'ldecay_5', 'dema_5', 'ema_5', 'fwma_5', 'hma_5', 'hl2', 'hlc3',
    'hwma_0.2_0.1_0.1', 'jma_5_0', 'kama_5_2_30', 'lr_5', 'median_5', 'midpoint_5',
    'midprice_5', 'pwma_5', 'qtl_5_0.5', 'rma_5', 'sinwma_5', 'sma_5', 'ssf_5_2',
    'swma_5', 't3_5_0.7', 'tema_5', 'trima_5', 'vwap_d', 'vwma_5', 'wcp', 'wma_5', 'zl_ema_5']
# Yahoo's Saudi history is only clean after the 2013-06-29 weekend change (Thu-Fri -> Fri-Sat)
START = '2013-06-29'
# Corporate actions Yahoo has no split record for: symbol -> [(effective date, ratio)]
MISSING_SPLITS = {6020: [('2017-02-14', 0.6)]}   # GACO 10:6 capital reduction
COMBOS = {'B,G,L': [0, 1, 2], 'B,G': [0, 1], 'B,L': [0, 2], 'G,L': [1, 2]}
W, H = 5, 5


def load_ticker(sym, folder):
    df = pd.read_csv(f'{folder}/{sym}.SR.csv', parse_dates=['date'])
    df.columns = df.columns.str.lower()
    df['volume'] = df['volume'].astype(float)
    for day, ratio in MISSING_SPLITS.get(sym, []):
        before = df['date'] < day
        df.loc[before, ['open', 'high', 'low', 'close']] /= ratio
        df.loc[before, 'volume'] *= ratio
    df = df.drop_duplicates('date', keep='last').set_index('date').sort_index().loc[START:]
    # Zero-volume rows are Yahoo's holiday stubs; a missing close means the bar is not final
    df = df[(df['volume'] > 0) & df['close'].notna()].copy()
    prev = df['close'].shift(1).fillna(df['close'])
    df['open'] = df['open'].fillna(prev)
    df['high'] = df['high'].fillna(np.maximum(prev, df['close']))
    df['low'] = df['low'].fillna(np.minimum(prev, df['close']))
    df = df[['open', 'high', 'low', 'close', 'volume']]
    assert not df.isna().any().any()
    return df


def features(df):
    """The 34 selected indicators (length 5); warm-up rows dropped."""
    parts = [df]
    # All indicators are computed, as in training, so every column is identical to it
    for name in df.ta.indicators(as_list=True):
        try:
            out = getattr(df.ta, name)(length=5, lookahead=False)
        except Exception:      # some indicators reject these arguments; none of them is among the 34
            continue
        if out is None:
            continue
        if isinstance(out, pd.Series):
            out.name = out.name.lower()
        else:
            out.columns = out.columns.str.lower()
        parts.append(out)
    X = pd.concat(parts, axis=1)
    X = X.loc[:, ~X.columns.duplicated()]
    return X[FEATURES].replace([np.inf, -np.inf], np.nan).dropna()


ap = argparse.ArgumentParser(description='Forecast the next 5 closes per ticker with the 7 candidates.')
ap.add_argument('--results', default='results_pipeline', help='results folder from steps 2-3 (default: results_pipeline/)')
ap.add_argument('--data', default='data/prices', help='price CSVs from step 1 (default: data/prices/)')
args = ap.parse_args()
results, data = os.path.join(ROOT, args.results), os.path.join(ROOT, args.data)

def retrained_forecast(name, engine, version, X):
    """The next closes (SAR) from a retrained version of the ticker's engine."""
    d = f'{results}/versions/{version}/models/{name}'
    xs, ys = joblib.load(f'{d}/x_scaler.joblib'), joblib.load(f'{d}/y_scaler.joblib')
    Xw = xs.transform(X[FEATURES])[-W:][None]
    members = [k for k in 'BGL' if k in engine.replace('AVG', '')]
    pred = sum(keras.models.load_model(f'{d}/{k}.keras', compile=False).predict(Xw, verbose=0) for k in members) / len(members)
    return ys.inverse_transform(pred.reshape(-1, 1)).ravel()


path = f'{results}/versions/in_use.csv'
in_use = pd.read_csv(path).set_index('ticker')['version'].to_dict() if os.path.exists(path) else {}

rows = []
for t in pd.read_csv(f'{results}/engines.csv').itertuples():
    keras.backend.clear_session()
    d = f'{results}/models/{t.ticker}'
    load = lambda k: keras.models.load_model(f'{d}/{k}.keras', compile=False)
    xs, ys = joblib.load(f'{d}/x_scaler.joblib'), joblib.load(f'{d}/y_scaler.joblib')
    X = features(load_ticker(t.symbol, data))
    Xw = xs.transform(X[FEATURES])[-W:][None]

    base = np.stack([load(k).predict(Xw, verbose=0) for k in 'BGL'], axis=-1)   # (1, H, 3)
    out = {k: base[..., i] for i, k in enumerate('BGL')}
    for combo, cols in COMBOS.items():
        out[f'AVG({combo})'] = base[..., cols].mean(axis=-1)

    # Tadawul trades Sunday to Thursday
    dates = pd.bdate_range(X.index[-1] + pd.Timedelta(days=1), periods=H, freq='C', weekmask='Sun Mon Tue Wed Thu')
    p = np.load(f'{results}/{t.ticker}_preds.npz')
    out = {k: ys.inverse_transform(f.reshape(-1, 1)).ravel() for k, f in out.items()}
    version = in_use.get(t.ticker, 'original')
    if version != 'original':
        out[t.engine] = retrained_forecast(t.ticker, t.engine, version, X)
    for k, f in out.items():
        lo, hi = np.quantile(p['y_true'] - p[k], [0.1, 0.9], axis=0)
        rows += [{'ticker': t.ticker, 'symbol': t.symbol, 'engine': k, 'chosen': k == t.engine,
                  'version': version if k == t.engine else 'original',
                  'last_date': X.index[-1].date(), 'last_close': X['close'].iloc[-1], 'day': i + 1,
                  'date': dates[i].date(), 'forecast': f[i], 'low': f[i] + lo[i], 'high': f[i] + hi[i]}
                 for i in range(H)]
    print(f'{t.ticker:10s} {X.index[-1].date()}  {t.engine:14s} ' + ' '.join(f'{v:.2f}' for v in out[t.engine]) + f'  ({version})')

pd.DataFrame(rows).to_csv(f'{results}/forecasts.csv', index=False)