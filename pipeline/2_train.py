#!/usr/bin/env python3
"""Step 2: train the three base models of each ticker and save models, metrics and test forecasts.

Per ticker: 34 indicators, chronological split, train-only scalers, 5x34 windows -> next 5 closes.
Candidates: BiRNN, GRU and LSTM (B, G, L) and the four averages of them. Only B, G and L are trained;
the averages are the mean of their forecasts. The stacking ensembles and baselines of R3 are not
candidates and are left to pipeline_yahoo.py. Writes <out>/<TICKER>_{val,test}.csv, _preds.npz and models/<TICKER>/.
"""
import os, json, argparse, warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import joblib
import numpy as np
import pandas as pd
import pandas_ta_classic  # noqa: F401  registers the DataFrame.ta accessor
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')
tf.config.experimental.enable_op_determinism()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYMBOLS = {'ADC': 2140, 'ALRAJHI': 1120, 'EMAAR EC': 4220, 'FITAIHI': 4180, 'GACO': 6020,
           'SARCO': 2030, 'SEC': 5110, 'SPIMACO': 2070, 'STC': 7010, 'TASNEE': 2060}
FEATURES = ['open', 'high', 'low', 'close',
    'alma_5_6.0_0.85', 'ldecay_5', 'dema_5', 'ema_5', 'fwma_5', 'hma_5', 'hl2', 'hlc3',
    'hwma_0.2_0.1_0.1', 'jma_5_0', 'kama_5_2_30', 'lr_5', 'median_5', 'midpoint_5',
    'midprice_5', 'pwma_5', 'qtl_5_0.5', 'rma_5', 'sinwma_5', 'sma_5', 'ssf_5_2',
    'swma_5', 't3_5_0.7', 'tema_5', 'trima_5', 'vwap_d', 'vwma_5', 'wcp', 'wma_5', 'zl_ema_5']
# Yahoo's Saudi history is only clean after the 2013-06-29 weekend change (Thu-Fri -> Fri-Sat)
START, TRAIN_END, VAL, TEST_START = '2013-06-29', '2022-12-31', ('2023-01-01', '2023-12-31'), '2024-01-01'
# Corporate actions Yahoo has no split record for: symbol -> [(effective date, ratio)]
MISSING_SPLITS = {6020: [('2017-02-14', 0.6)]}   # GACO 10:6 capital reduction
CHOSEN = {'B': ('BiRNN', 128), 'G': ('GRU', 16), 'L': ('LSTM', 16)}   # validation sweep, see findings.md
COMBOS = {'B,G,L': [0, 1, 2], 'B,G': [0, 1], 'B,L': [0, 2], 'G,L': [1, 2]}
W, H, EPOCHS, SEED = 5, 5, 1000, 42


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
    # All indicators are computed, as in the feature-selection step, so every column is identical to it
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


def windows(X, y):
    n = len(X) - W - H + 1
    return np.stack([X[i:i + W] for i in range(n)]), np.stack([y[i + W:i + W + H] for i in range(n)])


def build_model(arch, units):
    layer = {'GRU': lambda: keras.layers.GRU(units, activation='relu'),
             'LSTM': lambda: keras.layers.LSTM(units, activation='relu'),
             'BiRNN': lambda: keras.layers.Bidirectional(keras.layers.SimpleRNN(units, activation='relu'))}[arch]()
    model = keras.Sequential([keras.Input(shape=(W, len(FEATURES))), layer, keras.layers.Dense(H)])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss='mse')
    return model


def train(arch, units, Xtr, ytr, Xva, yva):
    keras.utils.set_random_seed(SEED)
    stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
    model = build_model(arch, units)
    hist = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=EPOCHS, batch_size=int(0.1 * len(Xtr)),
                     shuffle=True, callbacks=[stop], verbose=0)
    print(f'{arch} {units:<10d} epochs {len(hist.history["loss"]):4d}  val {min(hist.history["val_loss"]):.6f}')
    return model


def naive_pred(Xw):
    """Last close repeated. Not a candidate: step 3 uses it only to report the test skill."""
    ci = FEATURES.index('close')
    return np.repeat(Xw[:, -1, ci:ci + 1], H, axis=1)


def metrics(p, t):
    e = p - t
    return {'MAE': np.mean(np.abs(e)), 'MSE': np.mean(e ** 2), 'RMSE': np.sqrt(np.mean(e ** 2)),
            'MRE': np.mean(np.abs(e) / np.abs(t))}


def run_ticker(name, sym, data, out):
    keras.backend.clear_session()      # free memory from the previous ticker
    X = features(load_ticker(sym, data))
    train_X, val_X, test_X = X.loc[:TRAIN_END], X.loc[VAL[0]:VAL[1]], X.loc[TEST_START:]
    xs = StandardScaler().fit(train_X[FEATURES])
    ys = StandardScaler().fit(train_X[['close']])
    (Xwtr, ywtr), (Xwva, ywva), (Xwte, ywte) = [windows(xs.transform(p[FEATURES]), ys.transform(p[['close']]).ravel())
                                                for p in (train_X, val_X, test_X)]

    # The seven candidates: three base models and four averages of their forecasts
    base = {k: train(a, u, Xwtr, ywtr, Xwva, ywva) for k, (a, u) in CHOSEN.items()}
    pv = {k: m.predict(Xwva, verbose=0) for k, m in base.items()}
    pt = {k: m.predict(Xwte, verbose=0) for k, m in base.items()}
    for p in (pv, pt):
        for combo, cols in COMBOS.items():
            p[f'AVG({combo})'] = sum(p['BGL'[c]] for c in cols) / len(cols)
    pv['Naive'], pt['Naive'] = naive_pred(Xwva), naive_pred(Xwte)

    # Metrics and forecasts are in SAR
    sar = lambda a: ys.inverse_transform(a.reshape(-1, 1)).reshape(a.shape)
    yva_sar, yte_sar = sar(ywva), sar(ywte)
    pt_sar = {k: sar(p) for k, p in pt.items()}
    pd.DataFrame({k: metrics(sar(p), yva_sar) for k, p in pv.items()}).T.to_csv(f'{out}/{name}_val.csv')
    pd.DataFrame({k: metrics(p, yte_sar) for k, p in pt_sar.items()}).T.to_csv(f'{out}/{name}_test.csv')

    d = f'{out}/models/{name}'
    os.makedirs(d, exist_ok=True)
    for k, m in base.items():
        m.save(f'{d}/{k}.keras')
    joblib.dump(xs, f'{d}/x_scaler.joblib')
    joblib.dump(ys, f'{d}/y_scaler.joblib')
    config = {'symbol': sym, 'features': FEATURES, 'chosen': CHOSEN, 'w': W, 'h': H, 'start': START,
              'train_end': TRAIN_END, 'val': VAL, 'test': (TEST_START, str(X.index[-1].date())),
              'last_date': str(X.index[-1].date()), 'trained': str(pd.Timestamp.now().date()), 'seed': SEED}
    with open(f'{d}/config.json', 'w') as f:
        json.dump(config, f, indent=2)
    np.savez(f'{out}/{name}_preds.npz', y_true=yte_sar, **pt_sar)   # written last: marks the ticker done


ap = argparse.ArgumentParser(description='Train the three base models per ticker.')
ap.add_argument('--tickers', nargs='+', default=list(SYMBOLS), choices=list(SYMBOLS), metavar='NAME',
                help='trading names (default: the ten paper tickers)')
ap.add_argument('--data', default='data/prices', help='price CSVs from step 1 (default: data/prices/)')
ap.add_argument('--out', default='results_pipeline', help='results folder (default: results_pipeline/)')
args = ap.parse_args()
data, out = os.path.join(ROOT, args.data), os.path.join(ROOT, args.out)
os.makedirs(out, exist_ok=True)

for name in args.tickers:
    if os.path.exists(f'{out}/{name}_preds.npz'):
        continue
    print('=' * 20, name)
    run_ticker(name, SYMBOLS[name], data, out)