#!/usr/bin/env python3
"""Step 2: train the three base models of each ticker and save models, metrics and test forecasts.

Per ticker: 34 indicators, chronological split, train-only scalers, 5x34 windows -> next 5 closes.
Candidates: BiRNN, GRU and LSTM (B, G, L) and the four averages of them. Only B, G and L are trained;
the averages are the mean of their forecasts. The stacking ensembles and baselines of R3 are not
candidates and are left to pipeline_yahoo.py. Writes <out>/<TICKER>_{val,test}.csv, _preds.npz and models/<TICKER>/.
Tickers with too little history are skipped. <out>/training_log.csv records each ticker's status, reason and time.
With --retrain, only each ticker's selected model is trained, on all data up to a year ago, with the last year for
validation. Each run is a new version, <out>/versions/<date of the latest prices>/, and older versions are kept.
<out>/versions/in_use.csv says which version each ticker uses ('original' = <out>/models). A new version is used only if it
beats the one in use on the validation year. To go back to an older version, change the ticker's version in that file.
"""
import os, json, time, argparse, warnings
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
# The ten paper tickers keep the names their models and results are saved under
PAPER = {'ADC': 2140, 'ALRAJHI': 1120, 'EMAAR EC': 4220, 'FITAIHI': 4180, 'GACO': 6020,
         'SARCO': 2030, 'SEC': 5110, 'SPIMACO': 2070, 'STC': 7010, 'TASNEE': 2060}
tasi = pd.read_csv(f'{ROOT}/data/tasi_symbols.csv')
SYMBOLS = PAPER | {name: code for name, code in zip(tasi['name'], tasi['code']) if code not in PAPER.values()}
FEATURES = ['open', 'high', 'low', 'close',
    'alma_5_6.0_0.85', 'ldecay_5', 'dema_5', 'ema_5', 'fwma_5', 'hma_5', 'hl2', 'hlc3',
    'hwma_0.2_0.1_0.1', 'jma_5_0', 'kama_5_2_30', 'lr_5', 'median_5', 'midpoint_5',
    'midprice_5', 'pwma_5', 'qtl_5_0.5', 'rma_5', 'sinwma_5', 'sma_5', 'ssf_5_2',
    'swma_5', 't3_5_0.7', 'tema_5', 'trima_5', 'vwap_d', 'vwma_5', 'wcp', 'wma_5', 'zl_ema_5']
# Yahoo's Saudi history is only clean after the 2013-06-29 weekend change (Thu-Fri -> Fri-Sat)
START, TRAIN_END, VAL, TEST_START = '2013-06-29', '2022-12-31', ('2023-01-01', '2023-12-31'), '2024-01-01'
# Corporate actions Yahoo has no split record for: symbol -> [(effective date, ratio)]
MISSING_SPLITS = {6020: [('2017-02-14', 0.6)]}   # GACO 10:6 capital reduction
# Errors in Yahoo's prices, found by looking for moves that the 10% daily limit rules out (28 Dec 2026)
# Wrong for a few days, then back to normal: these days are removed. code -> [(first, last)]
BAD_DAYS = {1020: [('2018-03-14', '2018-03-14')], 1201: [('2016-09-22', '2016-09-22')],
            1211: [('2023-06-08', '2023-06-08')], 1213: [('2026-07-13', '2026-07-14')],
            1301: [('2020-09-16', '2020-09-17')], 4001: [('2018-03-14', '2018-03-14')],
            6050: [('2026-08-25', '2026-09-02'), ('2026-09-20', '2026-09-20')],
            7040: [('2022-01-23', '2022-01-23')], 8010: [('2026-09-06', '2026-09-06')]}
# Capital changes Yahoo did not adjust for: earlier prices are rescaled to remove the jump. code -> [first day after]
JUMPS = {1201: ['2024-02-07'], 1213: ['2021-11-07', '2023-12-11', '2026-08-17'], 2001: ['2026-07-30'],
         2130: ['2025-11-02'], 2160: ['2024-02-12'], 2210: ['2017-05-16'], 2370: ['2013-09-03'],
         4007: ['2014-07-22', '2015-04-16'], 4070: ['2021-07-15'], 7030: ['2015-03-05', '2018-05-07'],
         7040: ['2017-04-11'], 8120: ['2017-05-23'], 8160: ['2016-08-03'], 8180: ['2024-06-23'],
         8310: ['2017-02-20', '2019-01-29', '2022-05-30'], 8311: ['2016-10-19']}
MIN_TRAIN, MIN_VAL = 500, 200      # days a ticker needs, about 2 years and most of 2023
CHOSEN = {'B': ('BiRNN', 128), 'G': ('GRU', 16), 'L': ('LSTM', 16)}   # validation sweep, see findings.md
COMBOS = {'B,G,L': [0, 1, 2], 'B,G': [0, 1], 'B,L': [0, 2], 'G,L': [1, 2]}
W, H, EPOCHS, SEED = 5, 5, 1000, 42


def fix_prices(df, sym):
    """df: one ticker's traded days, indexed by date, with open, high, low, close and volume."""
    for first, last in BAD_DAYS.get(sym, []):
        df = df[(df.index < first) | (df.index > last)].copy()
    for day in JUMPS.get(sym, []):
        before = df.index < day
        ratio = df.loc[~before, 'close'].iloc[0] / df.loc[before, 'close'].iloc[-1]
        if 0.8 < ratio < 1.24:      # Yahoo has corrected it since
            continue
        df.loc[before, ['open', 'high', 'low', 'close']] *= ratio
        df.loc[before, 'volume'] /= ratio
    return df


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
    df = fix_prices(df, sym)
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
    """Train and save one ticker. Returns the reason if it is skipped."""
    keras.backend.clear_session()      # free memory from the previous ticker
    X = features(load_ticker(sym, data))
    train_X, val_X, test_X = X.loc[:TRAIN_END], X.loc[VAL[0]:VAL[1]], X.loc[TEST_START:]
    if len(train_X) < MIN_TRAIN or len(val_X) < MIN_VAL:
        return f'too little history: {len(train_X)} training and {len(val_X)} validation days'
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


def retrain_ticker(name, sym, engine, data, current, new):
    """Train the selected model on data up to a year ago and compare it with the one in use on the last year.

    current, new: folders of the version in use and of the new version."""
    keras.backend.clear_session()
    members = [k for k in 'BGL' if k in engine.replace('AVG', '')]      # the networks of the selected model
    X = features(load_ticker(sym, data))
    cut = X.index[-1] - pd.DateOffset(years=1)
    train_X, val_X = X[X.index <= cut], X[X.index > cut]

    def prepare(part, xs, ys):
        return windows(xs.transform(part[FEATURES]), ys.transform(part[['close']]).ravel())

    def rmse(models, xs, ys):
        Xw, yw = prepare(val_X, xs, ys)
        pred = sum(m.predict(Xw, verbose=0) for m in models) / len(models)
        return np.sqrt(np.mean((pred - yw) ** 2)) * ys.scale_[0]      # SAR

    xs, ys = StandardScaler().fit(train_X[FEATURES]), StandardScaler().fit(train_X[['close']])
    nets = {k: train(*CHOSEN[k], *prepare(train_X, xs, ys), *prepare(val_X, xs, ys)) for k in members}

    d = f'{current}/models/{name}'
    old = rmse([keras.models.load_model(f'{d}/{k}.keras', compile=False) for k in members],
               joblib.load(f'{d}/x_scaler.joblib'), joblib.load(f'{d}/y_scaler.joblib'))
    row = {'ticker': name, 'symbol': sym, 'model': engine, 'train_end': str(train_X.index[-1].date()),
           'val_end': str(val_X.index[-1].date()), 'current_rmse': old, 'retrained_rmse': rmse(nets.values(), xs, ys)}
    row['use'] = 'retrained' if row['retrained_rmse'] < old else 'current'

    d = f'{new}/models/{name}'
    os.makedirs(d, exist_ok=True)
    for k, m in nets.items():
        m.save(f'{d}/{k}.keras')
    joblib.dump(xs, f'{d}/x_scaler.joblib')
    joblib.dump(ys, f'{d}/y_scaler.joblib')
    with open(f'{d}/config.json', 'w') as f:
        json.dump({**row, 'features': FEATURES, 'w': W, 'h': H, 'start': START, 'seed': SEED,
                   'trained': str(pd.Timestamp.now().date())}, f, indent=2)
    return row


ap = argparse.ArgumentParser(description='Train the three base models per ticker.')
ap.add_argument('--tickers', nargs='+', default=list(PAPER), choices=[*SYMBOLS, 'all'], metavar='NAME',
                help="trading names, or 'all' for every ticker in data/tasi_symbols.csv (default: the ten paper tickers)")
ap.add_argument('--data', default='data/prices', help='price CSVs from step 1 (default: data/prices/)')
ap.add_argument('--out', default='results_pipeline', help='results folder (default: results_pipeline/)')
ap.add_argument('--retrain', action='store_true', help="retrain each ticker's selected model on recent data, as a new version in <out>/versions/")
args = ap.parse_args()
data, out = os.path.join(ROOT, args.data), os.path.join(ROOT, args.out)
os.makedirs(out, exist_ok=True)

if args.retrain:
    versions = f'{out}/versions'
    engines = pd.read_csv(f'{out}/engines.csv').set_index('ticker')
    version = str(max(load_ticker(s, data).index[-1] for s in engines['symbol']).date())      # date of the latest prices
    new, path, use_path = f'{versions}/{version}', f'{versions}/{version}/retrain.csv', f'{versions}/in_use.csv'
    os.makedirs(new, exist_ok=True)
    rows = pd.read_csv(path).to_dict('records') if os.path.exists(path) else []
    in_use = pd.read_csv(use_path).set_index('ticker')['version'].to_dict() if os.path.exists(use_path) else {}
    for name in engines.index if 'all' in args.tickers else args.tickers:
        if any(r['ticker'] == name for r in rows):
            continue      # already in this version
        old = in_use.get(name, 'original')
        current = out if old == 'original' else f'{versions}/{old}'
        print('=' * 20, name)
        try:
            row = retrain_ticker(name, SYMBOLS[name], engines.at[name, 'engine'], data, current, new)
        except Exception as e:      # carry on with the rest; a rerun retries this ticker
            print(f'failed: {type(e).__name__}: {e}')
            continue
        rows.append({**row, 'compared_with': old})
        pd.DataFrame(rows).to_csv(path, index=False)
        in_use[name] = version if row['use'] == 'retrained' else old
        pd.DataFrame(in_use.items(), columns=['ticker', 'version']).to_csv(use_path, index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    raise SystemExit

log_path = f'{out}/training_log.csv'
log = pd.read_csv(log_path).to_dict('records') if os.path.exists(log_path) else []

for name in SYMBOLS if 'all' in args.tickers else args.tickers:
    if os.path.exists(f'{out}/{name}_preds.npz'):
        continue
    print('=' * 20, name)
    start = time.time()
    try:
        reason = run_ticker(name, SYMBOLS[name], data, out)
        status = 'skipped' if reason else 'trained'
    except Exception as e:      # an overnight batch: note the failure, carry on, and retry it on the next run
        status, reason = 'failed', f'{type(e).__name__}: {e}'
    if reason:
        print(f'{status}: {reason}')
    log = [r for r in log if r['ticker'] != name]      # a retry replaces the earlier entry
    log.append({'ticker': name, 'symbol': SYMBOLS[name], 'status': status, 'reason': reason,
                'minutes': round((time.time() - start) / 60, 1), 'finished': f'{pd.Timestamp.now():%Y-%m-%d %H:%M}'})
    pd.DataFrame(log).to_csv(log_path, index=False)

if log:
    print(pd.DataFrame(log)['status'].value_counts().to_string())
