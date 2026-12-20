#!/usr/bin/env python3
"""Step 2: train the paper's models for each ticker and save models, metrics and test forecasts.

Per ticker: 34 indicators, chronological split, train-only scalers, 5x34 windows -> next 5 closes.
Models: BiRNN/GRU/LSTM (B, G, L), 4 averages, 12 stacking ensembles trained on rolling-origin
out-of-fold predictions, and the baselines (Naive, RW drift, ARIMA, the paper's RW and ARIMA,
XGBoost, GRU-256). Writes <out>/<TICKER>_{val,test,winloss}.csv, _preds.npz and models/<TICKER>/.
"""
import os, json, argparse, warnings
from itertools import combinations
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import joblib
import numpy as np
import pandas as pd
import pandas_ta_classic  # noqa: F401  registers the DataFrame.ta accessor
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.multitest import multipletests
from scipy.stats import wilcoxon
from xgboost import XGBRegressor

warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')
tf.config.experimental.enable_op_determinism()

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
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
META = ['ANN', 'GRU', 'LSTM']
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


def build_meta(kind, n_base):
    body = {'ANN': lambda: [keras.layers.Flatten(), keras.layers.Dense(128, activation='relu'),
                            keras.layers.Dense(64, activation='relu'), keras.layers.Dense(32, activation='relu')],
            'GRU': lambda: [keras.layers.GRU(128, activation='relu')],
            'LSTM': lambda: [keras.layers.LSTM(128, activation='relu')]}[kind]()
    model = keras.Sequential([keras.Input(shape=(H, n_base)), *body, keras.layers.Dense(H)])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss='mse')
    return model


def fit(model, Xtr, ytr, Xva, yva, label):
    stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
    hist = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=EPOCHS, batch_size=int(0.1 * len(Xtr)),
                     shuffle=True, callbacks=[stop], verbose=0)
    print(f'{label:16s} epochs {len(hist.history["loss"]):4d}  val {min(hist.history["val_loss"]):.6f}')
    return model


def train(arch, units, Xtr, ytr, Xva, yva):
    keras.utils.set_random_seed(SEED)
    return fit(build_model(arch, units), Xtr, ytr, Xva, yva, f'{arch} {units}')


def oof_predictions(Xw, yw, n_blocks=5, first=0.4, n_es=250, gap=5):
    """Walk-forward out-of-fold base predictions over the training windows, for the meta-learners.

        |------ fit ------| gap |--- es ---| gap |-- block --|

    The first 40% is never predicted; the rest is cut into n_blocks blocks.
    """
    cuts = np.linspace(int(len(Xw) * first), len(Xw), n_blocks + 1).astype(int)
    X_meta, y_meta = [], []
    for start, end in zip(cuts[:-1], cuts[1:]):
        es = slice(start - gap - n_es, start - gap)
        fit_part = slice(0, es.start - gap)
        X_meta.append(np.stack([train(a, u, Xw[fit_part], yw[fit_part], Xw[es], yw[es]).predict(Xw[start:end], verbose=0)
                                for a, u in CHOSEN.values()], axis=-1))
        y_meta.append(yw[start:end])
    return np.concatenate(X_meta), np.concatenate(y_meta)


def naive_pred(Xw):
    ci = FEATURES.index('close')
    return np.repeat(Xw[:, -1, ci:ci + 1], H, axis=1)


def arima_pred(y_fit, y_target, order, y_between=np.empty(0)):
    full = ARIMA(y_fit, order=order).fit().apply(np.concatenate([y_fit, y_between, y_target]))
    offset = len(y_fit) + len(y_between)
    return np.array([full.get_prediction(start=offset + i + W, end=offset + i + W + H - 1, dynamic=True).predicted_mean
                     for i in range(len(y_target) - W - H + 1)])


def rw_paper_pred(Xw):
    """Authors' random walk: drift = mean change over the window's last 5 closes."""
    c = Xw[:, :, FEATURES.index('close')]
    return c[:, -1:] + np.diff(c, axis=1).mean(axis=1, keepdims=True) * np.arange(1, H + 1)


def arima_paper_pred(y_fit, n):
    """Authors' ARIMA: one forecast from the end of train, repeated for every window."""
    return np.tile(ARIMA(y_fit, order=(5, 1, 0)).fit().forecast(H), (n, 1))


def metrics(p, t):
    e = p - t
    return {'MAE': np.mean(np.abs(e)), 'MSE': np.mean(e ** 2), 'RMSE': np.sqrt(np.mean(e ** 2)),
            'MRE': np.mean(np.abs(e) / np.abs(t))}


def win_loss(preds, y, alpha=0.05):
    """Pairwise Wilcoxon on RMSE over non-overlapping 5-day windows, Holm-corrected."""
    r = {k: np.sqrt(((p - y) ** 2).mean(axis=1))[::H] for k, p in preds.items()}
    pairs = list(combinations(r, 2))
    reject = multipletests([wilcoxon(r[a], r[b]).pvalue for a, b in pairs], alpha=alpha, method='holm')[0]
    score = {k: {'win': 0, 'loss': 0, 'tie': 0} for k in r}
    for (a, b), sig in zip(pairs, reject):
        if not sig:
            score[a]['tie'] += 1; score[b]['tie'] += 1
        elif np.median(r[a] - r[b]) < 0:
            score[a]['win'] += 1; score[b]['loss'] += 1
        else:
            score[b]['win'] += 1; score[a]['loss'] += 1
    df = pd.DataFrame(score).T
    df['win_rate'] = df['win'] / (df['win'] + df['loss']).replace(0, np.nan)
    return df.sort_values(['win', 'loss'], ascending=[False, True])


def run_ticker(name, sym, data, out):
    keras.backend.clear_session()      # free memory from the previous ticker
    X = features(load_ticker(sym, data))
    train_X, val_X, test_X = X.loc[:TRAIN_END], X.loc[VAL[0]:VAL[1]], X.loc[TEST_START:]
    xs = StandardScaler().fit(train_X[FEATURES])
    ys = StandardScaler().fit(train_X[['close']])
    (Xwtr, ywtr), (Xwva, ywva), (Xwte, ywte) = [windows(xs.transform(p[FEATURES]), ys.transform(p[['close']]).ravel())
                                                for p in (train_X, val_X, test_X)]
    ytr, yva, yte = [ys.transform(p[['close']]).ravel() for p in (train_X, val_X, test_X)]

    base = {k: train(a, u, Xwtr, ywtr, Xwva, ywva) for k, (a, u) in CHOSEN.items()}
    pv = {k: m.predict(Xwva, verbose=0) for k, m in base.items()}
    pt = {k: m.predict(Xwte, verbose=0) for k, m in base.items()}
    for p in (pv, pt):
        for combo, cols in COMBOS.items():
            p[f'AVG({combo})'] = sum(p['BGL'[c]] for c in cols) / len(cols)

    X_meta, y_meta = oof_predictions(Xwtr, ywtr)
    meta_va, meta_te = [np.stack([p['B'], p['G'], p['L']], axis=-1) for p in (pv, pt)]
    models = dict(base)
    for combo, cols in COMBOS.items():
        for kind in META:
            k = f'STK_{kind}({combo})'
            keras.utils.set_random_seed(SEED)
            models[k] = fit(build_meta(kind, len(cols)), X_meta[:, :, cols], y_meta, meta_va[:, :, cols], ywva, k)
            pv[k] = models[k].predict(meta_va[:, :, cols], verbose=0)
            pt[k] = models[k].predict(meta_te[:, :, cols], verbose=0)

    drift = np.diff(ytr).mean()
    pv['Naive'], pt['Naive'] = naive_pred(Xwva), naive_pred(Xwte)
    pv['RW drift'], pt['RW drift'] = [naive_pred(Xw) + drift * np.arange(1, H + 1) for Xw in (Xwva, Xwte)]
    aic = {(p, 1, q): ARIMA(ytr, order=(p, 1, q)).fit().aic for p in range(3) for q in range(3)}
    order = min(aic, key=aic.get)
    pv['ARIMA'], pt['ARIMA'] = arima_pred(ytr, yva, order), arima_pred(ytr, yte, order, y_between=yva)
    pv['RW (paper)'], pt['RW (paper)'] = rw_paper_pred(Xwva), rw_paper_pred(Xwte)
    pv['ARIMA (paper)'], pt['ARIMA (paper)'] = arima_paper_pred(ytr, len(Xwva)), arima_paper_pred(ytr, len(Xwte))
    xgb = XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=4, tree_method='hist',
                       early_stopping_rounds=50, random_state=SEED)
    flat = lambda Xw: Xw.reshape(len(Xw), -1)
    xgb.fit(flat(Xwtr), ywtr, eval_set=[(flat(Xwva), ywva)], verbose=False)
    pv['XGBoost'], pt['XGBoost'] = xgb.predict(flat(Xwva)), xgb.predict(flat(Xwte))
    models['GRU-256'] = train('GRU', 256, Xwtr, ywtr, Xwva, ywva)
    pv['GRU-256'], pt['GRU-256'] = [models['GRU-256'].predict(Xw, verbose=0) for Xw in (Xwva, Xwte)]

    # Metrics and forecasts are in SAR
    sar = lambda a: ys.inverse_transform(a.reshape(-1, 1)).reshape(a.shape)
    yva_sar, yte_sar = sar(ywva), sar(ywte)
    pt_sar = {k: sar(p) for k, p in pt.items()}
    pd.DataFrame({k: metrics(sar(p), yva_sar) for k, p in pv.items()}).T.to_csv(f'{out}/{name}_val.csv')
    pd.DataFrame({k: metrics(p, yte_sar) for k, p in pt_sar.items()}).T.to_csv(f'{out}/{name}_test.csv')
    win_loss(pt_sar, yte_sar).to_csv(f'{out}/{name}_winloss.csv')

    d = f'{out}/models/{name}'
    os.makedirs(d, exist_ok=True)
    for k, m in models.items():
        m.save(f'{d}/{k}.keras')
    xgb.save_model(f'{d}/XGBoost.json')
    joblib.dump(xs, f'{d}/x_scaler.joblib')
    joblib.dump(ys, f'{d}/y_scaler.joblib')
    config = {'symbol': sym, 'features': FEATURES, 'chosen': CHOSEN, 'w': W, 'h': H, 'start': START,
              'train_end': TRAIN_END, 'val': VAL, 'test': (TEST_START, str(X.index[-1].date())),
              'last_date': str(X.index[-1].date()), 'arima_order': order, 'seed': SEED, 'stacking_inputs': COMBOS}
    with open(f'{d}/config.json', 'w') as f:
        json.dump(config, f, indent=2)
    np.savez(f'{out}/{name}_preds.npz', y_true=yte_sar, **pt_sar)   # written last: marks the ticker done
    print(name, 'ARIMA', order)


ap = argparse.ArgumentParser(description="Train the paper's models per ticker.")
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