import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import glob, json, joblib
import numpy as np
import pandas as pd
import streamlit as st
import yfinance  
from tensorflow import keras
from xgboost import XGBRegressor
import pipeline_yahoo as ply

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = f'{HERE}/results_yahoo_v2'
APP_DATA = f'{HERE}/data/yfinance_app'

st.title('Stock Forecaster')
st.write('Results folder:',RESULTS, '- exists:', os.path.isdir(RESULTS))

def ready_tickers():
    return sorted(os.path.basename(p)[:-len('_preds.npz')] for p in glob.glob(f'{RESULTS}/*_preds.npz'))

name = st.sidebar.selectbox('Ticker',ready_tickers())
sym = ply.SYMBOLS[name]

ENGINES = lambda k: k in ('B', 'G', 'L') or k.startswith(('AVG', 'STK'))

def pick_engine(name):
    val = pd.read_csv(f'{RESULTS}/{name}_val.csv', index_col=0)
    test = pd.read_csv(f'{RESULTS}/{name}_test.csv', index_col=0)
    engine = val[[ENGINES(k) for k in val.index]]['RMSE'].idxmin()
    return engine, val, test

engine, val, test = pick_engine(name)
st.sidebar.write(f'Engine: **{engine}** (lowest val RMSE of 19)')

@st.cache_resource
def load_artifacts(name):
    d = f'{RESULTS}/models/{name}'
    models = {os.path.basename(p)[:-6]: keras.models.load_model(p, compile=False)
              for p in glob.glob(f'{d}/*.keras') if not p.endswith('GRU-256.keras')}
    cfg = json.load(open(f'{d}/config.json'))
    return models, joblib.load(f'{d}/x_scaler.joblib'), joblib.load(f'{d}/y_scaler.joblib'), cfg

models, xs, ys, cfg = load_artifacts(name)

def forecast(engine, models, Xw):
    if engine in ('B','G','L'):
        return models[engine].predict(Xw,verbose = 0)
    base = np.stack([models[k].predict(Xw, verbose=0) for k in 'BGL'], axis=-1)
    cols = ply.COMBOS[engine[engine.index('(') + 1:-1]]
    if engine.startswith('AVG'):
        return base[:, :, cols].mean(axis=-1)
    return models[engine].predict(base[:, :, cols], verbose=0)

raw = ply.load_yahoo([sym])
(_, _), (_, _), (xte, _), _, _ = ply.prepare(raw, sym)
p = np.load(f'{RESULTS}/{name}_preds.npz')
for k in ['G', 'AVG(B,G)', engine]:                      # a base, an average, the engine
    mine = ys.inverse_transform(forecast(k, models, xte.values[-10:-5][None]).reshape(-1, 1)).ravel()
    st.write(k, np.abs(mine - p[k][-1]).max())           # expect ~0

@st.cache_data(ttl=6 * 3600)
def latest_features(sym):
    raw = ply.load_yahoo([sym], folder=APP_DATA, refresh=True)
    X = ply.all_indicators(ply.load_ticker(raw, sym))[0][ply.FEATURES].dropna()
    return X[X.index < pd.Timestamp.today().normalize()]      # drop an unfinished day

X = latest_features(sym)
Xw = xs.transform(X[ply.FEATURES])[-5:][None]
pred = ys.inverse_transform(forecast(engine, models, Xw).reshape(-1, 1)).ravel()
dates = pd.bdate_range(X.index[-1] + pd.Timedelta(days=1), periods=5,
                       freq='C', weekmask='Sun Mon Tue Wed Thu')

hist = X['close'].iloc[-60:].rename('Close')
fc = pd.concat([hist.iloc[-1:], pd.Series(pred, index=dates)]).rename('Forecast')
st.line_chart(pd.concat([hist, fc], axis=1))
st.dataframe(pd.DataFrame({'date': dates.date, 'forecast (SAR)': pred.round(2)}))

c1, c2 = st.columns(2)
c1.metric(f'{engine} test RMSE', f"{test.loc[engine, 'RMSE']:.3f}")
c2.metric('Naive test RMSE', f"{test.loc['Naive', 'RMSE']:.3f}",
          delta=f"{test.loc['Naive', 'RMSE'] - test.loc[engine, 'RMSE']:+.3f} vs engine",
          delta_color='off')
st.line_chart(pd.DataFrame({'actual': p['y_true'][:, 0],
                            engine: p[engine][:, 0],
                            'Naive': p['Naive'][:, 0]}))