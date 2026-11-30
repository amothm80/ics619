import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import glob, json, joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import yfinance  
from tensorflow import keras
import pipeline_yahoo as ply

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = f'{HERE}/results_yahoo_v2'
APP_DATA = f'{HERE}/data/yfinance_app'

st.title('Stock Forecaster')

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

def forecast_band(name, engine, q=(0.1, 0.9)):
    """Per-horizon error quantiles of the engine on the test period (SAR)."""
    p = np.load(f'{RESULTS}/{name}_preds.npz')
    err = p['y_true'] - p[engine]                       # (windows, 5)
    return np.quantile(err, q[0], axis=0), np.quantile(err, q[1], axis=0)

def forecast_chart(hist, dates, pred, lo, hi):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name='Close', line=dict(width=2)))
    fig.add_trace(go.Scatter(x=[*dates, *dates[::-1]], y=[*(pred + hi), *(pred + lo)[::-1]],
                             fill='toself', line=dict(width=0), opacity=0.25,
                             name='Likely range (80%)', hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=[hist.index[-1], *dates], y=[hist.iloc[-1], *pred],
                             name='Forecast', mode='lines+markers', line=dict(dash='dash')))
    fig.add_vline(x=hist.index[-1], line_dash='dot', opacity=0.5)
    fig.update_xaxes(rangebreaks=[dict(bounds=['fri', 'sun'])])   # hide the Tadawul weekend
    fig.update_layout(height=450, hovermode='x unified', yaxis_title='SAR',
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation='h'))
    return fig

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
st.subheader(f'{name}: next 5 trading days')
st.caption(f'Engine {engine}. Data up to {X.index[-1].date()}.')
hist = X['close'].iloc[-60:].rename('Close')
lo, hi = forecast_band(name, engine)
st.plotly_chart(forecast_chart(hist, dates, pred, lo, hi), use_container_width=True)

last = hist.iloc[-1]
st.dataframe(pd.DataFrame({'date': dates.date, 'forecast (SAR)': pred.round(2),
                           'change vs last close': [f'{x:+.1%}' for x in pred / last - 1]}),
             hide_index=True)