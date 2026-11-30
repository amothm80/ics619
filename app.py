import os
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = f'{HERE}/results_yahoo_v2'   # steps 3-4 output; becomes results_pipeline/ once step 2 is rerun
PRICES = f'{HERE}/data/prices'

st.set_page_config(page_title='Tadawul Forecaster', layout='wide')
engines = pd.read_csv(f'{RESULTS}/engines.csv').set_index('ticker')
forecasts = pd.read_csv(f'{RESULTS}/forecasts.csv', parse_dates=['date', 'last_date'])

if 'name' not in st.session_state:
    st.session_state.name = engines.index[0]
for n, sym in engines['symbol'].items():
    if st.sidebar.button(f'{n} ({sym})', key=n, use_container_width=True,
                         type='primary' if n == st.session_state.name else 'secondary'):
        st.session_state.name = n
        st.rerun()   # redraw so the highlight moves to the clicked ticker
name = st.session_state.name
months = {'1M': 1, '3M': 3, '6M': 6, '1Y': 12}[
    st.sidebar.radio('History', ['1M', '3M', '6M', '1Y'], index=1, horizontal=True)]

t = engines.loc[name]
fc = forecasts[(forecasts['ticker'] == name) & forecasts['chosen']]
last_date, last = fc['last_date'].iloc[0], fc['last_close'].iloc[0]
prices = pd.read_csv(f'{PRICES}/{t.symbol}.SR.csv', parse_dates=['date']).set_index('date')
# Same rows as the forecast used: traded days with a final close, up to the forecast's last date
close = prices.loc[(prices['Volume'] > 0) & prices['Close'].notna(), 'Close'].loc[:last_date]
hist = close[last_date - pd.DateOffset(months=months):]

fig = go.Figure([
    go.Scatter(x=hist.index, y=hist, name='Close'),
    go.Scatter(x=[*fc['date'], *fc['date'][::-1]], y=[*fc['high'], *fc['low'][::-1]], fill='toself',
               mode='lines', line_width=0, opacity=0.25, name='Likely range (80%)', hoverinfo='skip'),
    go.Scatter(x=[last_date, *fc['date']], y=[last, *fc['forecast']], name='Forecast',
               mode='lines+markers', line_dash='dash'),
])
fig.add_vline(x=last_date, line_dash='dot', opacity=0.5)
fig.update_xaxes(rangebreaks=[dict(bounds=['fri', 'sun'])])
fig.update_layout(height=450, hovermode='x unified', yaxis_title='SAR',
                  legend_orientation='h', margin=dict(t=30, b=10))

d1, d5 = fc.iloc[0], fc.iloc[-1]
st.title(f'{name}: next 5 trading days')
c = st.columns(4)
c[0].metric(f'Last close ({last_date:%d %b})', f'{last:.2f} SAR')
c[1].metric(f'Day 1 ({d1.date:%d %b})', f'{d1.forecast:.2f} SAR', f'{d1.forecast / last - 1:+.1%}')
c[2].metric(f'Day 5 ({d5.date:%d %b})', f'{d5.forecast:.2f} SAR', f'{d5.forecast / last - 1:+.1%}')
c[3].metric('Engine', t.engine, help=f'Lowest validation RMSE of 19 paper models. On the test period its RMSE '
                                     f'was {-t.test_skill:+.1%} vs Naive (last close).')
st.plotly_chart(fig, use_container_width=True)
st.dataframe(pd.DataFrame({'date': fc['date'].dt.date, 'forecast (SAR)': fc['forecast'].round(2),
                           'change vs last close': [f'{x:+.1%}' for x in fc['forecast'] / last - 1]}),
             hide_index=True)