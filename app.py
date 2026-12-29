"""Show the 5-day price forecast of each stock. The app only reads saved forecasts; it does not run any model."""
import os
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
HISTORY_MONTHS = {'1M': 1, '3M': 3, '6M': 6, '1Y': 12}


def select_stock(stocks):
    """Show one sidebar button per stock and return the selected stock."""
    if 'stock' not in st.session_state:
        st.session_state.stock = stocks.index[0]
    for name in stocks.index:
        symbol = stocks.loc[name, 'symbol']
        if name == st.session_state.stock:
            button_type = 'primary'
        else:
            button_type = 'secondary'
        clicked = st.sidebar.button(f'{name} ({symbol})', key=name, width='stretch', type=button_type)
        if clicked:
            st.session_state.stock = name
            st.rerun()
    return st.session_state.stock


def load_history(symbol, last_date, months):
    """Return the closing prices of the last months, up to the forecast's last date."""
    prices = pd.read_csv(f'{ROOT}/data/prices/{symbol}.SR.csv', parse_dates=['date'], index_col='date')
    prices = prices[prices['Volume'] > 0]
    closes = prices['Close'].dropna()
    first_date = last_date - pd.DateOffset(months=months)
    return closes.loc[first_date:last_date]


def draw_chart(history, forecast, last_date, last_close):
    """Draw the past closes followed by the forecast."""
    forecast_dates = [last_date] + list(forecast['date'])
    forecast_prices = [last_close] + list(forecast['forecast'])
    chart = go.Figure()
    chart.add_scatter(x=history.index, y=history, name='Close')
    chart.add_scatter(x=forecast_dates, y=forecast_prices, name='Forecast', mode='lines+markers', line_dash='dash')
    chart.add_vline(x=last_date, line_dash='dot', opacity=0.5)
    chart.update_xaxes(rangebreaks=[{'bounds': ['fri', 'sun']}])
    chart.update_layout(height=450, hovermode='x unified', yaxis_title='SAR', legend_orientation='h',
                        margin={'t': 30, 'b': 10})
    st.plotly_chart(chart, width='stretch')


def show_day(box, day):
    """Show the forecast of one day and its change from the last close."""
    box.metric(f'Day {day["day"]} ({day["date"]:%d %b})', f'{day["forecast"]:.2f} SAR', f'{day["change"]:+.1%}')


st.set_page_config(page_title='Tadawul Forecaster', layout='wide')
stocks = pd.read_csv(f'{ROOT}/results_pipeline/engines.csv', index_col='ticker')
forecasts = pd.read_csv(f'{ROOT}/results_pipeline/forecasts.csv', parse_dates=['date', 'last_date'])

name = select_stock(stocks)
period = st.sidebar.radio('History', list(HISTORY_MONTHS), index=1, horizontal=True)

symbol = stocks.loc[name, 'symbol']
model = stocks.loc[name, 'engine']
forecast = forecasts[(forecasts['ticker'] == name) & (forecasts['engine'] == model)].copy()
last_date = forecast['last_date'].iloc[0]
last_close = forecast['last_close'].iloc[0]
forecast['change'] = forecast['forecast'] / last_close - 1

st.title(f'{name}: next 5 trading days')
box_1, box_2, box_3, box_4 = st.columns(4)
box_1.metric(f'Last close ({last_date:%d %b})', f'{last_close:.2f} SAR')
show_day(box_2, forecast.iloc[0])
show_day(box_3, forecast.iloc[4])
box_4.metric('Model', model, help='The best of 7 models on the validation data.')

history = load_history(symbol, last_date, HISTORY_MONTHS[period])
draw_chart(history, forecast, last_date, last_close)

table = pd.DataFrame()
table['date'] = forecast['date'].dt.date
table['forecast (SAR)'] = forecast['forecast'].round(2)
table['change vs last close'] = forecast['change'].map('{:+.1%}'.format)
st.dataframe(table, hide_index=True)
