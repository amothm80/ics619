"""Show the 5-day price forecast of each stock. The app only reads saved files; it does not run any model."""
import os
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
HISTORY_MONTHS = {'1M': 1, '3M': 3, '6M': 6, '1Y': 12}
FIRST_STOCK = 'ALRAJHI'
HISTORY_FOLDER = 'results_pipeline/forecast_history'


def read_file(file, date_columns):
    """Read a saved file. If it is missing, show a message and stop the page."""
    path = f'{ROOT}/{file}'
    if not os.path.exists(path):
        st.error('The data are not available right now. Please try again later.')
        st.stop()
    return pd.read_csv(path, parse_dates=date_columns)


def select_stock(stocks):
    """Show a search box with all stocks and return the name of the selected stock."""
    labels = {}
    for name in sorted(stocks.index):
        labels[f'{name} ({stocks.loc[name, "code"]})'] = name
    first = list(labels.values()).index(FIRST_STOCK)
    label = st.sidebar.selectbox('Search by name or symbol', list(labels), index=first)
    return labels[label]


def last_months(prices, months):
    """Return the prices of the last months."""
    first_date = prices['date'].max() - pd.DateOffset(months=months)
    return prices[prices['date'] > first_date]


def past_dates(first_date, last_date):
    """Return the dates of the saved forecasts in the chart's period, newest first, without the current one."""
    dates = []
    for file in os.listdir(f'{ROOT}/{HISTORY_FOLDER}'):
        date = pd.Timestamp(file.replace('.csv', ''))
        if first_date <= date < last_date:
            dates.append(date)
    return sorted(dates, reverse=True)


def move(step):
    """Move to an older or newer past forecast."""
    st.session_state.position = st.session_state.position + step


def select_past_forecast(name, dates):
    """Show the buttons to choose a past forecast and return the chosen one."""
    if 'position' not in st.session_state:
        st.session_state.position = 4
    st.session_state.position = min(st.session_state.position, len(dates) - 1)
    position = st.session_state.position
    date = dates[position]
    left, right, text = st.columns([1, 1, 12], vertical_alignment='center')
    left.button('◀', on_click=move, args=[1], disabled=position == len(dates) - 1, help='Older forecast')
    right.button('▶', on_click=move, args=[-1], disabled=position == 0, help='Newer forecast')
    text.write(f'Past forecast made on **{date:%d %b %Y}**')
    history = read_file(f'{HISTORY_FOLDER}/{date.date()}.csv', ['date', 'last_date'])
    return history[(history['ticker'] == name) & (history['role'] == 'in use')]


def same_scale(past_forecast, prices):
    """Return True if the last close saved with a past forecast still matches the chart's prices."""
    last_date = past_forecast['last_date'].iloc[0]
    last_close = past_forecast['last_close'].iloc[0]
    closes = prices.loc[prices['date'] == last_date, 'close']
    return len(closes) > 0 and abs(closes.iloc[0] / last_close - 1) < 0.01


def add_forecast(chart, forecast, label, color):
    """Add a forecast to the chart as a dashed line that starts at the last close before it."""
    dates = [forecast['last_date'].iloc[0]] + list(forecast['date'])
    closes = [forecast['last_close'].iloc[0]] + list(forecast['forecast'])
    chart.add_scatter(x=dates, y=closes, name=label, mode='lines+markers', line={'dash': 'dash', 'color': color})


def draw_chart(prices, forecast, past_forecast):
    """Draw the past prices as candlesticks, with the current forecast and a past one if there are any."""
    chart = go.Figure()
    chart.add_candlestick(x=prices['date'], open=prices['open'], high=prices['high'], low=prices['low'],
                          close=prices['close'], name='Price')
    if len(forecast) > 0:
        add_forecast(chart, forecast, 'Forecast', 'royalblue')
        chart.add_vline(x=forecast['last_date'].iloc[0], line_dash='dot', opacity=0.5)
    if len(past_forecast) > 0:
        add_forecast(chart, past_forecast, 'Past forecast', 'darkorange')
    chart.update_xaxes(rangebreaks=[{'bounds': ['fri', 'sun']}], rangeslider_visible=False)
    chart.update_layout(height=450, hovermode='x unified', yaxis_title='SAR', legend_orientation='h',
                        margin={'t': 30, 'b': 10})
    st.plotly_chart(chart, width='stretch')


def show_day(box, day):
    """Show the forecast of one day and its change from the last close."""
    box.metric(f'Day {day["day"]} ({day["date"]:%d %b})', f'{day["forecast"]:.2f} SAR', f'{day["change"]:+.1%}')


def warn_outside_range(forecast):
    """Show a warning if the last close is outside the prices that the model has learned from."""
    last_close = forecast['last_close'].iloc[0]
    lowest = forecast['training_low'].iloc[0]
    highest = forecast['training_high'].iloc[0]
    if last_close < lowest or last_close > highest:
        st.warning(f'This forecast is less reliable. The last close is outside the prices the model has learned from '
                   f'({lowest:.2f} to {highest:.2f} SAR).')


def show_numbers(forecast):
    """Show the last close, the forecast of days 1 and 5, and the model."""
    last_date = forecast['last_date'].iloc[0]
    last_close = forecast['last_close'].iloc[0]
    version = forecast['version'].iloc[0]
    if version == 'original':
        version = 'first training'
    box_1, box_2, box_3, box_4 = st.columns(4)
    box_1.metric(f'Last close ({last_date:%d %b})', f'{last_close:.2f} SAR')
    show_day(box_2, forecast.iloc[0])
    show_day(box_3, forecast.iloc[4])
    box_4.metric('Model', forecast['engine'].iloc[0], help='The best of 7 models on the validation data.')
    box_4.caption(f'Version: {version}')


def show_table(forecast):
    """Show the forecast of the 5 days as a table."""
    table = pd.DataFrame()
    table['date'] = forecast['date'].dt.date
    table['forecast (SAR)'] = forecast['forecast'].round(2)
    table['change vs last close'] = forecast['change'].map('{:+.1%}'.format)
    st.dataframe(table, hide_index=True)


st.set_page_config(page_title='Tadawul Forecaster', layout='wide')
stocks = read_file('data/tasi_symbols.csv', None).set_index('name')
prices = read_file('data/recent_prices.csv', ['date'])
forecasts = read_file('results_pipeline/forecasts.csv', ['date', 'last_date'])

name = select_stock(stocks)
period = st.sidebar.radio('History', list(HISTORY_MONTHS), index=1, horizontal=True)
stock_prices = last_months(prices[prices['ticker'] == name], HISTORY_MONTHS[period])
forecast = forecasts[forecasts['ticker'] == name].copy()

if len(forecast) > 0:
    forecast['change'] = forecast['forecast'] / forecast['last_close'] - 1
    st.title(f'{name}: next 5 trading days')
    warn_outside_range(forecast)
    show_numbers(forecast)
    dates = past_dates(stock_prices['date'].min(), forecast['last_date'].iloc[0])
    if dates:
        past_forecast = select_past_forecast(name, dates)
        if len(past_forecast) > 0 and not same_scale(past_forecast, stock_prices):
            st.caption('This past forecast is not shown: the company has changed its number of shares since.')
            past_forecast = pd.DataFrame()
    else:
        past_forecast = pd.DataFrame()
    draw_chart(stock_prices, forecast, past_forecast)
    show_table(forecast)
else:
    st.title(name)
    st.info(f'{name} is not covered: it does not have enough price history to train a model.')
    draw_chart(stock_prices, forecast, pd.DataFrame())

st.caption('Forecasts are for analysis only. They are not advice to buy or sell.')
