#!/usr/bin/env python3
"""Train the models of each stock and save them with their errors.

First training: three networks per stock, BiRNN (B), GRU (G) and LSTM (L), trained to 2022, validated on 2023 and
tested from 2024. select_model.py then selects the best of the seven models: these three and their averages.
With --retrain: only the selected model of each stock, trained on all prices up to a year ago, validated on the last
year and saved as a new version in <out>/versions/<date>/. versions/in_use.csv lists two versions of each stock: the
one in use, which users see, and the shadow, which only forecasts in the background. After the first retraining, the
version with the lower error on the last year is in use and the other one is the shadow. After that, every new version
starts as the shadow, and compare.py decides whether it replaces the one in use.
With --rescaled: only the stocks whose old prices were rescaled after a share change, such as a split. Their models have
learned prices on the old scale, so the retrained model is used at once and there is no shadow until the next retraining.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import argparse
import json
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler
from common import HORIZON, INDICATORS, MODELS, PRICES, ROOT, START, STOCKS, WINDOW
from common import compute_indicators, load_prices, model_folder, read_versions

warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')
tf.config.experimental.enable_op_determinism()

TRAIN_END = '2022-12-31'
VALIDATION_YEAR = '2023'
TEST_START = '2024-01-01'

MIN_TRAIN_DAYS = 500
MIN_VALIDATION_DAYS = 200

UNITS = {'B': 128, 'G': 16, 'L': 16}
EPOCHS = 1000
PATIENCE = 20
LEARNING_RATE = 0.001
BATCH_SHARE = 0.1
SEED = 42

# A stock is retrained if the average of its training prices has changed by more than this.
MIN_RESCALE = 0.01


def make_windows(indicators, feature_scaler, close_scaler):
    """Return scaled 5-day inputs and the 5 closes that follow each of them."""
    features = feature_scaler.transform(indicators)
    closes = close_scaler.transform(indicators[['close']])[:, 0]
    number_of_windows = len(features) - WINDOW - HORIZON + 1
    inputs = []
    targets = []
    for start in range(number_of_windows):
        end = start + WINDOW
        inputs.append(features[start:end])
        targets.append(closes[end:end + HORIZON])
    return np.array(inputs), np.array(targets)


def build_network(letter):
    """Return an untrained network: one recurrent layer followed by the 5 forecasts."""
    units = UNITS[letter]
    if letter == 'B':
        layer = keras.layers.Bidirectional(keras.layers.SimpleRNN(units, activation='relu'))
    elif letter == 'G':
        layer = keras.layers.GRU(units, activation='relu')
    else:
        layer = keras.layers.LSTM(units, activation='relu')
    number_of_features = len(PRICES) + len(INDICATORS)
    network = keras.Sequential()
    network.add(keras.Input(shape=(WINDOW, number_of_features)))
    network.add(layer)
    network.add(keras.layers.Dense(HORIZON))
    network.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE), loss='mse')
    return network


def train_network(letter, train_inputs, train_targets, validation_inputs, validation_targets):
    """Train one network and stop when the validation error no longer improves."""
    keras.utils.set_random_seed(SEED)
    network = build_network(letter)
    early_stopping = keras.callbacks.EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True)
    batch_size = int(BATCH_SHARE * len(train_inputs))
    training = network.fit(train_inputs, train_targets, validation_data=(validation_inputs, validation_targets),
                           epochs=EPOCHS, batch_size=batch_size, callbacks=[early_stopping], verbose=0)
    validation_errors = training.history['val_loss']
    print(f'{letter}  epochs {len(validation_errors)}  validation error {min(validation_errors):.6f}')
    return network


def fit_model(letters, train_days, validation_days):
    """Fit the scalers on the training days and train the given networks."""
    feature_scaler = StandardScaler().fit(train_days)
    close_scaler = StandardScaler().fit(train_days[['close']])
    train_inputs, train_targets = make_windows(train_days, feature_scaler, close_scaler)
    validation_inputs, validation_targets = make_windows(validation_days, feature_scaler, close_scaler)
    networks = {}
    for letter in letters:
        networks[letter] = train_network(letter, train_inputs, train_targets, validation_inputs, validation_targets)
    return networks, feature_scaler, close_scaler


def save_model(folder, networks, feature_scaler, close_scaler, config):
    """Save the networks, the scalers and a description of the training."""
    os.makedirs(folder, exist_ok=True)
    for letter in networks:
        networks[letter].save(f'{folder}/{letter}.keras')
    joblib.dump(feature_scaler, f'{folder}/x_scaler.joblib')
    joblib.dump(close_scaler, f'{folder}/y_scaler.joblib')
    config['features'] = PRICES + INDICATORS
    config['units'] = UNITS
    config['window'] = WINDOW
    config['horizon'] = HORIZON
    config['start'] = START
    config['seed'] = SEED
    config['trained'] = str(pd.Timestamp.now().date())
    with open(f'{folder}/config.json', 'w') as file:
        json.dump(config, file, indent=2)


def load_model(folder, letters):
    """Load the given networks and the scalers of a saved model."""
    networks = {}
    for letter in letters:
        networks[letter] = keras.models.load_model(f'{folder}/{letter}.keras', compile=False)
    feature_scaler = joblib.load(f'{folder}/x_scaler.joblib')
    close_scaler = joblib.load(f'{folder}/y_scaler.joblib')
    return networks, feature_scaler, close_scaler


def to_sar(scaled, close_scaler):
    """Turn scaled closes back into SAR."""
    one_column = scaled.reshape(-1, 1)
    prices = close_scaler.inverse_transform(one_column)
    return prices.reshape(scaled.shape)


def average_forecast(networks, letters, inputs):
    """Return the average of the forecasts of the given networks."""
    total = 0
    for letter in letters:
        total = total + networks[letter].predict(inputs, verbose=0)
    return total / len(letters)


def forecast_period(networks, feature_scaler, close_scaler, days):
    """Return the forecasts of every candidate model and the actual closes, in SAR."""
    inputs, targets = make_windows(days, feature_scaler, close_scaler)
    forecasts = {}
    for model in MODELS:
        forecast = average_forecast(networks, MODELS[model], inputs)
        forecasts[model] = to_sar(forecast, close_scaler)
    actual = to_sar(targets, close_scaler)
    return forecasts, actual


def compute_errors(forecasts, actual):
    """Return a table with the MAE, MSE, RMSE and MRE of each model."""
    rows = []
    for model in forecasts:
        error = forecasts[model] - actual
        absolute_error = np.abs(error)
        mse = np.mean(error ** 2)
        rows.append({'model': model,
                     'MAE': np.mean(absolute_error),
                     'MSE': mse,
                     'RMSE': np.sqrt(mse),
                     'MRE': np.mean(absolute_error / actual)})
    return pd.DataFrame(rows)


def train_stock(name, prices_folder, out):
    """Train and save the three networks of a stock, and save the errors of the seven models."""
    keras.backend.clear_session()
    prices = load_prices(STOCKS[name], prices_folder)
    indicators = compute_indicators(prices)
    train_days = indicators.loc[:TRAIN_END]
    validation_days = indicators.loc[VALIDATION_YEAR]
    test_days = indicators.loc[TEST_START:]
    if len(train_days) < MIN_TRAIN_DAYS or len(validation_days) < MIN_VALIDATION_DAYS:
        return 'skipped: too little history'

    networks, feature_scaler, close_scaler = fit_model(['B', 'G', 'L'], train_days, validation_days)
    forecasts, actual = forecast_period(networks, feature_scaler, close_scaler, validation_days)
    validation_errors = compute_errors(forecasts, actual)
    forecasts, actual = forecast_period(networks, feature_scaler, close_scaler, test_days)
    test_errors = compute_errors(forecasts, actual)

    config = {'symbol': STOCKS[name],
              'train_end': str(train_days.index[-1].date()),
              'val_end': str(validation_days.index[-1].date())}
    save_model(f'{out}/models/{name}', networks, feature_scaler, close_scaler, config)
    test_errors.to_csv(f'{out}/first_training/{name}_test.csv', index=False)
    validation_errors.to_csv(f'{out}/first_training/{name}_val.csv', index=False)
    return 'trained'


def recent_rmse(networks, feature_scaler, close_scaler, days):
    """Return the RMSE in SAR of the average of the networks on the given days."""
    inputs, targets = make_windows(days, feature_scaler, close_scaler)
    forecast = average_forecast(networks, list(networks), inputs)
    error = to_sar(forecast, close_scaler) - to_sar(targets, close_scaler)
    return np.sqrt(np.mean(error ** 2))


def split_last_year(indicators):
    """Split the days into training days and validation days (the last year)."""
    last_date = indicators.index[-1]
    year_ago = last_date - pd.DateOffset(years=1)
    train_days = indicators[indicators.index <= year_ago]
    validation_days = indicators[indicators.index > year_ago]
    return train_days, validation_days


def retrain_stock(name, model, prices_folder, current_folder, new_folder):
    """Retrain a stock's selected model, save it and compare it with the current one on the last year."""
    keras.backend.clear_session()
    prices = load_prices(STOCKS[name], prices_folder)
    indicators = compute_indicators(prices)
    train_days, validation_days = split_last_year(indicators)
    letters = MODELS[model]

    networks, feature_scaler, close_scaler = load_model(current_folder, letters)
    current_rmse = recent_rmse(networks, feature_scaler, close_scaler, validation_days)

    networks, feature_scaler, close_scaler = fit_model(letters, train_days, validation_days)
    retrained_rmse = recent_rmse(networks, feature_scaler, close_scaler, validation_days)

    comparison = {'ticker': name,
                  'symbol': STOCKS[name],
                  'model': model,
                  'train_end': str(train_days.index[-1].date()),
                  'val_end': str(validation_days.index[-1].date()),
                  'current_rmse': current_rmse,
                  'retrained_rmse': retrained_rmse}
    save_model(new_folder, networks, feature_scaler, close_scaler, comparison.copy())
    return comparison


def read_table(path, columns):
    """Read a CSV file, or return an empty table if there is no file yet."""
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame(columns=columns)


def train_all(names, prices_folder, out):
    """Train every stock that is not trained yet and log the result of each one."""
    os.makedirs(f'{out}/first_training', exist_ok=True)
    for name in names:
        if os.path.exists(f'{out}/first_training/{name}_val.csv'):
            continue
        print('====================', name)
        start = time.time()
        try:
            status = train_stock(name, prices_folder, out)
        except Exception as error:
            status = f'failed: {error}'
        minutes = (time.time() - start) / 60
        print(status)
        with open(f'{out}/training.log', 'a') as log:
            log.write(f'{pd.Timestamp.now():%Y-%m-%d %H:%M}  {name}  {status}  {minutes:.1f} minutes\n')


def latest_price_date(names, prices_folder):
    """Return the date of the latest prices among the given stocks."""
    dates = []
    for name in names:
        prices = load_prices(STOCKS[name], prices_folder)
        dates.append(prices.index[-1])
    return str(max(dates).date())


def retrain_all(names, prices_folder, out):
    """Retrain the selected model of every stock as a new version and update versions/in_use.csv."""
    selected = pd.read_csv(f'{out}/engines.csv', index_col='ticker')
    new_version = latest_price_date(STOCKS, prices_folder)
    comparison_path = f'{out}/versions/{new_version}/retrain.csv'
    os.makedirs(f'{out}/versions/{new_version}', exist_ok=True)

    for name in names:
        comparisons = read_table(comparison_path, ['ticker'])
        if name in list(comparisons['ticker']):
            continue
        if name not in selected.index:
            continue
        print('====================', name)
        versions = read_versions(out)
        first_retraining = name not in versions.index
        if first_retraining:
            current_version = 'original'
        else:
            current_version = versions.loc[name, 'version']
        current_folder = model_folder(name, current_version, out)
        if current_version == new_version:
            continue
        new_folder = model_folder(name, new_version, out)
        try:
            comparison = retrain_stock(name, selected.loc[name, 'engine'], prices_folder, current_folder, new_folder)
        except Exception as error:
            print(f'failed: {error}')
            continue

        version_to_use = current_version
        shadow = new_version
        if first_retraining and comparison['retrained_rmse'] < comparison['current_rmse']:
            version_to_use = new_version
            shadow = current_version
        versions.loc[name, ['version', 'shadow']] = [version_to_use, shadow]
        versions.to_csv(f'{out}/versions/in_use.csv')

        comparison['compared_with'] = current_version
        new_row = pd.DataFrame([comparison])
        if len(comparisons) == 0:
            comparisons = new_row
        else:
            comparisons = pd.concat([comparisons, new_row])
        comparisons.to_csv(comparison_path, index=False)
        print(f'current {comparison["current_rmse"]:.4f}  retrained {comparison["retrained_rmse"]:.4f}  '
              f'in use {version_to_use}  shadow {shadow}')


def was_rescaled(folder, indicators):
    """Return True if the prices that a model has learned from are now on another scale."""
    with open(f'{folder}/config.json') as file:
        train_end = json.load(file)['train_end']
    close_scaler = joblib.load(f'{folder}/y_scaler.joblib')
    average_then = close_scaler.mean_[0]
    average_now = indicators.loc[:train_end, 'close'].mean()
    return abs(average_now / average_then - 1) > MIN_RESCALE


def retrain_rescaled(prices_folder, out):
    """Retrain the stocks whose old prices were rescaled after a share change. The new model is used at once."""
    selected = pd.read_csv(f'{out}/engines.csv', index_col='ticker')
    versions = read_versions(out)
    new_version = latest_price_date(STOCKS, prices_folder)
    for name in versions.index:
        try:
            indicators = compute_indicators(load_prices(STOCKS[name], prices_folder))
            current_folder = model_folder(name, versions.loc[name, 'version'], out)
            if not was_rescaled(current_folder, indicators):
                continue
            print('==================== prices rescaled:', name)
            keras.backend.clear_session()
            model = selected.loc[name, 'engine']
            train_days, validation_days = split_last_year(indicators)
            networks, feature_scaler, close_scaler = fit_model(MODELS[model], train_days, validation_days)
            config = {'symbol': STOCKS[name],
                      'model': model,
                      'train_end': str(train_days.index[-1].date()),
                      'val_end': str(validation_days.index[-1].date())}
            save_model(model_folder(name, new_version, out), networks, feature_scaler, close_scaler, config)
        except Exception as error:
            print(f'{name} failed: {error}')
            continue
        versions.loc[name, ['version', 'shadow']] = [new_version, None]
        versions.to_csv(f'{out}/versions/in_use.csv')


parser = argparse.ArgumentParser(description='Train the models of each stock.')
parser.add_argument('--tickers', nargs='+', default=list(STOCKS), choices=list(STOCKS), metavar='NAME',
                    help='trading names (default: all stocks)')
parser.add_argument('--data', default='data/clean', help='folder with the clean prices (default: data/clean)')
parser.add_argument('--out', default='results_pipeline', help='results folder (default: results_pipeline)')
parser.add_argument('--retrain', action='store_true', help='retrain the selected models on recent data')
parser.add_argument('--rescaled', action='store_true', help='retrain only the stocks whose prices were rescaled')
args = parser.parse_args()

prices_folder = os.path.join(ROOT, args.data)
out = os.path.join(ROOT, args.out)
os.makedirs(out, exist_ok=True)

if args.retrain:
    retrain_all(args.tickers, prices_folder, out)
elif args.rescaled:
    retrain_rescaled(prices_folder, out)
else:
    train_all(args.tickers, prices_folder, out)
