# Tadawul Forecaster

Forecasts the next 5 closing prices of Saudi stocks with deep learning models. ICS619 graduation project, KFUPM.

Online app: https://ics619-stockpred.streamlit.app

## Run the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app only shows saved forecasts. It does not run any model.

## Run the pipeline

```bash
pip install -r requirements-pipeline.txt
```

Activate the Python environment before using the run scripts.

| When | Command |
|---|---|
| Once, to train and select the models, and retrain them on recent prices | `bash run_train.sh` |
| Daily, around midnight | `bash run_daily.sh` |
| Monthly, to update the models | `bash run_retrain.sh` |

| Script | What it does | Arguments |
|---|---|---|
| `pipeline/common.py` | Settings and functions shared by the other scripts | |
| `pipeline/fetch.py` | Downloads the prices from Yahoo Finance, and fills trading days without a daily price from hourly prices | `--tickers`, `--out` |
| `pipeline/preprocess.py` | Cleans the prices, and saves the last year for the app's chart. Uses the corrections in `data/share_changes.csv` and `data/wrong_prices.csv`, and logs new ones in `data/price_checks.csv` to be verified by hand | `--raw`, `--out` |
| `pipeline/train.py` | Trains the networks of each stock, or retrains its selected model. `--rescaled` retrains only the stocks whose old prices were rescaled after a share change | `--tickers`, `--data`, `--out`, `--retrain`, `--rescaled` |
| `pipeline/select_model.py` | Selects the best model of each stock | `--results` |
| `pipeline/forecast.py` | Forecasts the next 5 closes and saves them in the history | `--results`, `--data` |
| `pipeline/compare.py` | Compares the model in use with the shadow, and switches if the shadow is better | `--results`, `--data` |
| `time_app.py` | Measures the loading time of the online app | `[url] [runs]` |

`--tickers` takes trading names, for example `--tickers ADC STC`. The default is all stocks in `data/tasi_symbols.csv`. A stock with too little price history is skipped.

`pipeline/full/` holds the earlier version with 19 candidate models.

## How it works

1. **Input:** the last 5 days of 34 price features (4 prices and 30 technical indicators).
2. **First training:** a BiRNN, a GRU and an LSTM are trained for each stock on prices from June 2013 to 2022.
3. **Selection:** there are seven candidate models: the three networks and their four averages. Each stock uses the one with the lowest error in 2023. The models are tested on prices from 2024.
4. **Retraining:** the selected model of each stock is trained again on all prices up to a year ago, and validated on the last year. This is repeated every month.
5. **Output:** the closing prices of the next 5 trading days.

## Model versions

Each stock has two versions of its model, listed in `results_pipeline/versions/in_use.csv`:

- **version:** the one in use. The app shows its forecasts.
- **shadow:** a newer or older version that forecasts in the background. Users do not see it.

Every daily run saves the forecasts of both in `results_pipeline/forecast_history/`, one file per day. Once a month, `run_retrain.sh`:

1. compares both versions on their saved forecasts and the real prices, and uses the better one,
2. retrains the model, which becomes the new shadow,
3. makes the forecasts.

Each retraining is saved in `results_pipeline/versions/<date>/`, and older versions are kept. `original` is the first training. To go back to an older version, change it in `in_use.csv` and run `forecast.py`.

The trained models are not in this repo, only on the machine that runs the pipeline.
