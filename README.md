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
| `pipeline/1_fetch.py` | Downloads the prices from Yahoo Finance | `--tickers`, `--out` |
| `pipeline/2_preprocess.py` | Cleans the prices, and saves the last year for the app's chart | `--raw`, `--out` |
| `pipeline/3_train.py` | Trains the networks of each stock, or retrains its selected model | `--tickers`, `--data`, `--out`, `--retrain` |
| `pipeline/4_select.py` | Selects the best model of each stock | `--results` |
| `pipeline/5_forecast.py` | Forecasts the next 5 closes | `--results`, `--data` |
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

Retraining updates only the selected model of each stock. Each run is saved in `results_pipeline/versions/<date>/`, and older versions are kept. A new version is used only if it beats the current one on the last year.

`results_pipeline/versions/in_use.csv` lists the version each stock uses. A stock that is not listed uses `original`, the first training. To go back to an older version, change it in that file and run `5_forecast.py`.

The trained models are not in this repo, only on the machine that runs the pipeline.
