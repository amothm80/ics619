# Tadawul Forecaster

Forecasts the next 5 closing prices of ten Saudi stocks with deep learning models. ICS619 graduation project, KFUPM.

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

The run scripts use the Python set in their `PY=` line.

| When | Command |
|---|---|
| Once, to train the models | `bash run_train.sh` |
| Daily, around midnight | `bash run_daily.sh` |
| Regularly, to update the models | `bash run_retrain.sh` |

| Script | What it does | Arguments |
|---|---|---|
| `pipeline/common.py` | Settings and functions shared by the other scripts | |
| `pipeline/1_fetch.py` | Downloads the prices from Yahoo Finance | `--tickers`, `--out` |
| `pipeline/2_train.py` | Trains the networks of each stock, or retrains its selected model | `--tickers`, `--data`, `--out`, `--retrain` |
| `pipeline/3_select.py` | Selects the best model of each stock | `--results` |
| `pipeline/4_forecast.py` | Forecasts the next 5 closes | `--results`, `--data` |
| `time_app.py` | Measures the loading time of the online app | `[url] [runs]` |

`--tickers` takes trading names, for example `--tickers ADC STC`. The default is all ten stocks, listed in `common.py`.

`pipeline/full/` holds the earlier version with 19 candidate models.

## How it works

1. **Input:** the last 5 days of 34 price features (4 prices and 30 technical indicators).
2. **Networks:** a BiRNN, a GRU and an LSTM are trained for each stock on all prices from June 2013 up to a year ago.
3. **Selection:** there are seven candidate models: the three networks and their four averages. Each stock uses the one with the lowest error on the last year.
4. **Output:** the closing prices of the next 5 trading days.

## Model versions

Retraining updates only the selected model of each stock. Each run is saved in `results_pipeline/versions/<date>/`, and older versions are kept. A new version is used only if it beats the current one on the last year.

`results_pipeline/versions/in_use.csv` lists the version each stock uses. A stock that is not listed uses `original`, the first training. To go back to an older version, change it in that file and run `4_forecast.py`.

The trained models are not in this repo, only on the machine that runs the pipeline.
