# Tadawul Forecaster

Forecasts the next 5 closing prices of Saudi stocks with deep learning models. ICS619 graduation project, KFUPM.

Online app: https://ics619-stockpred.streamlit.app

## Run the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app only displays saved forecasts. It does not run any model. `time_app.py [url] [runs]` measures its loading time.

## Run the pipeline

```bash
pip install -r requirements-pipeline.txt
```

`run_daily.sh` and `run_train.sh` use the Python set in their `PY=` line.

| When | Command |
|---|---|
| Daily, after the market closes | `bash run_daily.sh` |
| Train new stocks | `bash run_train.sh all`, or `bash run_train.sh ADC STC` |
| Retrain on recent data | `python pipeline/2_train.py --retrain --tickers all` |

| Script | What it does | Arguments |
|---|---|---|
| `1_fetch.py` | Downloads prices from Yahoo Finance | `--tickers`, `--out` |
| `2_train.py` | Trains the models of each stock, or retrains the selected one | `--tickers`, `--data`, `--out`, `--retrain` |
| `3_select.py` | Selects the best model for each stock on 2023 data | `--results` |
| `4_forecast.py` | Forecasts the next 5 closes | `--results`, `--data` |

`--tickers` takes trading names or `all`. The default is the ten stocks of the original study. `pipeline/full/` holds the earlier version with 19 candidate models.

## Models

Each stock has its own model, chosen from seven: BiRNN, GRU, LSTM and the four averages of them. The input is the last 5 days of 34 price indicators.

## Model versions

Each retraining is saved in `results_pipeline/versions/<date>/`, and older versions are kept. A new version is used only if it beats the current one on the last year of data.

`results_pipeline/versions/in_use.csv` lists the version each stock uses. `original` means the first models, trained up to 2022. To go back to an older version, change it in that file and run `4_forecast.py`.

The trained models are not in this repo, only on the machine that runs the pipeline.
