# ICS619: Saudi stock forecasting with ensemble deep learning

Replication of Baamer & Aljamaan (2026). `CLAUDE.md` describes the methodology and the project decisions. `findings.md` logs the decisions and results of the hand-built pipeline.

## Setup

```bash
source .venv/bin/activate
```

Packages used: pandas, NumPy, pandas-ta-classic, scikit-learn, TensorFlow/Keras, statsmodels, XGBoost, SciPy, yfinance, matplotlib.

Data:
- `data/Tadawul_stcks.csv`: Kaggle "Saudi Stock Exchange (Tadawul)" (`salwaalzahrani/saudi-stock-exchange-tadawul`). Download it by hand. `pipeline.py` needs it.
- `data/yfinance/<symbol>.SR.csv`: Yahoo Finance daily history. `pipeline_yahoo.py` downloads a symbol's file the first time it is needed, then reads the cache.

`data/` and `*.csv` are git-ignored.

## Run everything

`commands` runs the three scripts in order. Run it from the repo root:

```bash
python pipeline.py ; python pipeline_yahoo.py ; \
python rankings_per_day.py results ; python rankings_per_day.py results_yahoo
```

Every script builds its paths from its own folder, so it runs from any working directory. Relative folders passed as arguments (`--out`, `results_dir`) are also read from the script's folder.

## Scripts

| Script | Arguments | Reads | Writes |
|---|---|---|---|
| `pipeline.py` | none | `data/Tadawul_stcks.csv` | `results/<TICKER>_{val,test,winloss}.csv`, `results/<TICKER>_preds.npz` |
| `pipeline_yahoo.py` | `[--tickers NAME ...] [--out DIR]` | `data/yfinance/<symbol>.SR.csv` (downloaded if missing) | `<out>/<TICKER>_{val,test,winloss}.csv`, `<out>/<TICKER>_preds.npz`, `<out>/models/<TICKER>/` |
| `rankings_per_day.py` | `[results_dir]` (default `results/` next to the script) | `<results_dir>/*_preds.npz` | `<results_dir>/wilcoxon_per_day_pairs.csv`, `<results_dir>/wilcoxon_per_day_ranking.csv` |

### `pipeline.py`: Kaggle reproduction (frozen)

```bash
python pipeline.py
```

This is the reproduction run on the paper's data and period. It is frozen: do not change it. New work goes into `pipeline_yahoo.py`.

For each of the ten paper tickers, it runs the full framework:

1. **Clean.** Trading-day rows only, zero-volume rows dropped. A missing open is set to the previous close. A missing high or low is set to the max or min of the previous and current close.
2. **Features.** Every pandas-ta-classic indicator with `length=5, lookahead=False`. It keeps the paper's 34 features and drops warm-up rows.
3. **Split.** Train up to 2015-12-31, validation 2016, test 2017-01-01 to 2020-03-05.
4. **Scale.** Separate `StandardScaler`s for X and Close, fitted on train only.
5. **Windows.** w=5 inputs, h=5 outputs, stride 1, built inside each split.
6. **Base models.** BiRNN-128, GRU-16 and LSTM-16. The units were chosen by mean validation MSE over {16, 32, 64, 128, 256} and seeds 1 to 3 (`findings.md`). Training uses Adam lr 1e-3, MSE, batch 10% of train, up to 1000 epochs, and early stopping on validation (patience 20, best weights restored). Seed 42, with op determinism on.
7. **Averages.** AVG(B,G,L), AVG(B,G), AVG(B,L) and AVG(G,L).
8. **Stacking.** Walk-forward out-of-fold predictions. The first 40% of train windows is never predicted. The rest is cut into 5 blocks. For each block, the base models are fitted on all earlier windows and early-stopped on the 250 windows before the block. A 5-window gap sits on each side of the early-stopping slice. Meta-learners (ANN 128-64-32, GRU-128, LSTM-128) train on the OOF set and early-stop on validation, which uses the full-train base predictions. That gives 4 combinations × 3 meta-learners = 12 `STK_*` models.
9. **Baselines.**
   - `Naive`: the last close.
   - `RW drift`: the last close plus k × the mean daily change on train.
   - `RW (paper)`: the authors' version, with drift from the window's last 5 closes.
   - `ARIMA (paper)`: the authors' version, one ARIMA(5,1,0) forecast from the end of train, repeated for every window.
   - `ARIMA`: ARIMA(p,1,q) with p and q in {0,1,2} chosen by AIC on train, giving a 5-step dynamic forecast from each window.
   - `XGBoost`: XGBoost on the flattened windows.
   - `GRU-256`: GRU-256 (Aseeri, 2023).
10. **Scoring.** MAE, MSE, RMSE and MRE in SAR, on validation and on test. Pairwise Wilcoxon signed-rank tests on RMSE over non-overlapping 5-step test windows, Holm-corrected within the ticker (α = 0.05). A significant pair is a win for the model with the lower median difference. A pair that is not significant is a tie.

A ticker whose `_preds.npz` already exists is skipped, so a crashed run can be resumed. To rerun a ticker, delete its files. This script saves only metrics and test forecasts, not the fitted models and scalers; `pipeline_yahoo.py` saves those.

Outputs per ticker:
- `<TICKER>_val.csv`, `<TICKER>_test.csv`: one row per model, with columns `MAE, MSE, RMSE, MRE`.
- `<TICKER>_winloss.csv`: `win, loss, tie, win_rate` per model, over that ticker's test windows.
- `<TICKER>_preds.npz`: `y_true` and one array per model, each of shape (n_test_windows, 5), in SAR.

### `pipeline_yahoo.py`: same framework on Yahoo data

```bash
python pipeline_yahoo.py                                   # all ten into results_yahoo/
python pipeline_yahoo.py --tickers ADC --out results_yahoo_test
python pipeline_yahoo.py --tickers "EMAAR EC" STC          # quote names that have a space
python pipeline_yahoo.py --help
```

| Argument | Default | Meaning |
|---|---|---|
| `--tickers NAME ...` | all ten paper tickers (`SYMBOLS`) | Trading names to run. An unknown name stops the run before any training. |
| `--out DIR` | `results_yahoo/` next to the script | Results folder. A relative path is read from the script's folder. |

Same steps and models as `pipeline.py`. What changes:

- **Data.** Yahoo `<symbol>.SR`, Close (split-adjusted, not dividend-adjusted). Rows start on 2013-06-29, after the Tadawul weekend change; Yahoo's earlier history is not clean. GACO's 10:6 capital reduction on 2017-02-14 is applied by hand, because Yahoo has no split record for it (`MISSING_SPLITS`).
- **Split.** Train up to 2022-12-31, validation 2023, test 2024-01-01 to yesterday. The test end moves with the run date, so rerun into a fresh `--out` folder to compare like with like. In practice the test ends on the last day in the cached CSVs, which `config.json` records as `last_date`.
- **Cache.** Each `data/yfinance/<symbol>.SR.csv` is downloaded once. To refresh, delete the file, or call `load_yahoo(..., refresh=True)`.

- **Import.** Importing the script runs nothing (no download, no folders), so the app can reuse `load_yahoo`, `prepare`, `make_windows` and the other functions.

Outputs per ticker, in `<out>/`: the same four files as `pipeline.py`, plus everything needed to forecast later, in `<out>/models/<TICKER>/`:
- `B.keras`, `G.keras`, `L.keras`: base models trained on the full training split.
- `STK_<ANN|GRU|LSTM>(<combo>).keras`: the 12 stacking meta-learners. Their input is the base models' predictions, stacked in the order given by `stacking_inputs` in `config.json`.
- `GRU-256.keras`, `XGBoost.json`: the learned baselines.
- `x_scaler.joblib`, `y_scaler.joblib`: the train-only scalers for the 34 features and for Close.
- `config.json`: Yahoo symbol, feature order, base-model units (`chosen`), `w`, `h`, split dates, `last_date` (last day of data actually used), ARIMA order, seed, `stacking_inputs`.

Averages are not saved as models: AVG(...) is the mean of the saved base models' forecasts. The files are written before the CSVs and `_preds.npz`, so a ticker counts as done only when everything is saved. About 13 MB per ticker. `models/` is git-ignored.

### `rankings_per_day.py`: Wilcoxon ranking per forecast day

```bash
python rankings_per_day.py                 # results/ next to the script
python rankings_per_day.py results_yahoo   # any folder of *_preds.npz files
```

| Argument | Default | Meaning |
|---|---|---|
| `results_dir` (positional, optional) | `<script folder>/results` | Folder that holds `<TICKER>_preds.npz` files. A relative path is read from the script's folder. |

For each ticker, forecast day (1 to 5) and model pair, it computes the RMSE over non-overlapping blocks of 5 forecasts and runs a Wilcoxon signed-rank test. Identical forecasts get p = 1. One Holm correction (α = 0.05) covers every test across tickers and days. A significant pair is a win for the model with the lower mean RMSE. A pair that is not significant is a tie. `Naive`, `RW drift` and `ARIMA` are left out (`EXCLUDE`), so the paper versions of the random walk and ARIMA stand in for them.

Outputs:
- `wilcoxon_per_day_pairs.csv`: `ticker, day, model_a, model_b, p, rmse_a, rmse_b, significant`.
- `wilcoxon_per_day_ranking.csv`: `win, loss, tie, win_rate_%` per model, sorted by win rate. The same table is printed.

It exits with an error if the folder has no `*_preds.npz` files.

## Notebooks

`pipeline.ipynb`, `pipeline_new.ipynb` and `pipeline_yahoo.ipynb` are the step-by-step notebooks the scripts came from. They hold the per-step checks and sweeps behind `findings.md`.
