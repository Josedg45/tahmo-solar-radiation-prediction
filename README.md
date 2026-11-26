# TAHMO Incoming Solar Radiation Prediction

LightGBM + pvlib pipeline for the TAHMO Incoming Solar Radiation Prediction Challenge on [Zindi](https://zindi.africa/).

It predicts incoming shortwave radiation (W/m²) at 15-minute intervals for the missing even months of the calibration year at 40 TAHMO weather stations in Africa.

**Result:** 5-fold month-based CV score of **~48.4** (`0.5 × |MBE| + 0.5 × RMSE`, lower is better).

## Why it works

Solar radiation is mostly physics plus clouds. The model gets a strong physical baseline from pvlib (what radiation *should* be under a clear sky at that place and time). The meteorological features then explain how far the real value falls below it, as a proxy for cloud cover.

The two most important features confirm this: extraterrestrial irradiance projected on the horizontal plane (`ghi_extra`) and absolute air mass (`airmass_abs`). Relative humidity and short-term temperature changes come next. Full ranking: [`results/feature_importance.csv`](results/feature_importance.csv).

## Project structure

```
src/
  solar_features.py      # pvlib clear-sky, solar geometry, time encodings, meteo lags
  build_features.py      # Train/Test CSV -> one feature pickle per station
  train_fold.py          # trains one CV fold (FOLD=1..5), resumable
  train_full.py          # final model on all training data
  make_submission.py     # 50/50 blend of full model + mean of fold models
  nasa_power_download.py # optional NASA POWER satellite data (not used by the model yet)
data/                    # put the Zindi CSVs here (not versioned)
artifacts/               # generated features, models and predictions (not versioned)
results/
  feature_importance.csv
```

## How to run

1. Download `Train.csv` and `Test.csv` from the competition page on Zindi and put them in `data/`. The competition data is not redistributed in this repository.
2. Install the dependencies and run the pipeline:

```bash
pip install -r requirements.txt
make all            # features -> 5 CV folds -> full model -> submission
```

You can also run each step separately: `make features`, `make folds`, `make full`, `make submission`. The submission is written to `artifacts/submission.csv`.

## Method

**Features**
- pvlib clear-sky irradiance (simplified Solis and Haurwitz), extraterrestrial GHI, air mass, solar zenith, azimuth and elevation.
- Cyclical encodings (sin/cos) of hour of day, day of year and month.
- Lags (15 min to 24 h), rolling means and first differences of temperature, humidity and precipitation.
- Station metadata: latitude, longitude, elevation, installation height, country.

**Validation:** 5-fold month-based CV. Each fold holds out odd months for validation and trains on the rest. All 40 stations appear in every training set, which mirrors the task (train on odd months, predict even months of the same stations).

**Model:** LightGBM regression, 200 rounds, `num_leaves=63`, `min_data_in_leaf=300`, `learning_rate=0.08`, feature and bagging fraction 0.8, `lambda_l2=1.0`, `seed=42`.

**Post-processing:** predictions are clipped at 0, and night rows (solar elevation ≤ 0) are set to 0.

## Next steps

- Join the NASA POWER all-sky data (`nasa_power_download.py`) into the feature set.
- Per-station, per-month bias correction on out-of-fold predictions to push `|MBE|` toward 0.
- Blend with XGBoost or CatBoost; try a larger model with a lower learning rate.
- Ineichen clear-sky model with Linke turbidity.

## Tools

Python, pandas, NumPy, LightGBM, pvlib, scikit-learn. Open-source only, fixed random seed for reproducibility.
