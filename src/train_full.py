"""Train final LightGBM on ALL training data (no holdout) for the leaderboard submission."""
import os, sys, time, json, glob
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"          # Zindi CSVs go here (not versioned)
ART_DIR = ROOT / "artifacts"      # generated features, models, predictions
CHUNK_DIR = ART_DIR / "feat_chunks"
PRED_DIR = ART_DIR / "fold_preds"; PRED_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR = ART_DIR / "fold_models"; MODEL_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
TARGET = "radiation (W/m2)"

DROP_COLS = ["ID", "timestamp", "station", "country", "station_name", TARGET]
LGBM_PARAMS = dict(
    objective="regression", metric="rmse",
    learning_rate=0.08, num_leaves=63, min_data_in_leaf=300,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=5,
    lambda_l2=1.0, verbose=-1, seed=SEED, n_jobs=-1, max_bin=127,
)


def load_part(part):
    files = sorted(glob.glob(str(CHUNK_DIR / f"{part}_*.pkl")))
    return pd.concat([pd.read_pickle(fp) for fp in files], ignore_index=True)


def main():
    t0 = time.time()
    train = load_part("train"); test = load_part("test")
    print(f"loaded train={train.shape} test={test.shape}  {time.time()-t0:.1f}s", flush=True)

    feature_cols = [c for c in train.columns if c not in DROP_COLS]
    y = train[TARGET].astype(np.float32).values
    X = train[feature_cols].astype(np.float32)
    Xt = test[feature_cols].astype(np.float32)

    t = time.time()
    dtr = lgb.Dataset(X, y)
    model = lgb.train(LGBM_PARAMS, dtr, num_boost_round=200,
                      callbacks=[lgb.log_evaluation(0)])
    print(f"trained {model.num_trees()} rounds in {time.time()-t:.1f}s", flush=True)

    test_pred = model.predict(Xt)
    np.save(PRED_DIR / "full_test_pred.npy", test_pred.astype(np.float32))
    model.save_model(str(MODEL_DIR / "lgbm_full.txt"))
    print(f"done, total {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
