"""V2 trainer: month-based folds (NOT station-based).

Since each station appears in both train and test (odd vs even months),
the proper validation is to hold out one or more odd months at a time
while keeping all 40 stations represented in training.

Each train+save fits in ~30s so each call can do one fold.
"""
import os, sys, time, json, glob
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_squared_error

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

# Odd months that exist in TRAIN
ODD_MONTHS = [1, 3, 5, 7, 9, 11]

# Map: which odd months go to which fold (5 folds; we group 1-2 months per fold)
FOLD_MONTHS = {
    1: [1],
    2: [3],
    3: [5],
    4: [7, 9],
    5: [11],
}


def load_part(part):
    files = sorted(glob.glob(str(CHUNK_DIR / f"{part}_*.pkl")))
    return pd.concat([pd.read_pickle(fp) for fp in files], ignore_index=True)


def main():
    fold_id = int(os.environ.get("FOLD", "1"))
    val_months = FOLD_MONTHS[fold_id]
    print(f"FOLD={fold_id} val_months={val_months}", flush=True)
    t0 = time.time()

    train = load_part("train"); test = load_part("test")
    print(f"loaded train={train.shape} test={test.shape}  {time.time()-t0:.1f}s", flush=True)

    feature_cols = [c for c in train.columns if c not in DROP_COLS]
    y = train[TARGET].astype(np.float32).values
    X = train[feature_cols].astype(np.float32)
    Xt = test[feature_cols].astype(np.float32)

    # Fold mask: validate on rows in `val_months`, train on the rest
    val_mask = train["month"].isin(val_months).values
    tr_mask = ~val_mask
    print(f"train_rows={tr_mask.sum():,} val_rows={val_mask.sum():,}", flush=True)

    t = time.time()
    dtr = lgb.Dataset(X[tr_mask], y[tr_mask])
    model = lgb.train(LGBM_PARAMS, dtr, num_boost_round=200,
                      callbacks=[lgb.log_evaluation(0)])
    print(f"trained {model.num_trees()} rounds in {time.time()-t:.1f}s", flush=True)

    p_va = np.clip(model.predict(X[val_mask]), 0, None)
    rmse = float(np.sqrt(mean_squared_error(y[val_mask], p_va)))
    mbe  = float(np.mean(p_va - y[val_mask]))
    print(f"fold {fold_id}: RMSE={rmse:.3f} MBE={mbe:+.3f}", flush=True)

    test_pred = model.predict(Xt)
    np.save(PRED_DIR / f"fold{fold_id}_test_pred.npy", test_pred.astype(np.float32))

    model.save_model(str(MODEL_DIR / f"lgbm_fold{fold_id}.txt"))
    (PRED_DIR / f"fold{fold_id}_diag.json").write_text(json.dumps({
        "rmse": rmse, "mbe": mbe, "best_iteration": model.num_trees(),
        "val_months": val_months, "elapsed_s": time.time() - t0,
    }, indent=2))
    print(f"saved fold{fold_id}, total {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
