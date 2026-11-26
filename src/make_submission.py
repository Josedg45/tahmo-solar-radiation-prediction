"""Ensemble v2 fold predictions (and optional full-data model) into submission.csv."""
import glob, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"          # Zindi CSVs go here (not versioned)
ART_DIR = ROOT / "artifacts"      # generated features, models, predictions
PRED_DIR = ART_DIR / "fold_preds"
CHUNK_DIR = ART_DIR / "feat_chunks"


def main():
    pred_files = sorted(glob.glob(str(PRED_DIR / "fold*_test_pred.npy")))
    full_pred = PRED_DIR / "full_test_pred.npy"
    fold_preds = np.stack([np.load(f) for f in pred_files], axis=0)
    print(f"averaging {len(pred_files)} V2 fold predictions")

    if full_pred.exists() and full_pred.stat().st_size > 1000:
        full = np.load(full_pred)
        print("including full-data model as 0.5 weight")
        # 50% full-data + 50% mean of fold preds
        preds = 0.5 * full + 0.5 * fold_preds.mean(axis=0)
    else:
        preds = fold_preds.mean(axis=0)
    preds = np.clip(preds, 0.0, None)

    # Read test chunks for IDs and nighttime masking
    test_files = sorted(glob.glob(str(CHUNK_DIR / "test_*.pkl")))
    test = pd.concat([pd.read_pickle(f) for f in test_files], ignore_index=True)
    assert len(test) == len(preds), f"mismatch {len(test)} vs {len(preds)}"

    night = (test["solar_elevation"].values <= 0)
    preds = np.where(night, 0.0, preds)

    sub = pd.DataFrame({"ID": test["ID"].values,
                        "TargetMBE": preds,
                        "TargetRMSE": preds})
    sub.to_csv(ART_DIR / "submission.csv", index=False)
    print(f"wrote submission.csv  rows={len(sub):,}")
    print(f"prediction stats: min={preds.min():.3f}  max={preds.max():.3f}  mean={preds.mean():.3f}")

    diag_files = sorted(glob.glob(str(PRED_DIR / "fold*_diag.json")))
    fold_rmse, fold_mbe = [], []
    for f in diag_files:
        d = json.loads(open(f).read())
        fold_rmse.append(d["rmse"]); fold_mbe.append(d["mbe"])
        print(f"  {Path(f).name}: RMSE={d['rmse']:.3f}  MBE={d['mbe']:+.3f}  rounds={d['best_iteration']}  val_months={d.get('val_months')}")
    if fold_rmse:
        rmse_mean = float(np.mean(fold_rmse))
        mbe_mean  = float(np.mean(np.abs(fold_mbe)))
        score     = 0.5 * mbe_mean + 0.5 * rmse_mean
        print(f"\nCV mean RMSE={rmse_mean:.3f}  |MBE|={mbe_mean:.3f}  weighted-score≈{score:.3f}")


if __name__ == "__main__":
    main()
