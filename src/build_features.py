"""Build features and write one small pickle per station, to avoid being killed mid-write."""
import sys, time, os
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from solar_features import add_time_features, add_solar_features_for_station, add_meteo_lags

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"          # Zindi CSVs go here (not versioned)
ART_DIR = ROOT / "artifacts"      # generated features, models, predictions
CHUNK_DIR = ART_DIR / "feat_chunks"
CHUNK_DIR.mkdir(parents=True, exist_ok=True)
TARGET = "radiation (W/m2)"


def process_station(g: pd.DataFrame) -> pd.DataFrame:
    g = add_time_features(g)
    g = add_solar_features_for_station(g, fast=True)
    g = add_meteo_lags(g)
    return g


def main():
    """Write one pickle per station-part (train_<station>.pkl / test_<station>.pkl).

    Idempotent: skips stations whose pickles already exist on disk.
    """
    t0 = time.time()
    train = pd.read_csv(DATA_DIR / "Train.csv", parse_dates=["timestamp"])
    test  = pd.read_csv(DATA_DIR / "Test.csv",  parse_dates=["timestamp"])
    test[TARGET] = np.nan
    print(f"loaded {len(train):,}/{len(test):,}  {time.time()-t0:.1f}s", flush=True)

    train["station_code"] = train["station"].astype("category").cat.codes.astype(np.int16)
    test["station_code"]  = test["station"].astype("category").cat.codes.astype(np.int16)
    train["country_code"] = train["country"].astype("category").cat.codes.astype(np.int16)
    test["country_code"]  = test["country"].astype("category").cat.codes.astype(np.int16)

    def write_part(part: str, df: pd.DataFrame):
        for stn, grp in df.groupby("station", sort=False):
            out = CHUNK_DIR / f"{part}_{stn}.pkl"
            if out.exists() and out.stat().st_size > 1000:
                continue
            g = process_station(grp)
            if "station_name" in g.columns: g = g.drop(columns=["station_name"])
            for c in g.columns:
                if g[c].dtype == np.float64: g[c] = g[c].astype(np.float32)
                elif g[c].dtype == np.int64: g[c] = g[c].astype(np.int32)
            tmp = out.with_suffix(".pkl.tmp")
            g.to_pickle(tmp)
            tmp.rename(out)
            print(f"  wrote {out.name} {g.shape}", flush=True)

    write_part("train", train)
    write_part("test",  test)
    print(f"DONE  total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
