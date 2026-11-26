"""
Download NASA POWER hourly data for all TAHMO stations.

Run this LOCALLY (not in the Cowork sandbox) where NASA POWER is reachable.
Output: nasa_power_hourly.parquet  -- merge into the pipeline via features_pipeline.py

Usage:
    python nasa_power_download.py
"""
import os
import time
import json
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"          # Zindi CSVs go here (not versioned)
ART_DIR = ROOT / "artifacts"      # generated features, models, predictions
ART_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = ART_DIR / "nasa_power_hourly.parquet"


# NASA POWER hourly parameters (community=RE for solar/renewable energy)
POWER_PARAMS = [
    "ALLSKY_SFC_SW_DWN",     # All-sky surface shortwave (W/m^2) -- the global "ground truth" proxy
    "CLRSKY_SFC_SW_DWN",     # Clear-sky surface shortwave (W/m^2)
    "ALLSKY_KT",             # Clearness index
    "CLOUD_AMT",             # Cloud amount (%)
    "T2M",                   # 2 m air temperature (C)
    "RH2M",                  # 2 m relative humidity (%)
    "PRECTOTCORR",           # Precipitation (mm/hr)
    "PS",                    # Surface pressure (kPa)
    "WS2M",                  # 2 m wind speed (m/s)
]


def fetch_station_year(lat: float, lon: float, year: int, retries: int = 3) -> pd.DataFrame:
    """Fetch one station-year of NASA POWER hourly data."""
    url = "https://power.larc.nasa.gov/api/temporal/hourly/point"
    params = {
        "parameters": ",".join(POWER_PARAMS),
        "community": "RE",
        "longitude": lon,
        "latitude": lat,
        "start": f"{year}0101",
        "end": f"{year}1231",
        "format": "JSON",
    }
    last_err = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=120)
            r.raise_for_status()
            j = r.json()
            param_data = j["properties"]["parameter"]
            df = pd.DataFrame(param_data)
            df.index = pd.to_datetime(df.index, format="%Y%m%d%H", utc=True)
            df.index.name = "timestamp"
            df = df.reset_index()
            # NASA POWER fill value
            df = df.replace(-999.0, pd.NA)
            return df
        except Exception as e:
            last_err = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch ({lat},{lon},{year}) after {retries} attempts: {last_err}")


def main():
    train = pd.read_csv(DATA_DIR / "Train.csv", parse_dates=["timestamp"])
    test  = pd.read_csv(DATA_DIR / "Test.csv",  parse_dates=["timestamp"])
    all_df = pd.concat([train[["station","latitude","longitude","timestamp"]],
                        test[["station","latitude","longitude","timestamp"]]], ignore_index=True)
    all_df["year"] = all_df["timestamp"].dt.year
    pairs = (all_df.groupby(["station","latitude","longitude","year"])
                   .size().reset_index().drop(columns=0))

    print(f"Need to fetch {len(pairs)} station-year combinations.")
    rows = []
    for _, row in tqdm(pairs.iterrows(), total=len(pairs)):
        df = fetch_station_year(row["latitude"], row["longitude"], int(row["year"]))
        df["station"] = row["station"]
        rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(OUT_FILE, index=False)
    print(f"Wrote {OUT_FILE}  ({len(out):,} rows)")


if __name__ == "__main__":
    main()
