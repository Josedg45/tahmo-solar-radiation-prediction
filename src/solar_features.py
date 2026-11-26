"""
Solar / temporal feature engineering for TAHMO Solar Radiation Challenge.
Uses pvlib to compute clear-sky GHI, solar position, extraterrestrial radiation, etc.
"""
import numpy as np
import pandas as pd
import pvlib


def add_time_features(df: pd.DataFrame, ts_col: str = "timestamp") -> pd.DataFrame:
    """Add cyclical and integer time features."""
    out = df.copy()
    ts = pd.to_datetime(out[ts_col])
    out["hour"] = ts.dt.hour
    out["minute"] = ts.dt.minute
    out["dayofyear"] = ts.dt.dayofyear
    out["month"] = ts.dt.month
    out["dayofweek"] = ts.dt.dayofweek
    out["year"] = ts.dt.year

    # Continuous hour of day (0..24)
    hod = out["hour"] + out["minute"] / 60.0
    out["hour_of_day"] = hod

    # Cyclical encodings
    out["hod_sin"] = np.sin(2 * np.pi * hod / 24.0)
    out["hod_cos"] = np.cos(2 * np.pi * hod / 24.0)
    out["doy_sin"] = np.sin(2 * np.pi * out["dayofyear"] / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * out["dayofyear"] / 365.25)
    out["mon_sin"] = np.sin(2 * np.pi * out["month"] / 12.0)
    out["mon_cos"] = np.cos(2 * np.pi * out["month"] / 12.0)
    return out


def add_solar_features_for_station(group: pd.DataFrame, fast: bool = True) -> pd.DataFrame:
    """
    Compute solar position + clear-sky GHI/DNI/DHI + extraterrestrial radiation
    for one station group.  Times are treated as UTC (consistent across the dataset).
    """
    g = group.sort_values("timestamp").copy()
    lat = float(g["latitude"].iloc[0])
    lon = float(g["longitude"].iloc[0])
    elev = float(g["elevation"].iloc[0])

    times = pd.DatetimeIndex(g["timestamp"]).tz_localize("UTC")

    # Solar position - ephemeris is ~10x faster than NREL and accurate to within ~0.01°
    method = "ephemeris" if fast else "nrel_numpy"
    sp = pvlib.solarposition.get_solarposition(
        times, latitude=lat, longitude=lon, altitude=elev, method=method,
    )
    g["solar_zenith"] = sp["zenith"].values.astype(np.float32)
    g["solar_apparent_zenith"] = sp["apparent_zenith"].values.astype(np.float32)
    g["solar_azimuth"] = sp["azimuth"].values.astype(np.float32)
    g["solar_elevation"] = sp["elevation"].values.astype(np.float32)
    g["solar_apparent_elevation"] = sp["apparent_elevation"].values.astype(np.float32)

    # cos(zenith) - the geometric factor relating extraterrestrial radiation
    # to the horizontal surface; this is the strongest single predictor.
    cosz = np.cos(np.radians(sp["zenith"].values))
    g["cos_zenith"] = np.clip(cosz, 0.0, 1.0).astype(np.float32)

    # Extraterrestrial radiation on a horizontal surface
    extra = pvlib.irradiance.get_extra_radiation(times).values
    g["dni_extra"] = extra.astype(np.float32)
    g["ghi_extra"] = np.clip(extra * cosz, 0.0, None).astype(np.float32)

    # Simplified Solis clear-sky (no aerosol data required) - strong "common baseline"
    cs = pvlib.clearsky.simplified_solis(apparent_elevation=sp["apparent_elevation"])
    g["cs_ghi"] = cs["ghi"].values.astype(np.float32)
    g["cs_dni"] = cs["dni"].values.astype(np.float32)
    g["cs_dhi"] = cs["dhi"].values.astype(np.float32)

    # Haurwitz clear-sky GHI (zenith-only, very fast)
    haur = pvlib.clearsky.haurwitz(sp["apparent_zenith"])
    g["cs_ghi_haurwitz"] = haur["ghi"].values.astype(np.float32)

    # Airmass (atmospheric path length) - useful diffuse-light feature
    airmass_rel = pvlib.atmosphere.get_relative_airmass(sp["apparent_zenith"])
    airmass_abs = pvlib.atmosphere.get_absolute_airmass(
        airmass_rel, pvlib.atmosphere.alt2pres(elev)
    )
    g["airmass_abs"] = airmass_abs.values.astype(np.float32)

    # Daylight flags
    g["is_day"] = (g["solar_elevation"] > 0).astype(np.int8)
    g["is_twilight"] = ((g["solar_elevation"] > -6) & (g["solar_elevation"] <= 0)).astype(np.int8)
    return g


def add_solar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorised wrapper that processes each station separately."""
    out_parts = []
    for station, grp in df.groupby("station", sort=False):
        out_parts.append(add_solar_features_for_station(grp))
    return pd.concat(out_parts, ignore_index=False).sort_index()


def add_meteo_lags(df: pd.DataFrame, group_col: str = "station") -> pd.DataFrame:
    """Add lag and rolling features for temperature, humidity, precipitation."""
    out = df.sort_values([group_col, "timestamp"]).copy()
    meteo_cols = ["temperature (degrees Celsius)", "relativehumidity (-)", "precipitation (mm)"]
    rename = {"temperature (degrees Celsius)": "temp",
              "relativehumidity (-)": "rh",
              "precipitation (mm)": "precip"}
    g = out.groupby(group_col, sort=False)
    for col in meteo_cols:
        short = rename[col]
        # Lags (15-min intervals) - past values only to avoid leakage
        for lag in (1, 2, 4, 8, 16, 96):  # 15min, 30min, 1h, 2h, 4h, 24h
            out[f"{short}_lag{lag}"] = g[col].shift(lag)
        # Rolling means (past)
        for window in (4, 16, 96):  # 1h, 4h, 24h
            out[f"{short}_rollmean{window}"] = g[col].shift(1).rolling(window, min_periods=1).mean().reset_index(0, drop=True)
        # Diff features
        out[f"{short}_diff1"] = g[col].diff(1)
        out[f"{short}_diff4"] = g[col].diff(4)
    return out
