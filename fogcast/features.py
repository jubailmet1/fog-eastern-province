"""Feature engineering. One row = (station, issue time t, lead h).

Predictors come only from information available at t (latest observations of the
target and neighbouring stations) plus NWP values at the *valid* time t+h.
Target: fog or mist (see config.TARGET) during hour t+h.
"""
import numpy as np
import pandas as pd

from . import config as cfg
from .config import ALL, FOG_M, LOCAL_UTC_OFFSET, TARGETS


def _state(o: pd.DataFrame) -> pd.DataFrame:
    """Per-station state variables at each hour (short gaps forward-filled)."""
    ff = o.ffill(limit=3)
    vis = o["vis_m"].ffill(limit=2)
    f = pd.DataFrame(index=o.index)
    f["vis_log"] = np.log10(vis.clip(50, 10000))
    fog = o["fog"].ffill(limit=2)
    mist = o["mist"].ffill(limit=2)
    f["mist_now"] = mist
    f["mist_hrs24"] = mist.rolling(24, min_periods=12).sum()
    f["mist_hrs6"] = mist.rolling(6, min_periods=3).sum()
    f["dust_now"] = o["dust"].ffill(limit=2)
    f["dust_hrs24"] = o["dust"].rolling(24, min_periods=12).sum()
    f["fog_now"] = fog
    f["spread"] = ff["temp"] - ff["dew"]
    f["temp"] = ff["temp"]
    f["spd"] = ff["spd"]
    f["u"] = ff["u"]
    f["v"] = ff["v"]
    f["pres"] = ff["pres"]
    f["ceil_log"] = np.log10(ff["ceil"].clip(100, 12000))
    f["rh"] = 100 * np.exp(
        17.625 * ff["dew"] / (243.04 + ff["dew"]) - 17.625 * ff["temp"] / (243.04 + ff["temp"])
    )
    # short-term trends
    f["spread_d3"] = f["spread"] - f["spread"].shift(3)
    f["temp_d3"] = f["temp"] - f["temp"].shift(3)
    f["pres_d3"] = f["pres"] - f["pres"].shift(3)
    f["dew_d6"] = (ff["dew"] - ff["dew"].shift(6))
    f["spread_min6"] = f["spread"].rolling(6, min_periods=3).min()
    # fog memory
    f["fog_hrs24"] = fog.rolling(24, min_periods=12).sum()
    f["fog_hrs6"] = fog.rolling(6, min_periods=3).sum()
    f["vis_min12_log"] = f["vis_log"].rolling(12, min_periods=6).min()
    return f


def _nwp_state(n: pd.DataFrame) -> pd.DataFrame:
    s = pd.DataFrame(index=n.index)
    s["spread"] = n["temperature_2m"] - n["dew_point_2m"]
    s["rh"] = n["relative_humidity_2m"]
    s["spd"] = n["wind_speed_10m"]
    rad = np.deg2rad(n["wind_direction_10m"])
    s["u"] = -n["wind_speed_10m"] * np.sin(rad)
    s["v"] = -n["wind_speed_10m"] * np.cos(rad)
    s["cloud_low"] = n["cloud_cover_low"]
    s["pres"] = n["surface_pressure"]
    if "sea_surface_temperature" in n and n["sea_surface_temperature"].notna().any():
        s["sst_gap"] = n["temperature_2m"] - n["sea_surface_temperature"]
    return s


def build_features(obs: dict, nwp: dict, target: str, h: int, with_label: bool = True) -> pd.DataFrame:
    """obs: station -> hourly METAR frame; nwp: station -> NWP frame or None."""
    o = obs[target]
    st = _state(o)
    X = st.copy()

    # neighbouring / upstream stations at issue time
    for n in ALL:
        if n == target or n not in obs:
            continue
        s = _state(obs[n]).reindex(X.index)
        X[f"{n}_spread"] = s["spread"]
        X[f"{n}_vis_log"] = s["vis_log"]
        X[f"{n}_u"] = s["u"]
        X[f"{n}_v"] = s["v"]

    # NWP at the valid time (t+h), and change relative to the issue time
    if nwp.get(target) is not None:
        ns = _nwp_state(nwp[target])
        valid = ns.shift(-h).reindex(X.index).add_suffix("_nwp")
        issue = ns.reindex(X.index)
        X = X.join(valid)
        X["spread_nwp_change"] = X["spread_nwp"] - issue["spread"]
        X["rh_nwp_change"] = X["rh_nwp"] - issue["rh"]
        X["spread_bias_now"] = st["spread"] - issue["spread"]  # obs minus NWP now

    # calendar / diurnal features at the valid time (local time)
    vt = X.index + pd.Timedelta(hours=h)
    hl = (vt.hour + LOCAL_UTC_OFFSET) % 24
    X["hour_sin"] = np.sin(2 * np.pi * hl / 24)
    X["hour_cos"] = np.cos(2 * np.pi * hl / 24)
    doy = vt.dayofyear
    X["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    X["lead"] = h
    X["station"] = pd.Categorical([target] * len(X), categories=TARGETS)

    X["valid_hour_local"] = hl
    X["valid_month"] = vt.month

    if with_label:
        y = o[cfg.TARGET].shift(-h)
        X["y"] = y
        X = X[X["y"].notna() & X["vis_log"].notna() & X["spread"].notna()]
    return X


def build_dataset(obs: dict, nwp: dict, h: int) -> pd.DataFrame:
    parts = [build_features(obs, nwp, t, h) for t in TARGETS if t in obs]
    df = pd.concat(parts)
    df.index.name = "issue_time"
    return df.sort_index()


META_COLS = ["y", "valid_hour_local", "valid_month", "lead"]


def feature_cols(df: pd.DataFrame):
    return [c for c in df.columns if c not in ("y", "valid_hour_local", "valid_month")]
