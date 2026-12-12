"""Loading and cleaning of METAR (Iowa Mesonet CSV format) and NWP point data."""
import numpy as np
import pandas as pd

from .config import FOG_M, MIST_M, RAW


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def parse_metar(df: pd.DataFrame) -> pd.DataFrame:
    """IEM ASOS CSV -> clean hourly frame (UTC, naive index).

    Columns: vis_m (hourly MIN visibility), temp, dew (C), spd (kt), u, v (kt),
    pres (hPa), ceil (ft, 12000 = none).
    """
    df = df.copy()
    df["valid"] = pd.to_datetime(df["valid"], utc=True, format="mixed").dt.tz_localize(None)
    for c in ["tmpf", "dwpf", "drct", "sknt", "alti", "vsby", "skyl1"]:
        df[c] = _num(df[c]) if c in df else np.nan
    spd = df["sknt"]
    rad = np.deg2rad(df["drct"])
    u = -spd * np.sin(rad)
    v = -spd * np.cos(rad)
    light = df["drct"].isna() & (spd <= 4)  # VRB / calm
    u = u.where(~light, 0.0)
    v = v.where(~light, 0.0)
    cover = df["skyc1"].astype(str).str.strip().isin(["BKN", "OVC", "VV"])
    ceil = np.where(cover, df["skyl1"].fillna(100), 12000.0)
    wx = df["wxcodes"].fillna("").astype(str) if "wxcodes" in df else pd.Series("", index=df.index)
    dust = wx.str.contains(r"DU|SA|DS|SS|FU|PO", regex=True)  # dust / sand / smoke: NOT fog
    fgcode = wx.str.contains("FG")
    vis_m = df["vsby"] * 1609.34
    spread = (df["tmpf"] - df["dwpf"]) / 1.8
    # FOG = low visibility caused by moisture, not dust: vis < 1000 m, no dust code,
    # and (coded FG or temperature-dewpoint spread <= 3 C).
    fog = ((vis_m < FOG_M) & ~dust & (fgcode | (spread <= 3.0))).astype(float).where(vis_m.notna())
    brcode = wx.str.contains("BR")
    # MIST (includes fog): vis <= 5 km, no dust code, and moisture evidence (FG/BR code or small spread)
    mist = ((vis_m <= MIST_M) & ~dust & (fgcode | brcode | (spread <= 2.0))).astype(float).where(vis_m.notna())
    mist = np.maximum(mist, fog)
    d = pd.DataFrame(
        {
            "fog": fog,
            "mist": mist,
            "dust": dust.astype(float),
            "vis_m": vis_m,
            "temp": (df["tmpf"] - 32) / 1.8,
            "dew": (df["dwpf"] - 32) / 1.8,
            "spd": spd,
            "u": u,
            "v": v,
            "pres": df["alti"] * 33.8639,
            "ceil": ceil,
        }
    )
    d.index = df["valid"].dt.round("h")
    g = d.groupby(level=0)
    out = g.last()  # last non-null per column
    out["vis_m"] = g["vis_m"].min()
    out["fog"] = g["fog"].max()
    out["mist"] = g["mist"].max()
    out["dust"] = g["dust"].max()
    out = out.sort_index()
    out = out[~out.index.duplicated()]
    full = pd.date_range(out.index.min(), out.index.max(), freq="h")
    return out.reindex(full)


def load_metar_hourly(stn: str) -> pd.DataFrame:
    p = RAW / f"metar_{stn}.csv"
    df = pd.read_csv(p, na_values=["M", " M"], low_memory=False)
    return parse_metar(df)


def load_nwp(stn: str):
    """Hourly NWP/reanalysis point data (Open-Meteo columns) or None."""
    p = RAW / f"nwp_{stn}.csv"
    if not p.exists():
        return None
    return parse_nwp(pd.read_csv(p))


def parse_nwp(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time").sort_index()
    df = df[~df.index.duplicated()]
    return df
