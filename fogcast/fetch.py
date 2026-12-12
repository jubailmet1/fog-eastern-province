"""Download METAR (Iowa Environmental Mesonet) and NWP point data (Open-Meteo).

Usage:
  python -m fogcast.fetch --start 2018-01-01 --end 2025-12-31
  python -m fogcast.fetch --start 2018-01-01 --end 2025-12-31 --nwp-source forecast_archive
Run it on a machine with normal internet access.
"""
import argparse
import io
import time

import pandas as pd
import requests

from .config import ALL, COORDS, RAW

IEM = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
IEM_VARS = ["tmpf", "dwpf", "relh", "drct", "sknt", "alti", "vsby", "skyc1", "skyl1", "wxcodes"]
OM_VARS = [
    "temperature_2m", "dew_point_2m", "relative_humidity_2m", "surface_pressure",
    "cloud_cover_low", "wind_speed_10m", "wind_direction_10m",
]


def _get(url, params, tries=6, timeout=120):
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 429:  # rate limited: wait longer
                time.sleep(15 * (i + 1))
                continue
            r.raise_for_status()
            return r
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                raise
            time.sleep(3 * (i + 1))
    raise RuntimeError("rate limited: " + url)


def fetch_metar_df(stn: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    params = {
        "station": stn, "data": IEM_VARS, "tz": "Etc/UTC", "format": "onlycomma",
        "latlon": "no", "missing": "M", "trace": "T", "direct": "no",
        "report_type": [3, 4],
        "year1": start.year, "month1": start.month, "day1": start.day,
        "year2": end.year, "month2": end.month, "day2": end.day,
    }
    r = _get(IEM, params)
    return pd.read_csv(io.StringIO(r.text), na_values=["M"], low_memory=False)


def fetch_metar_history(stn, start, end):
    parts = []
    for y in range(start.year, end.year + 1):
        a = max(start, pd.Timestamp(y, 1, 1))
        b = min(end, pd.Timestamp(y, 12, 31)) + pd.Timedelta(days=1)
        parts.append(fetch_metar_df(stn, a, b))
        print(f"  METAR {stn} {y}: {len(parts[-1])} rows")
    df = pd.concat(parts).drop_duplicates(["station", "valid"])
    df.to_csv(RAW / f"metar_{stn}.csv", index=False)


def fetch_open_meteo(stn, start=None, end=None, source="era5", past_days=3, forecast_days=3, sst=False):
    lat, lon = COORDS[stn]
    base = {"latitude": lat, "longitude": lon, "hourly": ",".join(OM_VARS),
            "wind_speed_unit": "kn", "timezone": "GMT"}
    if source == "era5":
        url = "https://archive-api.open-meteo.com/v1/archive"
        base.update(start_date=str(start.date()), end_date=str(end.date()))
    elif source == "forecast_archive":  # archived real forecasts (since ~2022)
        url = "https://historical-forecast-api.open-meteo.com/v1/forecast"
        base.update(start_date=str(start.date()), end_date=str(end.date()))
    elif source == "live":
        url = "https://api.open-meteo.com/v1/forecast"
        base.update(past_days=past_days, forecast_days=forecast_days)
    else:
        raise ValueError(source)
    j = _get(url, base).json()["hourly"]
    df = pd.DataFrame(j)
    if not sst:
        return df
    # sea surface temperature (optional; NaN for inland points)
    try:
        mp = {"latitude": lat, "longitude": lon, "hourly": "sea_surface_temperature", "timezone": "GMT"}
        if source == "live":
            mp.update(past_days=past_days, forecast_days=forecast_days)
            murl = "https://marine-api.open-meteo.com/v1/marine"
        else:
            mp.update(start_date=str(start.date()), end_date=str(end.date()))
            murl = "https://marine-api.open-meteo.com/v1/marine"
        m = pd.DataFrame(_get(murl, mp).json()["hourly"])
        df = df.merge(m, on="time", how="left")
    except Exception as e:  # noqa: BLE001
        print(f"  (no SST for {stn}: {e})")
    return df


def fetch_nwp_history(stn, start, end, source):
    parts = []
    for y in range(start.year, end.year + 1):
        a = max(start, pd.Timestamp(y, 1, 1))
        b = min(end, pd.Timestamp(y, 12, 31))
        parts.append(fetch_open_meteo(stn, a, b, source))
        time.sleep(1.0)  # be polite to the free API
    df = pd.concat(parts).drop_duplicates("time")
    df.to_csv(RAW / f"nwp_{stn}.csv", index=False)
    print(f"  NWP {stn}: {len(df)} hourly rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--nwp-source", default="era5", choices=["era5", "forecast_archive"])
    ap.add_argument("--skip-nwp", action="store_true")
    ap.add_argument("--stations", nargs="*", default=ALL)
    ap.add_argument("--resume", action="store_true", help="skip stations already downloaded")
    a = ap.parse_args()
    s, e = pd.Timestamp(a.start), pd.Timestamp(a.end)
    for stn in a.stations:
        print("Station", stn)
        try:
            if not (a.resume and (RAW / f"metar_{stn}.csv").exists()):
                fetch_metar_history(stn, s, e)
            if not a.skip_nwp and not (a.resume and (RAW / f"nwp_{stn}.csv").exists()):
                fetch_nwp_history(stn, s, e, a.nwp_source)
        except Exception as ex:  # noqa: BLE001
            print(f"  !! {stn} failed: {ex}  (continuing)")
    print("done ->", RAW)


if __name__ == "__main__":
    main()
