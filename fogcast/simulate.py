"""SYNTHETIC data generator -- ONLY to smoke-test the pipeline offline.
Results on this data say nothing about real-world skill.
"""
import numpy as np
import pandas as pd
from scipy.signal import lfilter

from .config import ALL, RAW

rng = np.random.default_rng(1)


def ar1(n, phi, sigma):
    return lfilter([1], [1, -phi], rng.normal(0, sigma, n))


def main(years=7):
    idx = pd.date_range("2018-01-01", periods=24 * 365 * years, freq="h")
    n = len(idx)
    hl = (idx.hour + 3) % 24
    s = np.cos(2 * np.pi * (idx.dayofyear - 15) / 365.25)  # +1 winter
    shared_m = ar1(n, 0.985, 0.35)
    shared_w = ar1(n, 0.9, 1.0)
    for stn in ALL:
        m = shared_m + ar1(n, 0.95, 0.25)
        temp = 26 - 9 * s + 6 * np.cos(2 * np.pi * (hl - 15) / 24) + ar1(n, 0.9, 0.5)
        dew = np.minimum(17 - 5 * s + 3 * m, temp - 0.1)
        spd = np.clip(6 + 3 * np.cos(2 * np.pi * (hl - 14) / 24) + shared_w + ar1(n, 0.8, 1.2), 0, 30)
        ang = np.deg2rad((310 + 40 * np.tanh(ar1(n, 0.97, 0.3)) * 3) % 360)
        spread = temp - dew
        fog = np.zeros(n, bool)
        for i in range(1, n):
            night = hl[i] >= 21 or hl[i] <= 9
            if fog[i - 1]:
                fog[i] = spread[i] < 2.2 and spd[i] < 9
            else:
                fog[i] = night and spread[i] < 1.3 and spd[i] < 6 and rng.random() < 0.6
        vis = np.where(fog, rng.uniform(100, 900, n), np.where(spread < 2.5, rng.uniform(1500, 6000, n), 10000.0))
        vis = np.where(rng.random(n) < 0.03, rng.uniform(2500, 8000, n), vis)  # dust/haze
        sky = np.where(fog, "OVC", np.where(rng.random(n) < 0.1, "BKN", "CLR"))
        df = pd.DataFrame({
            "station": stn, "valid": idx.strftime("%Y-%m-%d %H:%M"),
            "tmpf": temp * 1.8 + 32, "dwpf": dew * 1.8 + 32, "relh": 100,
            "drct": np.round(np.rad2deg(ang)), "sknt": np.round(spd),
            "alti": 29.9 + ar1(n, 0.99, 0.01), "vsby": np.minimum(vis / 1609.34, 6.21),
            "skyc1": sky, "skyl1": np.where(sky == "OVC", 100, np.where(sky == "BKN", 3000, np.nan)),
            "wxcodes": np.where(fog, "FG", ""),
        })
        df.to_csv(RAW / f"metar_{stn}.csv", index=False)
        # fake "NWP": truth + noise/bias
        nt = temp + rng.normal(0, 1.2, n)
        nd = dew - 0.8 + rng.normal(0, 1.8, n)
        nwp = pd.DataFrame({
            "time": idx.strftime("%Y-%m-%dT%H:%M"), "temperature_2m": nt, "dew_point_2m": nd,
            "relative_humidity_2m": np.clip(100 * np.exp(-(nt - nd) / 8), 5, 100),
            "surface_pressure": 1010 + ar1(n, 0.99, 0.3), "cloud_cover_low": np.clip(40 * m + 20, 0, 100),
            "wind_speed_10m": np.clip(spd + rng.normal(0, 2, n), 0, 40),
            "wind_direction_10m": np.rad2deg(ang) % 360,
            "sea_surface_temperature": 24 - 7 * s,
        })
        nwp.to_csv(RAW / f"nwp_{stn}.csv", index=False)
        print(stn, "fog rate", fog.mean().round(4))


if __name__ == "__main__":
    main()
