"""Live forecast: fog probability for the next 3..24 h at each Eastern Province airport.

Needs internet: latest METAR (IEM) + NWP forecast (Open-Meteo). Run:  python -m fogcast.predict
"""
import joblib
import pandas as pd

from .config import ALL, HORIZONS, MODELS, TARGETS
from .data import parse_metar, parse_nwp
from .features import build_features
from .fetch import fetch_metar_df, fetch_open_meteo


def level(p, thr):
    if p >= max(2 * thr, 0.6):
        return "high"
    if p >= thr:
        return "moderate"
    if p >= thr / 2:
        return "low"
    return "none"


def main():
    now = pd.Timestamp.utcnow().tz_localize(None)
    obs = {s: parse_metar(fetch_metar_df(s, (now - pd.Timedelta(days=4)).normalize(), now + pd.Timedelta(days=1)))
           for s in ALL}
    nwp = {s: parse_nwp(fetch_open_meteo(s, source="live")) for s in ALL}
    rows = []
    for h in HORIZONS:
        bundle = joblib.load(MODELS / f"fog_h{h:02d}.joblib")
        for t in TARGETS:
            X = build_features(obs, nwp, t, h, with_label=False)
            x = X.dropna(subset=["vis_log", "spread"]).iloc[[-1]]
            p = float(bundle["model"].predict_proba(x[bundle["cols"]])[:, 1][0])
            valid = x.index[0] + pd.Timedelta(hours=h)
            rows.append({"station": t, "issued_utc": x.index[0], "valid_utc": valid,
                         "valid_local": valid + pd.Timedelta(hours=3), "lead_h": h,
                         "p_fog": round(p, 3), "alert": level(p, bundle["thr"])})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv("latest_forecast.csv", index=False)


if __name__ == "__main__":
    main()
