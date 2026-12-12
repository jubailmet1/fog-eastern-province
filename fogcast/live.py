"""Live forecast -> forecast.json (read by the phone page).
Needs internet: latest METAR (IEM) + NWP forecast (Open-Meteo) and the trained models in models/.
  python -m fogcast.live [out.json]
"""
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd

from . import config as cfg
from .config import ALL, MODELS
from .data import parse_metar, parse_nwp
from .features import build_features
from .calibrate import apply_calibration
from .fetch import fetch_metar_df, fetch_open_meteo
from . import verify

NAMES = {"OEDF": "الدمام", "OEDR": "الظهران", "OEAH": "الأحساء", "OEJB": "الجبيل", "OEPA": "القيصومة"}
MIST_H = [3, 6, 9, 12, 15, 18, 21, 24]
FOG_H = [3, 6, 12, 24]
SEASON = {10, 11, 12, 1, 2, 3}


def fetch_live_nwp(stations):
    """One Open-Meteo request for all stations (avoids rate limits)."""
    from .config import COORDS
    from .fetch import OM_VARS, _get
    params = {"latitude": ",".join(str(COORDS[s][0]) for s in stations),
              "longitude": ",".join(str(COORDS[s][1]) for s in stations),
              "hourly": ",".join(OM_VARS), "wind_speed_unit": "kn", "timezone": "GMT",
              "past_days": 3, "forecast_days": 3}
    j = _get("https://api.open-meteo.com/v1/forecast", params).json()
    if isinstance(j, dict):
        j = [j]
    return {s: parse_nwp(pd.DataFrame(r["hourly"])) for s, r in zip(stations, j)}


def level(p, thr):
    if p >= max(2 * thr, 0.6):
        return "high"
    if p >= thr:
        return "moderate"
    if p >= thr / 2:
        return "low"
    return "none"


def load_replay(asof):
    """Replay mode: use saved archives as if it were `asof` (UTC). Adds the real outcomes for checking."""
    from .config import RAW
    from .data import load_metar_hourly
    full = {s: load_metar_hourly(s) for s in ALL if (RAW / f"metar_{s}.csv").exists()}
    obs = {s: o[o.index <= asof] for s, o in full.items() if o.index.max() >= asof}
    nwp = {s: parse_nwp(pd.read_csv(RAW / f"nwpfc_{s}.csv")) for s in cfg.TARGETS if s in obs}
    return obs, nwp, full


def main(out="forecast.json", asof=None):
    now = pd.Timestamp(asof) if asof else pd.Timestamp.utcnow().tz_localize(None).floor("h")
    obs, nwp, full = {}, {}, None
    if asof:
        obs, nwp, full = load_replay(now)
    for s in ([] if asof else ALL):
        try:
            df = fetch_metar_df(s, (now - pd.Timedelta(days=4)).normalize(), now + pd.Timedelta(days=1))
            if len(df):
                o = parse_metar(df)
                if o.index.max() >= now - pd.Timedelta(hours=12):  # only stations with fresh data
                    obs[s] = o
        except Exception as e:  # noqa: BLE001
            print("METAR fail", s, str(e)[:80])
    targets = [s for s in cfg.TARGETS if s in obs]
    if not asof:
        nwp = fetch_live_nwp(targets)
    res = {"generated_utc": now.strftime("%Y-%m-%dT%H:%MZ"), "replay": bool(asof), "stations": {}}
    models = {t: {h: joblib.load(MODELS / f"live_{t}_h{h:02d}.joblib") for h in hs}
              for t, hs in (("mist", MIST_H), ("fog", FOG_H))}
    calibs = {(t, h): joblib.load(MODELS / f"calib_{t}_h{h:02d}.joblib")
              for t, hs in (("mist", MIST_H),) for h in hs}
    for s in cfg.TARGETS:
        if s not in targets:
            res["stations"][s] = {"name": NAMES[s], "available": False}
            continue
        o = obs[s].dropna(how="all")
        last = o.dropna(subset=["temp", "dew"]).iloc[-1] if len(o) else None
        entry = {"name": NAMES[s], "available": True, "last_obs_utc": o.index.max().strftime("%Y-%m-%dT%H:%MZ"),
                 "now": {}, "mist": [], "fog": []}
        if last is not None:
            entry["now"] = {"vis_m": None if pd.isna(last["vis_m"]) else float(last["vis_m"]),
                            "temp": round(float(last["temp"]), 1), "dew": round(float(last["dew"]), 1),
                            "wind_kt": None if pd.isna(last["spd"]) else round(float(last["spd"]), 0),
                            "mist_now": bool(obs[s]["mist"].dropna().iloc[-1]) if obs[s]["mist"].notna().any() else None}
        for t, hs in (("mist", MIST_H), ("fog", FOG_H)):
            cfg.TARGET = t
            for h in hs:
                b = models[t][h]
                X = build_features(obs, nwp, s, h, with_label=False)
                x = X.dropna(subset=["vis_log", "spread"]).iloc[[-1]]
                p = float(b["model"].predict_proba(x.reindex(columns=b["cols"]))[:, 1][0])
                thr = b["thr"]
                if (t, h) in calibs:  # calibrated probabilities (mist only)
                    p = float(apply_calibration(calibs[(t, h)], [p])[0])
                    thr = calibs[(t, h)]["thr"]
                valid = x.index[0] + pd.Timedelta(hours=h)
                actual = None
                if full is not None and valid in full[s].index and pd.notna(full[s].loc[valid, t]):
                    actual = bool(full[s].loc[valid, t])
                entry[t].append({"lead_h": h, "actual": actual, "valid_utc": valid.strftime("%Y-%m-%dT%H:%MZ"),
                                 "valid_local": (valid + pd.Timedelta(hours=3)).strftime("%Y-%m-%d %H:%M"),
                                 "p": round(p, 3), "level": level(p, thr), "thr": round(thr, 2),
                                 "in_season": int(valid.month) in SEASON})
        entry["issued_utc"] = x.index[0].strftime("%Y-%m-%dT%H:%MZ")
        res["stations"][s] = entry
    # accuracy: archive backtest (precomputed) + live verification of logged forecasts
    from .config import REPORTS
    acc = {"backtest": None, "live": None}
    try:
        acc["backtest"] = json.loads((REPORTS / "backtest_accuracy.json").read_text())
    except Exception:  # noqa: BLE001
        pass
    if not asof:
        try:
            verify.log_forecast(res)
            recent = {}
            for s in targets:
                recent[s] = parse_metar(fetch_metar_df(s, (now - pd.Timedelta(days=35)).normalize(), now + pd.Timedelta(days=1)))
            acc["live"] = verify.live_accuracy(recent)
            try:
                verify.build_verification(recent, str(Path(out).parent / "verification.json"))
            except Exception as e:  # noqa: BLE001
                print("verification page skipped:", str(e)[:100])
        except Exception as e:  # noqa: BLE001
            print("verification skipped:", str(e)[:100])
    res["accuracy"] = acc
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False)[:600])


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--asof=")]
    asof = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--asof=")), None)
    main(args[0] if args else "forecast.json", asof)
