"""Accuracy tracking: (a) backtest on the last N days from the archive, (b) live verification log.
  python -m fogcast.verify backtest [days]   -> reports/backtest_accuracy.json
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd

from . import config as cfg
from .calibrate import apply_calibration
from .config import ALL, DATA, MODELS, RAW, REPORTS
from .data import load_metar_hourly, parse_metar
from .features import build_dataset
from .final_train import merged_nwp

LOG = DATA / "forecast_log.csv"
MIST_H = [3, 6, 9, 12, 15, 18, 21, 24]


def _stats(y, pred):
    y = np.asarray(y).astype(bool)
    pred = np.asarray(pred).astype(bool)
    tp = int((y & pred).sum()); fp = int((~y & pred).sum()); fn = int((y & ~pred).sum())
    f = lambda a, b: round(a / b, 3) if b else None
    return {"n": int(len(y)), "events": int(y.sum()), "hits": tp, "misses": fn, "false_alarms": fp,
            "pod": f(tp, tp + fn), "far": f(fp, tp + fp), "csi": f(tp, tp + fp + fn)}


def backtest(days=30):
    cfg.TARGET = "mist"
    obs = {s: load_metar_hourly(s) for s in ALL if (RAW / f"metar_{s}.csv").exists()}
    nwp = {s: merged_nwp(s) for s in cfg.TARGETS if s in obs}
    end = min(nwp[s].index.max() for s in nwp)
    out = {"kind": "backtest", "days": days, "by_lead": {}}
    start = end - pd.Timedelta(days=days + 1)
    for h in MIST_H:
        b = joblib.load(MODELS / f"live_mist_h{h:02d}.joblib")
        c = joblib.load(MODELS / f"calib_mist_h{h:02d}.joblib")
        d = build_dataset(obs, nwp, h)
        d = d[(d.index >= start) & (d.index <= end - pd.Timedelta(hours=h))]
        p = apply_calibration(c, b["model"].predict_proba(d.reindex(columns=b["cols"]))[:, 1])
        out["by_lead"][str(h)] = _stats(d.y, p >= c["thr"])
    ev = [v["events"] for v in out["by_lead"].values()]
    out["period"] = [start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")]
    out["events_max"] = max(ev)
    return out


def log_forecast(res):
    rows = []
    for s, e in res["stations"].items():
        if not e.get("available"):
            continue
        for x in e["mist"]:
            rows.append({"station": s, "issued_utc": e["issued_utc"], "lead_h": x["lead_h"],
                         "valid_utc": x["valid_utc"], "p": x["p"], "thr": x["thr"]})
    df = pd.DataFrame(rows)
    if LOG.exists():
        df = pd.concat([pd.read_csv(LOG), df])
    df.drop_duplicates(["station", "issued_utc", "lead_h"]).to_csv(LOG, index=False)


def live_accuracy(obs_recent, days=30):
    """Compare logged forecasts with what METAR later showed."""
    if not LOG.exists():
        return None
    lg = pd.read_csv(LOG)
    lg["valid"] = pd.to_datetime(lg["valid_utc"].str.replace("Z", "", regex=False))
    lg["issued"] = pd.to_datetime(lg["issued_utc"].str.replace("Z", "", regex=False))
    lg = lg[lg["issued"] >= lg["issued"].max() - pd.Timedelta(days=days)]
    acts = []
    for _, r in lg.iterrows():
        o = obs_recent.get(r["station"])
        a = np.nan
        if o is not None and r["valid"] in o.index and pd.notna(o.loc[r["valid"], "mist"]):
            a = o.loc[r["valid"], "mist"]
        acts.append(a)
    lg["actual"] = acts
    lg = lg[lg["actual"].notna()]
    if lg.empty:
        return {"kind": "live", "by_lead": {}, "n_forecasts": 0}
    out = {"kind": "live", "days": days, "n_forecasts": int(len(lg)),
           "since": lg["issued"].min().strftime("%Y-%m-%d"), "by_lead": {}}
    for h, g in lg.groupby("lead_h"):
        out["by_lead"][str(int(h))] = _stats(g["actual"], g["p"] >= g["thr"])
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "backtest":
        r = backtest(int(sys.argv[2]) if len(sys.argv) > 2 else 30)
        (REPORTS / "backtest_accuracy.json").write_text(json.dumps(r, ensure_ascii=False))
        print(json.dumps(r, ensure_ascii=False, indent=1))
