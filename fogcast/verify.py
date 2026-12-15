"""Accuracy tracking: (a) backtest on the last N days from the archive, (b) live verification log.
  python -m fogcast.verify backtest [days]   -> reports/backtest_accuracy.json
"""
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from . import config as cfg
from .calibrate import apply_calibration
from .config import ALL, DATA, MODELS, RAW, REPORTS
from .data import load_metar_hourly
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


# ---------------------------------------------------------------- verification page data
VERIFIED = DATA / "verified.csv"
SEASON_M = {10, 11, 12, 1, 2, 3}


def _near(o, t):
    """Near-miss hour: air saturated (T-Td <= 1 C) and visibility under 8 km, but not mist by the strict rule."""
    try:
        r = o.loc[t]
        return int(pd.notna(r["temp"]) and pd.notna(r["dew"]) and pd.notna(r["vis_m"])
                   and (r["temp"] - r["dew"]) <= 1.0 and r["vis_m"] < 8000)
    except Exception:  # noqa: BLE001
        return 0


def _episodes(times, gap=3):
    """Group sorted hourly timestamps into episodes (gap in hours allowed inside one)."""
    out, cur = [], []
    for t in sorted(times):
        if cur and (t - cur[-1]) > pd.Timedelta(hours=gap):
            out.append(cur)
            cur = []
        cur.append(t)
    if cur:
        out.append(cur)
    return out


def build_verification(obs_recent, out_path, now=None):
    """Accumulate matured forecasts in data/verified.csv and write the verification summary JSON."""
    now = now if now is not None else pd.Timestamp.utcnow().tz_localize(None)
    res = {"generated_utc": now.strftime("%Y-%m-%dT%H:%MZ"), "ready": False}
    cols = ["station", "issued_utc", "lead_h", "valid_utc", "p", "thr", "actual", "near"]
    ver = pd.read_csv(VERIFIED) if VERIFIED.exists() else pd.DataFrame(columns=cols)
    if LOG.exists():
        lg = pd.read_csv(LOG)
        lg["valid"] = pd.to_datetime(lg["valid_utc"].str.replace("Z", "", regex=False))
        have = set(zip(ver["station"], ver["issued_utc"], ver["lead_h"]))
        new = []
        for _, r in lg.iterrows():
            if (r["station"], r["issued_utc"], r["lead_h"]) in have or r["valid"] > now:
                continue
            o = obs_recent.get(r["station"])
            if o is not None and r["valid"] in o.index and pd.notna(o.loc[r["valid"], "mist"]):
                d = {k: r[k] for k in cols[:-2]}
                d["actual"] = int(o.loc[r["valid"], "mist"])
                d["near"] = _near(o, r["valid"]) if d["actual"] == 0 else 0
                new.append(d)
        if new:
            ver = pd.concat([ver, pd.DataFrame(new)], ignore_index=True)
    ver = ver.drop_duplicates(["station", "issued_utc", "lead_h"])
    if "near" not in ver.columns or ver["near"].isna().any():  # backfill rows written before near-miss existed
        def fill(r):
            if pd.notna(r.get("near")):
                return r["near"]
            o = obs_recent.get(r["station"])
            t = pd.to_datetime(str(r["valid_utc"]).replace("Z", ""))
            return _near(o, t) if (o is not None and r["actual"] == 0) else 0
        ver["near"] = ver.apply(fill, axis=1).astype(int)
    ver.to_csv(VERIFIED, index=False)
    if ver.empty:
        res["note"] = "لم تتوفر بعد توقعات مكتملة المقارنة بالرصد."
        Path(out_path).write_text(json.dumps(res, ensure_ascii=False))
        return res
    ver["valid"] = pd.to_datetime(ver["valid_utc"].str.replace("Z", "", regex=False))
    ver["issued"] = pd.to_datetime(ver["issued_utc"].str.replace("Z", "", regex=False))
    ver["hit"] = ver["p"] >= ver["thr"]
    ver["season"] = ver["valid"].dt.month.isin(SEASON_M)
    res.update(ready=True, since=ver["issued"].min().strftime("%Y-%m-%d"), n=int(len(ver)),
               days=int((ver["issued"].max() - ver["issued"].min()).days + 1),
               events=int(ver["actual"].sum()))
    s = ver[ver["season"]]
    res["season_n"] = int(len(s))
    def st2(g):
        o = _stats(g["actual"], g["hit"])
        fp_near = int((g["hit"] & (g["actual"] == 0) & (g["near"] == 1)).sum())
        o["near_misses"] = fp_near
        o["far_soft"] = round((o["false_alarms"] - fp_near) / (o["hits"] + o["false_alarms"]), 3) if (o["hits"] + o["false_alarms"]) else None
        return o
    res["by_lead"] = {str(int(h)): st2(g) for h, g in s.groupby("lead_h")}
    res["by_station"] = {st: st2(g) for st, g in s.groupby("station")}
    bins = [0, 0.1, 0.3, 0.5, 0.7, 1.0001]
    rel = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        g = s[(s["p"] >= lo) & (s["p"] < hi)]
        rel.append({"lo": lo, "hi": min(hi, 1.0), "n": int(len(g)),
                    "pred": round(float(g["p"].mean()), 3) if len(g) else None,
                    "obs": round(float(g["actual"].mean()), 3) if len(g) else None})
    res["reliability"] = rel
    # recent episodes (last 21 days), lead 6 and 12
    recent_cut = now - pd.Timedelta(days=21)
    ev, fa, nm = [], [], []
    for st, g in ver[ver["valid"] >= recent_cut].groupby("station"):
        ob = g[g["actual"] == 1]["valid"].unique()
        for ep in _episodes(pd.to_datetime(ob)):
            sel = g[g["valid"].isin(ep)]
            row = {"station": st, "start_local": (ep[0] + pd.Timedelta(hours=3)).strftime("%Y-%m-%d %H:%M"), "hours": len(ep)}
            for h in (6, 12):
                q = sel[sel["lead_h"] == h]
                row[f"p{h}"] = round(float(q["p"].max()), 2) if len(q) else None
                row[f"hit{h}"] = bool(q["hit"].any()) if len(q) else None
            ev.append(row)
        for near_flag, bucket in ((0, fa), (1, nm)):
            pr = g[(g["lead_h"] == 12) & g["hit"] & (g["actual"] == 0) & (g["near"] == near_flag)]["valid"].unique()
            for ep in _episodes(pd.to_datetime(pr)):
                sel = g[(g["lead_h"] == 12) & g["valid"].isin(ep)]
                bucket.append({"station": st, "start_local": (ep[0] + pd.Timedelta(hours=3)).strftime("%Y-%m-%d %H:%M"),
                               "hours": len(ep), "p12": round(float(sel["p"].max()), 2)})
    res["recent_events"] = sorted(ev, key=lambda r: r["start_local"], reverse=True)[:12]
    res["false_alarms"] = sorted(fa, key=lambda r: r["start_local"], reverse=True)[:8]
    res["near_misses"] = sorted(nm, key=lambda r: r["start_local"], reverse=True)[:8]
    Path(out_path).write_text(json.dumps(res, ensure_ascii=False))
    return res
