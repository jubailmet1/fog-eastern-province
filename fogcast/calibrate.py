"""Probability calibration (Platt scaling) fitted on the validation year, checked on the hold-out.
Saves models/calib_<target>_h<lead>.joblib with {coef, intercept, thr} and writes reports/calibration_<target>.csv.
  python -m fogcast.calibrate --target mist
"""
import argparse
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from . import config as cfg
from .config import ALL, MODELS, RAW, REPORTS
from .data import load_metar_hourly
from .features import build_dataset
from .final_train import SEASON, merged_nwp
from .train import best_threshold, contingency

warnings.filterwarnings("ignore")


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def apply_calibration(c, p):
    z = c["coef"] * logit(np.asarray(p, dtype=float)) + c["intercept"]
    return 1 / (1 + np.exp(-z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="mist")
    ap.add_argument("--horizons", type=int, nargs="*", default=None)
    a = ap.parse_args()
    cfg.TARGET = a.target
    hs = a.horizons or ([3, 6, 9, 12, 15, 18, 21, 24] if a.target == "mist" else [3, 6, 12, 24])
    obs = {s: load_metar_hourly(s) for s in ALL if (RAW / f"metar_{s}.csv").exists()}
    nwp = {s: merged_nwp(s) for s in cfg.TARGETS if s in obs}
    rows, rel = [], []
    for h in hs:
        b = joblib.load(MODELS / f"live_{a.target}_h{h:02d}.joblib")
        d = build_dataset(obs, nwp, h)
        d = d[d["valid_month"].isin(SEASON)]
        gap = pd.Timedelta(hours=h)
        va = d[(d.index >= pd.Timestamp("2025-04-01")) & (d.index <= pd.Timestamp("2026-03-31") - gap)]
        ho = d[d.index >= pd.Timestamp("2026-04-01")]
        pv = b["model"].predict_proba(va.reindex(columns=b["cols"]))[:, 1]
        ph = b["model"].predict_proba(ho.reindex(columns=b["cols"]))[:, 1]
        lr = LogisticRegression(C=100.0).fit(logit(pv).reshape(-1, 1), va.y)
        c = {"coef": float(lr.coef_[0][0]), "intercept": float(lr.intercept_[0])}
        pvc, phc = apply_calibration(c, pv), apply_calibration(c, ph)
        c["thr"] = best_threshold(va.y, pvc)
        joblib.dump(c, MODELS / f"calib_{a.target}_h{h:02d}.joblib")
        raw_c = contingency(ho.y, ph >= b["thr"])
        cal_c = contingency(ho.y, phc >= c["thr"])
        rows.append({"target": a.target, "lead_h": h, "brier_raw": brier_score_loss(ho.y, ph),
                     "brier_cal": brier_score_loss(ho.y, phc), "csi_raw": raw_c[2], "csi_cal": cal_c[2],
                     "pod_cal": cal_c[0], "far_cal": cal_c[1], "thr_cal": round(c["thr"], 2)})
        bins = pd.cut(phc, [0, .05, .15, .3, .5, .7, .9, 1.0001], include_lowest=True)
        g = pd.DataFrame({"bin": bins, "p": phc, "y": ho.y.values}).groupby("bin", observed=True)
        for k, x in g:
            rel.append({"target": a.target, "lead_h": h, "bin": str(k), "n": len(x),
                        "mean_pred": x.p.mean(), "observed": x.y.mean()})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(REPORTS / f"calibration_{a.target}.csv", index=False)
    pd.DataFrame(rel).to_csv(REPORTS / f"reliability_{a.target}.csv", index=False)


if __name__ == "__main__":
    main()
