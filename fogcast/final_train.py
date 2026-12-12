"""Train the models used by the live page: ERA5 until 2022-11, archived real forecasts after.
Train <= 2025-03-31 | validation 2025-04..2026-03 (threshold) | hold-out 2026-04.. (reported).
"""
import argparse
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config as cfg
from .config import ALL, MODELS, RAW, REPORTS
from .data import load_metar_hourly, parse_nwp
from .features import build_dataset, feature_cols
from .train import best_threshold, contingency

warnings.filterwarnings("ignore")
SEASON = [10, 11, 12, 1, 2, 3]


def merged_nwp(s):
    era = parse_nwp(pd.read_csv(RAW / f"nwp_{s}.csv"))
    fc = parse_nwp(pd.read_csv(RAW / f"nwpfc_{s}.csv"))
    cut = pd.Timestamp("2022-12-01")
    return pd.concat([era[era.index < cut], fc[fc.index >= cut]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="mist")
    ap.add_argument("--horizons", type=int, nargs="*", default=[3, 6, 9, 12, 15, 18, 21, 24])
    a = ap.parse_args()
    cfg.TARGET = a.target
    obs = {s: load_metar_hourly(s) for s in ALL if (RAW / f"metar_{s}.csv").exists()}
    nwp = {s: merged_nwp(s) for s in cfg.TARGETS if s in obs}
    rows = []
    for h in a.horizons:
        d = build_dataset(obs, nwp, h)
        d = d[d["valid_month"].isin(SEASON)]
        gap = pd.Timedelta(hours=h)
        tr = d[d.index <= pd.Timestamp("2025-03-31") - gap]
        va = d[(d.index >= pd.Timestamp("2025-04-01")) & (d.index <= pd.Timestamp("2026-03-31") - gap)]
        ho = d[d.index >= pd.Timestamp("2026-04-01")]
        cols = feature_cols(d)
        m = lgb.LGBMClassifier(n_estimators=1200, learning_rate=0.04, num_leaves=15, min_child_samples=40,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0,
                               random_state=0, verbose=-1, n_jobs=2)
        m.fit(tr[cols], tr.y, eval_set=[(va[cols], va.y)], eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(60, verbose=False)])
        thr = best_threshold(va.y, m.predict_proba(va[cols])[:, 1])
        p = m.predict_proba(ho[cols])[:, 1]
        pod, far, csi = contingency(ho.y, p >= thr)
        rows.append({"target": a.target, "lead_h": h, "holdout_event_hours": int(ho.y.sum()), "holdout_hours": len(ho),
                     "thr": round(thr, 2), "POD": pod, "FAR": far, "CSI": csi, "trees": int(m.best_iteration_ or 0)})
        joblib.dump({"model": m, "thr": thr, "cols": cols, "lead": h, "target": a.target},
                    MODELS / f"live_{a.target}_h{h:02d}.joblib", compress=3)
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(REPORTS / f"final_{a.target}.csv", index=False)


if __name__ == "__main__":
    main()
