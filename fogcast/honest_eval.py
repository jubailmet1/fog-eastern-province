"""Honest evaluation: train on ERA5 (reanalysis) years, test on later years using REAL archived
forecasts (Open-Meteo historical-forecast). (ERA5 files end in 2022, so they cannot be used for the test years.)

  python -m fogcast.honest_eval --target mist --train-end 2021-12-31 --val-end 2022-11-30 --test-start 2023-01-01
"""
import argparse
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from . import config as cfg
from .config import ALL, HORIZONS, RAW, REPORTS
from .data import load_metar_hourly, parse_nwp
from .features import build_dataset, feature_cols
from .train import best_threshold, climatology, contingency


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="mist")
    ap.add_argument("--horizons", type=int, nargs="*", default=[3, 6, 12, 18, 24])
    ap.add_argument("--train-end", default="2021-12-31")
    ap.add_argument("--val-end", default="2022-11-30")
    ap.add_argument("--test-start", default="2023-01-01")
    ap.add_argument("--season", type=int, nargs="*", default=[10, 11, 12, 1, 2, 3])
    ap.add_argument("--tag", default="_honest")
    a = ap.parse_args()
    cfg.TARGET = a.target
    obs = {s: load_metar_hourly(s) for s in ALL if (RAW / f"metar_{s}.csv").exists()}
    tg = [s for s in cfg.TARGETS if s in obs]
    era = {s: parse_nwp(pd.read_csv(RAW / f"nwp_{s}.csv")) for s in tg}
    fc = {s: parse_nwp(pd.read_csv(RAW / f"nwpfc_{s}.csv")) for s in tg}
    print("stations:", list(obs))
    rows = []
    for h in a.horizons:
        d_era = build_dataset(obs, era, h)
        d_fc = build_dataset(obs, fc, h)
        sea = lambda d: d[d["valid_month"].isin(a.season)] if a.season else d
        d_era, d_fc = sea(d_era), sea(d_fc)
        gap = pd.Timedelta(hours=h)
        tr = d_era[d_era.index <= pd.Timestamp(a.train_end)]
        va = d_era[(d_era.index > pd.Timestamp(a.train_end) + gap) & (d_era.index <= pd.Timestamp(a.val_end))]
        te_fc = d_fc[d_fc.index >= pd.Timestamp(a.test_start)]
        te_era = d_era[d_era.index >= pd.Timestamp(a.test_start)]
        cols = feature_cols(d_era)
        m = lgb.LGBMClassifier(n_estimators=1500, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0,
                               random_state=0, verbose=-1, n_jobs=2)
        m.fit(tr[cols], tr.y, eval_set=[(va[cols], va.y)], eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(60, verbose=False)])
        thr = best_threshold(va.y, m.predict_proba(va[cols])[:, 1])
        for name, te in (("REAL_forecasts", te_fc),):
            p = m.predict_proba(te[cols])[:, 1]
            pod, far, csi = contingency(te.y, p >= thr)
            pp = contingency(te.y, te[f"{a.target}_now"].fillna(0) >= 0.5)
            b, bc = brier_score_loss(te.y, p), brier_score_loss(te.y, climatology(tr, te))
            rows.append({"lead_h": h, "nwp_in_test": name, "test_hours": len(te), "event_hours": int(te.y.sum()),
                         "POD": pod, "FAR": far, "CSI": csi, "CSI_persistence": pp[2],
                         "BSS_vs_clim": 1 - b / bc, "PR_AUC": average_precision_score(te.y, p), "thr": round(thr, 2)})
        print(f"h={h} done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(REPORTS / f"metrics{a.tag}_{a.target}.csv", index=False)
    pd.set_option("display.width", 220)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
