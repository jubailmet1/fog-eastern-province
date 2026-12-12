"""Train one LightGBM model per lead time (3..24 h), evaluate on the last year.

Time-based split (never random): train | validation (1 year) | test (1 year).
The decision threshold is tuned on validation (max CSI) and frozen for test.
"""
import argparse
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*")

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .config import ALL, HORIZONS, MODELS, REPORTS
from .data import load_metar_hourly, load_nwp
from .features import build_dataset, feature_cols


def contingency(y, pred):
    y = np.asarray(y).astype(bool)
    pred = np.asarray(pred).astype(bool)
    tp = int((y & pred).sum()); fp = int((~y & pred).sum()); fn = int((y & ~pred).sum())
    pod = tp / (tp + fn) if tp + fn else np.nan
    far = fp / (tp + fp) if tp + fp else np.nan
    csi = tp / (tp + fp + fn) if tp + fp + fn else np.nan
    return pod, far, csi


def best_threshold(y, p):
    best, thr = -1, 0.5
    for t in np.linspace(0.02, 0.9, 89):
        csi = contingency(y, p >= t)[2]
        if np.nan_to_num(csi) > best:
            best, thr = np.nan_to_num(csi), t
    return float(thr)


def climatology(train, df):
    """P(fog) by station x valid local hour x month, from training years only."""
    key = ["station", "valid_hour_local", "valid_month"]
    g = train.groupby(key, observed=True)["y"].mean().rename("clim").reset_index()
    out = df[key].reset_index(drop=True).merge(g, on=key, how="left")
    return out["clim"].fillna(train["y"].mean()).values


def load_all():
    obs = {s: load_metar_hourly(s) for s in ALL if (s and (load_path_exists(s)))}
    nwp = {s: load_nwp(s) for s in obs}
    return obs, nwp


def load_path_exists(s):
    from .config import RAW
    return (RAW / f"metar_{s}.csv").exists()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="*", default=HORIZONS)
    ap.add_argument("--test-days", type=int, default=365)
    ap.add_argument("--val-days", type=int, default=365)
    ap.add_argument("--season", type=int, nargs="*", default=None,
                    help="restrict to these valid-time months, e.g. --season 10 11 12 1 2 3")
    ap.add_argument("--tag", default="")
    ap.add_argument("--target", default="fog", choices=["fog", "mist"],
                    help="fog: FG vis<1000m | mist: FG or BR vis<=5000m (no dust)")
    a = ap.parse_args()
    from . import config as cfg
    cfg.TARGET = a.target
    obs, nwp = load_all()
    use_nwp = all(v is not None for v in nwp.values())
    print("stations:", list(obs), "| NWP features:", use_nwp)

    rows = []
    for h in a.horizons:
        if h > 24:
            raise SystemExit("max lead is 24h by design")
        df = build_dataset(obs, nwp, h)
        if a.season:
            df = df[df["valid_month"].isin(a.season)]
        t_end = df.index.max()
        test_start = t_end - pd.Timedelta(days=a.test_days)
        val_start = test_start - pd.Timedelta(days=a.val_days)
        gap = pd.Timedelta(hours=h)  # avoid leakage across split boundaries
        tr = df[df.index < val_start - gap]
        va = df[(df.index >= val_start) & (df.index < test_start - gap)]
        te = df[df.index >= test_start]
        cols = feature_cols(df)
        print(f"h={h:>2}  train={len(tr)} (fog {tr.y.mean():.3%})  val={len(va)}  test={len(te)} (fog {te.y.mean():.3%})")

        m = lgb.LGBMClassifier(
            n_estimators=1500, learning_rate=0.03, num_leaves=15, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0,
            random_state=0, verbose=-1, n_jobs=2,
        )
        m.fit(tr[cols], tr.y, eval_set=[(va[cols], va.y)], eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(60, verbose=False)])
        pv, pt = m.predict_proba(va[cols])[:, 1], m.predict_proba(te[cols])[:, 1]
        thr = best_threshold(va.y, pv)

        clim_te = climatology(tr, te)
        pod, far, csi = contingency(te.y, pt >= thr)
        pp = contingency(te.y, te[f"{a.target}_now"].fillna(0) >= 0.5)  # persistence
        b_m, b_c = brier_score_loss(te.y, pt), brier_score_loss(te.y, clim_te)
        rows.append({
            "lead_h": h, "test_fog_hours": int(te.y.sum()), "thr": round(thr, 2),
            "POD": pod, "FAR": far, "CSI": csi,
            "CSI_persistence": pp[2], "POD_persistence": pp[0], "FAR_persistence": pp[1],
            "Brier": b_m, "BSS_vs_climatology": 1 - b_m / b_c,
            "PR_AUC": average_precision_score(te.y, pt) if te.y.sum() else np.nan,
            "ROC_AUC": roc_auc_score(te.y, pt) if 0 < te.y.sum() < len(te) else np.nan,
            "best_iter": int(m.best_iteration_ or m.n_estimators),
        })
        joblib.dump({"model": m, "thr": thr, "cols": cols, "lead": h, "use_nwp": use_nwp},
                    MODELS / f"fog{a.tag}_h{h:02d}.joblib")
        imp = pd.Series(m.booster_.feature_importance("gain"), index=cols).sort_values(ascending=False)
        imp.head(15).to_csv(REPORTS / f"importance{a.tag}_h{h:02d}.csv")

    res = pd.DataFrame(rows)
    res.to_csv(REPORTS / f"metrics{a.tag}.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    (REPORTS / f"metrics{a.tag}.md").write_text(res.round(3).to_markdown(index=False)
                                         if _has_tabulate() else res.round(3).to_string(index=False))


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
