"""Data-quality and fog-climatology report for the METAR archive.
Run before training:  python -m fogcast.quality
"""
import pandas as pd

from . import config as cfg
from .config import ALL, RAW, REPORTS
from .data import load_metar_hourly


def main():
    rows, clim = [], []
    for s in ALL:
        if not (RAW / f"metar_{s}.csv").exists():
            continue
        o = load_metar_hourly(s)
        v = o[cfg.TARGET]
        for y, g in v.groupby(v.index.year):
            rows.append({"station": s, "year": y, "hours": len(g),
                         "vis_coverage_%": round(100 * g.notna().mean(), 1),
                         "fog_hours": int((g == 1).sum())})
        f = v
        c = f.groupby(f.index.month).mean() * 100
        clim.append(c.rename(s))
    r = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    piv = r.pivot(index="year", columns="station", values="fog_hours")
    cov = r.pivot(index="year", columns="station", values="vis_coverage_%")
    print("Fog hours per year:\n", piv, "\n\nVisibility coverage % per year:\n", cov)
    print("\nFog frequency % by month:\n", pd.concat(clim, axis=1).round(2))
    r.to_csv(REPORTS / "quality.csv", index=False)
    print("\nWarning: years with coverage < 70% should be excluded or checked.")


if __name__ == "__main__":
    main()
