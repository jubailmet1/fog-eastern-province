"""Convert your own METAR files (raw text or CSV) into the project's format.

Raw text: one report per line, with a timestamp prefix (METAR itself has no month/year):
    202412120300 METAR OEDF 120300Z 32008KT 0800 FG 12/12 Q1018 NOSIG=
    2024-12-12 03:00,SPECI OEDF 120330Z ...
CSV: must already have the columns of the IEM format (station,valid,tmpf,dwpf,drct,sknt,alti,vsby,skyc1,skyl1).

Usage:  python -m fogcast.import_files path/to/file1.txt path/to/file2.csv
"""
import re
import sys

import numpy as np
import pandas as pd

from .config import RAW

PFX = re.compile(r"^\s*(\d{12}|\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2})[,;\s]+(.*)$")
WIND = re.compile(r"^(\d{3}|VRB)(\d{2,3})(?:G\d{2,3})?(KT|MPS)$")
TEMP = re.compile(r"^(M?\d{2})/(M?\d{2})?$")
CLD = re.compile(r"^(FEW|SCT|BKN|OVC|VV)(\d{3})")


def _t(x):
    return -float(x[1:]) if x.startswith("M") else float(x)


def parse_line(line: str):
    m = PFX.match(line)
    if not m:
        return None
    ts, body = m.groups()
    ts = pd.to_datetime(ts, format="%Y%m%d%H%M") if len(ts) == 12 else pd.to_datetime(ts)
    tok = body.replace("=", " ").split()
    if len(tok) < 4:
        return None
    r = dict(valid=ts, tmpf=np.nan, dwpf=np.nan, drct=np.nan, sknt=np.nan, alti=np.nan,
             vsby=np.nan, skyc1="CLR", skyl1=np.nan, wxcodes="")
    stn = next((t for t in tok if re.fullmatch(r"[A-Z]{4}", t) and t not in ("METAR", "SPECI", "AUTO", "COR", "NOSIG", "CAVOK")), None)
    if stn is None:
        return None
    r["station"] = stn
    i_wind = None
    for i, t in enumerate(tok):
        w = WIND.match(t)
        if w and i_wind is None:
            i_wind = i
            spd = float(w.group(2)) * (1.94384 if w.group(3) == "MPS" else 1)
            r["sknt"] = spd
            r["drct"] = np.nan if w.group(1) == "VRB" else float(w.group(1))
    if "CAVOK" in tok:
        r["vsby"] = 6.21
    if i_wind is not None:
        for t in tok[i_wind + 1: i_wind + 4]:
            if re.fullmatch(r"\d{4}", t):
                r["vsby"] = min(float(t), 9999) / 1609.34
                break
    wx = []
    for t in tok:
        tm = TEMP.match(t)
        if tm and tm.group(1) and "/" in t and len(t) <= 7:
            r["tmpf"] = _t(tm.group(1)) * 1.8 + 32
            if tm.group(2):
                r["dwpf"] = _t(tm.group(2)) * 1.8 + 32
        elif re.fullmatch(r"Q\d{4}", t):
            r["alti"] = float(t[1:]) / 33.8639
        elif re.fullmatch(r"A\d{4}", t):
            r["alti"] = float(t[1:]) / 100
        elif CLD.match(t) and r["skyc1"] == "CLR":
            c = CLD.match(t)
            if c.group(1) in ("BKN", "OVC", "VV"):
                r["skyc1"], r["skyl1"] = c.group(1), float(c.group(2)) * 100
        elif re.fullmatch(r"[+-]?(VC)?(MI|BC|PR|DR|BL|SH|TS|FZ)?(DZ|RA|SN|FG|BR|HZ|DU|SA|FU|DS|SS)+", t):
            wx.append(t)
    r["wxcodes"] = " ".join(wx)
    return r


def main(paths):
    rows, bad = [], 0
    for p in paths:
        if p.lower().endswith(".csv"):
            df = pd.read_csv(p, na_values=["M"], low_memory=False)
            df.to_csv(RAW / "_tmp.csv", index=False)
            rows.extend(df.to_dict("records"))
            continue
        for line in open(p, encoding="utf-8", errors="ignore"):
            r = parse_line(line)
            if r:
                rows.append(r)
            elif line.strip():
                bad += 1
    df = pd.DataFrame(rows)
    (RAW / "_tmp.csv").unlink(missing_ok=True)
    print(f"parsed {len(df)} reports, skipped {bad} unparseable lines")
    for stn, g in df.groupby("station"):
        f = RAW / f"metar_{stn}.csv"
        if f.exists():
            g = pd.concat([pd.read_csv(f, low_memory=False), g])
        g = g.drop_duplicates(["station", "valid"]).sort_values("valid")
        g.to_csv(f, index=False)
        print(f"  {stn}: {len(g)} reports  {g['valid'].min()} -> {g['valid'].max()}")


if __name__ == "__main__":
    main(sys.argv[1:])
