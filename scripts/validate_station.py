"""Check the package against the z05 notebook on one station of the aligned TMD data.

Usage:  python scripts/validate_station.py CMCA HN
Reads   $PYM_SEIS_DIR/z-Data_Aligned/<STA>/index_<PREFIX>.csv   (default PYM_SEIS_DIR = ~/SeismicData)
Compares with $PYM_SEIS_DIR/z-HVSR_v05_all/HVSR_station_summary.csv

Record selection mirrors z05 run_station (MAG_MIN = None, NOISE_ALL_RECORDS = True):
EHVSR from USE / CHECK records with an S time inside the record; MHVSR from the whole record (NOT_DETECTED)
or the pre-P part (USE, CHECK, and every EHVSR record); curves with H/V < 0.1 anywhere are dropped.
BAD_PERIODS, DEAD_RMS and H_ONLY from z05 are NOT applied here, so small differences are expected
for stations that have entries there.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from obspy import read

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from seismoanalytic.hvsr import HVSRConfig, ehvsr_curves, mhvsr_curves, site_stats  # noqa: E402

STA, PREF = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("CMCA", "HN")
SEIS = os.environ.get("PYM_SEIS_DIR", os.path.expanduser("~/SeismicData"))
LIMIT = int(os.environ.get("LIMIT", "0"))          # >0: use only the first LIMIT records (quick test)
folder = os.path.join(SEIS, "z-Data_Aligned", STA)
idx = pd.read_csv(os.path.join(folder, f"index_{PREF}.csv"))
if LIMIT:
    idx = idx.head(LIMIT)
cfg = HVSRConfig(anti_trigger="rms")      # the z05 notebook uses the 1-s RMS anti-trigger
HV_MIN_OK = 0.1
NOISE_FROM = {"NOT_DETECTED": "whole", "USE": "pre-P", "CHECK": "pre-P"}

is_eq = idx.status.isin({"USE", "CHECK"}) & idx.t_s_s.notna() & (idx.t_s_s + cfg.s_min_s < idx.dur_s - cfg.edge_s)
by = {"S": [], "S_coda": [], "MHVSR": []}
t_start = time.time()
for k, row in idx.iterrows():
    src = NOISE_FROM.get(row.status)
    if src == "whole" and is_eq[k]:
        src = "pre-P"
    if not is_eq[k] and src is None:
        continue
    data, fs = {}, None
    for c in "ENZ":
        tr = read(os.path.join(folder, row[f"file_{c}"]))[0]
        data[c], fs = tr.data.astype(float), float(tr.stats.sampling_rate)
    n = min(len(v) for v in data.values())
    data = {c: v[:n] for c, v in data.items()}
    if is_eq[k]:
        cv, _ = ehvsr_curves(data, fs, row.t_p_s, row.t_s_s, cfg)
        for w, c in cv.items():
            if np.nanmin(c) >= HV_MIN_OK:
                by[w].append(c)
    if src == "whole":
        noise, _ = mhvsr_curves(data, fs, cfg)
    elif src == "pre-P" and pd.notna(row.t_p_s):
        noise, _ = mhvsr_curves(data, fs, cfg, t1=row.t_p_s - cfg.p_pad_s)
    else:
        noise = []
    by["MHVSR"] += [c for c in noise if np.nanmin(c) >= HV_MIN_OK]
print(f"{STA} {PREF}: {len(idx)} records read in {time.time() - t_start:.0f} s")

ref_path = os.path.join(SEIS, "z-HVSR_v05_all", "HVSR_station_summary.csv")
ref = pd.read_csv(ref_path) if os.path.exists(ref_path) else pd.DataFrame()
ref = ref[(ref.station == STA) & (ref.prefix == PREF)] if len(ref) else ref
rows = []
for w, curves in by.items():
    lw = 100.0 if w == "MHVSR" else 60.0 if w == "S" else 198.65
    r = site_stats(curves, lw, cfg) if curves else None
    if r is None:
        continue
    s, _ = r
    z = ref[ref.window == w].iloc[0] if len(ref) and (ref.window == w).any() else None
    rows.append(dict(window=w, n_curves=s["n_curves"], n_kept=s["n_kept"],
                     f0_new=s["f0_Hz"], f0_z05=z.f0_Hz if z is not None else np.nan,
                     A0_new=s["A0"], A0_z05=z.A0 if z is not None else np.nan,
                     sesame_new=f"{s['sesame_reliable']} {s['sesame_clear']}",
                     sesame_z05=f"{z.sesame_reliable} {z.sesame_clear}" if z is not None else "",
                     n_curves_z05=z.n_curves if z is not None else np.nan))
out = pd.DataFrame(rows)
with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
    print(out.to_string(index=False))
out.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"validation_{STA}_{PREF}.csv"), index=False)
