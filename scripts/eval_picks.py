"""Compare automatic picks with the theoretical P / S times in the aligned-data index files.
Usage: python scripts/eval_picks.py CMAI:HH CMCA:HN ...   (env PYM_SEIS_DIR, N per station via N=40)"""
import os, sys
import numpy as np, pandas as pd
from obspy import read
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from seismoanalytic.picking import pick_ps

SEIS = os.environ.get("PYM_SEIS_DIR", os.path.expanduser("~/SeismicData"))
N = int(os.environ.get("N", "40"))
rows = []
for arg in sys.argv[1:]:
    sta, pref = arg.split(":")
    folder = os.path.join(SEIS, "z-Data_Aligned", sta)
    idx = pd.read_csv(os.path.join(folder, f"index_{pref}.csv"))
    idx = idx[(idx.status == "USE") & idx.t_p_s.notna()].head(N)
    for _, r in idx.iterrows():
        d = {}
        for c in "ENZ":
            tr = read(os.path.join(folder, r[f"file_{c}"]))[0]
            d[c], fs = tr.data.astype(float), tr.stats.sampling_rate
        m = min(len(v) for v in d.values()); d = {c: v[:m] for c, v in d.items()}
        p = pick_ps(d, fs)
        rows.append(dict(sta=sta, R_km=r.R_epi_km, mag=r.mag, tP=r.t_p_s, tS=r.t_s_s, tLg=r.t_lg_s,
                         P=p.p, S=p.s, q=p.quality))
df = pd.DataFrame(rows)
df["dP"] = df.P - df.tP
df["dS_Sn"] = df.S - df.tS
df["S_in_S_to_Lg"] = (df.S >= df.tS - 3) & (df.S <= df.tLg + 5)
print(df.round(1).to_string(index=False))
print("\n|dP| <= 3 s:", f"{(df.dP.abs() <= 3).mean():.0%}", " |dP| <= 6 s:", f"{(df.dP.abs() <= 6).mean():.0%}", " median |dP|", round(df.dP.abs().median(), 2))
print("S between theoretical S - 3 s and Lg + 5 s:", f"{df.S_in_S_to_Lg.mean():.0%}")
print(df.groupby("q").size().to_dict())
