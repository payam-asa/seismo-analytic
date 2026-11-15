"""Validation on open, real ambient-noise data: CentrePort, Wellington (New Zealand), station UT.STN11.

Three 30–60-min broadband records (100 Hz) from the CentrePort HVSR survey of Cox & Vantassel (2018), "Dynamic
characterization of Wellington, New Zealand", DesignSafe-CI, https://doi.org/10.17603/DS24M6J. The same three
files are the example data of hvsrpy, so they are downloaded here from hvsrpy's GitHub repository at a fixed commit
and checked against their SHA-256. They are NOT stored in this repository; they are cached outside it.

Each record is processed by Seismo Analytic and by hvsrpy 2.1 (Vantassel 2025) with the same settings as in
scripts/validate_hvsrpy.py and compared (f0, A0, mean curve, window f0 statistics).

    pip install hvsrpy ipython matplotlib
    python scripts/validate_centreport.py              # writes validation/centreport_comparison.csv and .png
    python scripts/validate_centreport.py --data DIR   # use files you already have (same names)
    python scripts/validate_centreport.py --geopsy DIR # also compare with Geopsy .hv results (see below)

Geopsy comparison (--geopsy DIR): run Geopsy's H/V tool on each of the three files with: window length exactly
100 s, no overlap, anti-triggering off, cosine taper 5 % (= 10 % Tukey here), Konno-Ohmachi 40, horizontal
"Squared average", output 0.2-20 Hz, log scale, 200 samples; save the result of each file as an .hv file whose
name contains C50, C150 or C300 (e.g. STN11_C150.hv) in DIR. Seismo Analytic is run with the same choices
(quadratic mean = squared average, combined before smoothing, no window rejection) and both of its orders.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from dataclasses import replace  # noqa: E402

from validate_hvsrpy import CFG, compare  # noqa: E402

from seismoanalytic.hvsr import compare_curves, log_stats, mhvsr_curves, read_geopsy_hv  # noqa: E402
from seismoanalytic.io import read_obspy_files  # noqa: E402

COMMIT = "8c4f42c08250d2ad400a1a0adf4f4752ffec97c7"
URL = f"https://raw.githubusercontent.com/jpvantassel/hvsrpy/{COMMIT}/examples/data/"
FILES = {
    "UT.STN11.A2_C50.miniseed": "3ef762521d7c16cb777e1b30351090c7e376e21f46a2f4b92f45fe292e27b648",
    "UT.STN11.A2_C150.miniseed": "6b5cb730ff375337a64486ae4be40cd6e5d378249f377b43552a35d75e68c266",
    "UT.STN11.A2_C300.miniseed": "682f981ef7375451c248590bd8f6974e3016a9c662e9d60168052d128b97ea0a",
}
CACHE = os.path.join(os.path.expanduser("~"), ".cache", "seismoanalytic", "centreport")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_files(folder: str, download: bool) -> list[str]:
    os.makedirs(folder, exist_ok=True)
    paths = []
    for name, digest in FILES.items():
        p = os.path.join(folder, name)
        if not os.path.exists(p):
            if not download:
                raise FileNotFoundError(p)
            print(f"downloading {name} …")
            urllib.request.urlretrieve(URL + name, p)
        if sha256(p) != digest:
            raise ValueError(f"{p}: checksum differs from the published file")
        paths.append(p)
    return paths


def geopsy_comparison(paths: list[str], geopsy_dir: str, out: str):
    """Compare Seismo Analytic (Geopsy-like settings) with Geopsy .hv files; writes geopsy_comparison.csv/.png."""
    import glob
    hv_files = glob.glob(os.path.join(geopsy_dir, "*.hv")) + glob.glob(os.path.join(geopsy_dir, "*.HV"))
    rows, panels = [], []
    for p in paths:
        tag = os.path.basename(p).split("_")[-1].replace(".miniseed", "")           # C50 / C150 / C300
        match = [h for h in hv_files if re.search(rf"C0*{tag[1:]}(?![0-9])", os.path.basename(h), re.I)]
        if not match:
            print(f"no Geopsy .hv file for {tag} in {geopsy_dir} (name must contain {tag})")
            continue
        ref = read_geopsy_hv(open(match[0], encoding="utf-8", errors="replace").read(), os.path.basename(match[0]))
        rec = read_obspy_files([p])[0]
        curves_by = {}
        for first, label in ((True, "Geopsy settings (combine → smooth)"), (False, "smooth → combine (default)")):
            cfg = replace(CFG, h_combine="quadratic", combine_before_smoothing=first)
            cv = np.array(mhvsr_curves(rec.data, rec.fs, cfg)[0])
            mean = log_stats(cv, 1)[0]
            c = compare_curves(CFG.grid, mean, ref, 0.3, 10.0)
            rows.append(dict(record=f"STN11 {tag}", SA_setting=label, windows_SA=len(cv),
                             windows_geopsy=ref["meta"].get("n_windows"), f0_SA=c.get("f0"),
                             f0_geopsy=c.get("f0_ref"), f0_geopsy_header=ref["meta"].get("f0_average"),
                             f0_diff_pct=c.get("f0_diff_pct"), A0_diff_pct=c.get("A0_diff_pct"),
                             mean_curve_median_diff_pct=c.get("median_abs_diff_pct"),
                             mean_curve_max_diff_pct=c.get("max_abs_diff_pct")))
            curves_by[first] = mean
        panels.append((tag, ref, curves_by))
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "geopsy_comparison.csv"), index=False)
    print(df.round(3).to_string(index=False))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.8), squeeze=False)
    for ax, (tag, ref, cb) in zip(axs[0], panels):
        ok = np.isfinite(ref["lo"]) & np.isfinite(ref["hi"])
        if ok.any():
            ax.fill_between(ref["freq"][ok], ref["lo"][ok], ref["hi"][ok], color="0.85", label="Geopsy ±1σ")
        ax.plot(ref["freq"], ref["hv"], "k-", lw=2.5, label="Geopsy")
        ax.plot(CFG.grid, cb[True], "r--", lw=1.6, label="SA, Geopsy settings")
        ax.plot(CFG.grid, cb[False], color="tab:blue", lw=1.2, label="SA, default order")
        ax.set_xscale("log")
        ax.set_xlim(0.2, 20)
        ax.set_title(f"CentrePort STN11 {tag}", fontsize=9)
        ax.set_xlabel("Frequency (Hz)")
    axs[0][0].set_ylabel("H/V")
    axs[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "geopsy_comparison.png"), dpi=150)
    print(f"Wrote {out}/geopsy_comparison.csv and .png")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=None, help=f"folder with the three files (default: download to {CACHE})")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "validation"))
    ap.add_argument("--geopsy", default=None, help="folder with Geopsy .hv results of the three files")
    ap.add_argument("--geopsy-only", action="store_true", help="skip the hvsrpy comparison")
    args = ap.parse_args()
    paths = get_files(args.data or CACHE, download=args.data is None)
    os.makedirs(args.out, exist_ok=True)

    if args.geopsy:
        geopsy_comparison(paths, args.geopsy, args.out)
        if args.geopsy_only:
            return
    rows, figs = [], []
    for p in paths:
        recs = read_obspy_files([p])
        label = os.path.basename(p).replace(".miniseed", "").replace("UT.STN11.", "STN11 ")
        r, c = compare(f"{label} ({recs[0].duration / 60:.0f} min)", [(x.data, x.fs) for x in recs])
        rows += r
        figs.append((label, c))
        print(pd.DataFrame(r)[["record", "rejection", "SA_setting", "windows_SA", "windows_hvsrpy", "f0_SA",
                               "f0_hvsrpy", "f0_diff_pct", "A0_diff_pct", "mean_curve_median_diff_pct"]]
              .round(3).to_string(index=False), "\n")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "centreport_comparison.csv"), index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(figs), figsize=(4.4 * len(figs), 3.8), squeeze=False)
    for ax, (label, c) in zip(axs[0], figs):
        a, b = c[(True, True, True)]    # with Cox et al. (2020) rejection, same settings as hvsrpy
        a2, _ = c[(True, False, False)]  # Seismo Analytic default
        ax.fill_between(b["freq"], b["mean"] * np.exp(-b["sd"]), b["mean"] * np.exp(b["sd"]), color="0.85",
                        label="hvsrpy ±1σ")
        ax.plot(b["freq"], b["mean"], "k-", lw=2.5, label="hvsrpy 2.1")
        ax.plot(a["freq"], a["mean"], "r--", lw=1.6, label="SA, hvsrpy settings")
        ax.plot(a2["freq"], a2["mean"], color="tab:blue", lw=1.2, label="SA, smooth→combine (default)")
        ax.axvline(b["f0"], color="k", lw=0.6, ls=":")
        ax.set_xscale("log")
        ax.set_xlim(0.2, 20)
        ax.set_title(f"CentrePort {label}", fontsize=9)
        ax.set_xlabel("Frequency (Hz)")
    axs[0][0].set_ylabel("H/V (lognormal mean)")
    axs[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "centreport_comparison.png"), dpi=150)
    print(f"Wrote {args.out}/centreport_comparison.csv and .png")


if __name__ == "__main__":
    main()
