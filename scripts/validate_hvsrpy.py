"""Compare Seismo Analytic with hvsrpy (Vantassel 2025, SRL 96(4)) on the same ambient-noise records.

hvsrpy is used only as an independent reference here; it is GPL-licensed and is NOT part of Seismo Analytic.
Install it separately to run this script:   pip install hvsrpy ipython

Usage
    python scripts/validate_hvsrpy.py                       # synthetic records with known f0 and A0
    python scripts/validate_hvsrpy.py *.mseed --label STA --out ~/Desktop/check   # real records (E, N, Z files)
Writes  validation/hvsrpy_comparison.csv  and  validation/hvsrpy_comparison.png

Both programs get the same settings: 100-s windows without overlap, linear detrend, 10 % Tukey taper,
Konno-Ohmachi b = 40, the same log-spaced frequencies, geometric-mean horizontal, lognormal statistics. Seismo
Analytic is run in both orders of combining and smoothing (its default smooths E and N first, like Geopsy; hvsrpy
combines the raw amplitudes first). The comparison is made without window rejection and with the frequency-domain rejection of Cox et al. (2020), n = 2.
hvsrpy also zero-pads each window's FFT to a power of two (>= 2^15); Seismo Analytic does this with
fft_pad=True, which is run as the 'hvsrpy settings' variant.
Seismo Analytic's transient anti-trigger is switched off so that both programs see the same windows.
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from seismoanalytic.hvsr import HVSRConfig, fdwra, log_stats, mhvsr_curves, peak_summary, pick_f0  # noqa: E402
from seismoanalytic.synthetic import noise_with_resonance  # noqa: E402

WIN = 100.0
CFG = HVSRConfig(f_min=0.2, f_max=20.0, n_freq=200, ko_b=40.0, taper=0.1, noise_win_s=WIN, noise_overlap=0.0,
                 transient_max=1e9, edge_s=0.0, min_curves=1, peak_fmin=0.2, peak_fmax=15.0)


# Seismo Analytic variants: (combine before smoothing, zero-padded FFT) -> description
VARIANTS = {(True, True): "hvsrpy settings (combine → smooth, FFT padded to 2^15)",
            (True, False): "combine → smooth, no FFT padding",
            (False, False): "default (smooth → combine, no padding)"}


def run_seismoanalytic(recs: list, rejection: bool, hvsrpy_order: bool = False, pad: bool = False):
    """recs: list of (data, fs); the windows of all records are pooled."""
    cfg = replace(CFG, combine_before_smoothing=hvsrpy_order, fft_pad=pad)
    curves = np.array([c for data, fs in recs for c in mhvsr_curves(data, fs, cfg)[0]])
    keep = fdwra(curves, cfg) if rejection else np.ones(len(curves), bool)
    mean, lo, hi, sd, _ = log_stats(curves[keep], 1)
    pk = peak_summary(mean, cfg)
    f0 = pk["f0_Hz"] if np.isfinite(pk["f0_Hz"]) else pk["f_max_Hz"]
    fn = np.array([pick_f0(c, cfg, f0 / 2, 2 * f0, interior=True)[0] for c in curves[keep]])
    fn = fn[np.isfinite(fn)]
    return dict(freq=CFG.grid, mean=mean, sd=sd, n=int(keep.sum()), n_all=len(curves), f0=f0,
                a0=float(np.interp(np.log(f0), np.log(CFG.grid), mean)),
                f0_win=float(np.exp(np.log(fn).mean())), sig_f0=float(np.log(fn).std(ddof=1)))


def run_hvsrpy(recs: list, rejection: bool):
    import hvsrpy
    hrecs = [hvsrpy.SeismicRecording3C(hvsrpy.TimeSeries(d["N"], 1.0 / fs), hvsrpy.TimeSeries(d["E"], 1.0 / fs),
                                       hvsrpy.TimeSeries(d["Z"], 1.0 / fs)) for d, fs in recs]
    pre = hvsrpy.HvsrPreProcessingSettings()
    pre.window_length_in_seconds = WIN
    pre.detrend = "linear"
    pro = hvsrpy.HvsrTraditionalProcessingSettings()
    pro.window_type_and_width = ["tukey", CFG.taper]
    pro.smoothing = dict(operator="konno_and_ohmachi", bandwidth=CFG.ko_b, center_frequencies_in_hz=CFG.grid)
    pro.method_to_combine_horizontals = "geometric_mean"
    srecs = hvsrpy.preprocess(hrecs, pre)
    hv = hvsrpy.process(srecs, pro)
    n_all = int(len(hv.valid_window_boolean_mask))
    if rejection:
        hvsrpy.frequency_domain_window_rejection(hv, n=2, search_range_in_hz=(CFG.peak_fmin, CFG.peak_fmax))
    mean = hv.mean_curve(distribution="lognormal")
    sd = hv.std_curve(distribution="lognormal")
    f0, a0 = hv.mean_curve_peak(distribution="lognormal")
    return dict(freq=hv.frequency, mean=mean, sd=sd, n=int(hv.valid_window_boolean_mask.sum()), n_all=n_all,
                f0=float(f0), a0=float(a0), f0_win=float(hv.mean_fn_frequency(distribution="lognormal")),
                sig_f0=float(hv.std_fn_frequency(distribution="lognormal")))


def compare(label: str, recs: list, truth: tuple | None = None):
    rows, curves = [], {}
    for rej in (False, True):
      b = run_hvsrpy(recs, rej)
      for order, pad in VARIANTS:
        a = run_seismoanalytic(recs, rej, order, pad)
        band = (a["freq"] >= 0.3) & (a["freq"] <= 10.0) & np.isfinite(a["mean"]) & np.isfinite(b["mean"])
        rel = np.abs(a["mean"][band] / b["mean"][band] - 1.0)
        far = (a["freq"] > 4 * a["f0"]) | (a["freq"] < a["f0"] / 4)     # away from the resonance
        rows.append(dict(record=label, rejection="Cox et al. 2020" if rej else "none",
                         SA_setting=VARIANTS[(order, pad)],
                         windows_SA=f"{a['n']}/{a['n_all']}", windows_hvsrpy=f"{b['n']}/{b['n_all']}",
                         f0_SA=a["f0"], f0_hvsrpy=b["f0"], f0_diff_pct=100 * (a["f0"] / b["f0"] - 1),
                         A0_SA=a["a0"], A0_hvsrpy=b["a0"], A0_diff_pct=100 * (a["a0"] / b["a0"] - 1),
                         f0_windows_SA=a["f0_win"], f0_windows_hvsrpy=b["f0_win"],
                         sigma_ln_f0_SA=a["sig_f0"], sigma_ln_f0_hvsrpy=b["sig_f0"],
                         mean_curve_max_diff_pct=100 * rel.max(), mean_curve_median_diff_pct=100 * np.median(rel),
                         offpeak_level_SA=float(np.nanmedian(a["mean"][far])),
                         offpeak_level_hvsrpy=float(np.nanmedian(b["mean"][far])),
                         **({"f0_true": truth[0], "A0_true": truth[1]} if truth else {})))
        curves[(rej, order, pad)] = (a, b)
    return rows, curves


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*", help="E, N, Z files of one or more records (MiniSEED, SAC, ...); the windows "
                                            "of all records are pooled, e.g. many short noise records of one station")
    ap.add_argument("--label", default="record")
    ap.add_argument("--out", default="validation")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cases = []
    if args.files:
        from seismoanalytic.io import read_obspy_files
        rs = read_obspy_files(args.files)
        print(f"{len(rs)} record(s), {sum(r.duration for r in rs) / 60:.1f} min in total")
        cases.append((f"{args.label} ({len(rs)} records)", [(r.data, r.fs) for r in rs], None))
    else:
        for f0, a0, seed in ((0.5, 3.0, 11), (1.0, 4.0, 12), (3.0, 5.0, 13), (8.0, 3.0, 14)):
            rec = noise_with_resonance(f0=f0, a0=a0, fs=100.0, duration_s=3600, seed=seed)
            cases.append((f"synthetic f0={f0:g} Hz A0={a0:g}", [(rec.data, rec.fs)], (f0, a0)))
    rows, figs = [], []
    for label, recs, truth in cases:
        r, c = compare(label, recs, truth)
        rows += r
        figs.append((label, c))
        print(pd.DataFrame(r).round(4).to_string(index=False), "\n")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "hvsrpy_comparison.csv"), index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, len(figs), figsize=(4.2 * len(figs), 3.6), squeeze=False)
        for ax, (label, c) in zip(axs[0], figs):
            a, b = c[(True, True, True)]
            a2, _ = c[(True, False, False)]
            ax.fill_between(b["freq"], b["mean"] * np.exp(-b["sd"]), b["mean"] * np.exp(b["sd"]), color="0.85",
                            label="hvsrpy ±1σ")
            ax.plot(b["freq"], b["mean"], "k-", lw=2.5, label="hvsrpy 2.1")
            ax.plot(a["freq"], a["mean"], "r--", lw=1.6, label="SA, hvsrpy settings")
            ax.plot(a2["freq"], a2["mean"], color="tab:blue", lw=1.2, label="SA, smooth→combine (default)")
            ax.axhline(1.0, color="0.5", lw=0.6, ls=":")
            ax.set_xscale("log")
            ax.set_xlim(0.2, 20)
            ax.set_title(label, fontsize=9)
            ax.set_xlabel("Frequency (Hz)")
        axs[0][0].set_ylabel("H/V (lognormal mean)")
        axs[0][0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "hvsrpy_comparison.png"), dpi=150)
    except ImportError:
        pass
    print(f"Wrote {args.out}/hvsrpy_comparison.csv and .png")


if __name__ == "__main__":
    main()
