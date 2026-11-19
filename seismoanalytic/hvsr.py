"""Horizontal-to-vertical spectral ratio: earthquake (EHVSR) and ambient-noise (MHVSR) curves,
lognormal statistics, Cox et al. (2020) window rejection, peak picking and the SESAME (2004) criteria.

Ported from z05PYM_HVSR_EHVSR_MHVSR_Stations.ipynb (sections 0, 1 and 3). The notebook's global settings
are the fields of `HVSRConfig`; the defaults are the notebook's values.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import detrend, find_peaks

from .processing import bandpass
from .spectra import log_grid, rotated_smoothed, smoothed_combined, smoothed_power, smoothed_spectra


@dataclass
class HVSRConfig:
    # spectra
    f_min: float = 0.05
    f_max: float = 25.0
    n_freq: int = 250
    ko_b: float = 20.0                    # Konno-Ohmachi bandwidth (Ornthammarath et al. 2023)
    h_combine: str = "geometric"          # one of H_COMBINE (below)
    h_use: str | None = None              # None = combine E and N; "E" or "N" = that component only
    azimuth_deg: float = 0.0              # h_combine "azimuth": direction clockwise from north (0 = N-S, 90 = E-W)
    rot_step_deg: float = 5.0             # h_combine "rotdpp": azimuth interval over 0-180 deg
    rot_percentile: float = 50.0          # h_combine "rotdpp": percentile over azimuths (50 = RotD50, 100 = RotD100)
    curve_dist: str = "lognormal"         # statistics of the mean H/V curve across curves: "lognormal" or "normal"
    f0_dist: str = "lognormal"            # distribution of the per-curve f0 used for the f0 ± 1σ band
    combine_before_smoothing: bool = False  # True: combine raw E, N amplitudes, then smooth (hvsrpy order);
    #                                       False: smooth E and N, then combine (default). Geopsy 3 also
    #                                       combines first (GeopsyWiki, H/V toolbox, Processing tab)
    taper: float = 0.05                   # Tukey taper fraction
    fft_pad: bool = False                 # zero-pad each window's FFT to a power of two >= 2**15 (as hvsrpy)
    # peaks and statistics
    peak_fmin: float = 0.1
    peak_fmax: float = 20.0
    peak_amin: float = 2.0                # a peak needs H/V >= this (SESAME clear-peak amplitude)
    peak_prom: float = 1.25               # ... and must stand this factor above its neighbouring troughs
    peak_sep: float = 1.5                 # secondary peak at least this factor away from f0
    min_curves: int = 3                   # mean curve only where >= this many curves are valid
    fdwra_n: float = 2.0                  # Cox et al. (2020): reject curves with f0 outside mean ± n·σ_ln
    # MHVSR (ambient noise)
    noise_win_s: float = 100.0            # SESAME needs f0 > 10 / window length
    noise_overlap: float = 0.5
    anti_trigger: str = "stalta"          # window selection for ambient noise: "rms", "stalta" or "none"
    transient_max: float = 3.0            # "rms": reject a window whose loudest 1-s RMS > this × its median 1-s RMS
    sta_s: float = 1.0                    # "stalta": short-term average length (s)
    lta_s: float = 30.0                   # "stalta": long-term average length (s)
    stalta_min: float = 0.2               # "stalta": a sample is bad where STA/LTA < this (drop-outs)...
    stalta_max: float = 2.5               # ... or > this (transients), on any used component
    stalta_band: tuple | None = None      # "stalta": (f_low, f_high) to compute STA/LTA on a filtered copy;
    #                                       the H/V itself is always computed from the unfiltered signal
    noise_min_cycles: float = 10.0        # frequencies below this / window length are masked
    # EHVSR (earthquake)
    eq_windows: dict = field(default_factory=lambda: {"S": 60.0, "S_coda": None})   # s after (S - s_pre_s); None = to end
    s_pre_s: float = 1.0
    s_min_s: float = 20.0
    edge_s: float = 2.0
    p_pad_s: float = 5.0                  # pre-P noise ends this many s before P
    noise_min_s: float = 20.0
    snr_min: float = 5.0                  # spectral SNR on every component
    eq_min_cycles: float = 5.0

    @property
    def grid(self) -> np.ndarray:
        return log_grid(self.f_min, self.f_max, self.n_freq)

    @property
    def comps(self) -> str:
        return "ENZ" if self.h_use is None else self.h_use + "Z"


# ---------------------------------------------------------------- basic H/V
H_COMBINE = {          # names after Albarello & Lunedei (2013, GJI 194, 936-951); aliases as used in hvsrpy
    "geometric": "Geometric mean √(E·N)",
    "arithmetic": "Arithmetic mean (E+N)/2",
    "quadratic": "Quadratic mean = squared average √((E²+N²)/2)",
    "total": "Vector summation = total horizontal energy √(E²+N²)",
    "maximum": "Maximum horizontal value max(E, N)",
    "rotdpp": "RotDpp: percentile over azimuths 0–180°",
    "azimuth": "Single azimuth",
}


def combine_h(e, n, mode: str = "geometric"):
    """Combine the E and N amplitude spectra. rotd50 and azimuth need the rotated time series instead:
    see spectra_for_hv()."""
    if mode == "geometric":
        return np.sqrt(e * n)
    if mode == "quadratic":
        return np.sqrt((e ** 2 + n ** 2) / 2.0)
    if mode == "total":
        return np.sqrt(e ** 2 + n ** 2)
    if mode == "arithmetic":
        return (e + n) / 2.0
    if mode == "maximum":
        return np.maximum(e, n)
    raise ValueError(mode)


def spectra_for_hv(seg: dict, dt: float, cfg: HVSRConfig) -> dict:
    """Smoothed spectra of E, N, Z, plus 'H' when the horizontal comes from rotated time series
    (rotdpp: cfg.rot_percentile-th percentile over azimuths 0 to 180 deg in cfg.rot_step_deg steps, as in
    Boore 2010's RotDnn but applied to the smoothed amplitude spectrum; "rotd50" is kept as an alias for 50;
    azimuth: one direction)."""
    spec = smoothed_spectra(seg, dt, cfg.grid, cfg.ko_b, cfg.taper, pad=cfg.fft_pad)
    if cfg.h_use is None and cfg.h_combine in ("rotdpp", "rotd50", "azimuth"):
        az = [cfg.azimuth_deg] if cfg.h_combine == "azimuth" else np.arange(0.0, 180.0, cfg.rot_step_deg)
        R = rotated_smoothed(seg["E"], seg["N"], dt, cfg.grid, az, cfg.ko_b, cfg.taper, pad=cfg.fft_pad)
        pp = 50.0 if cfg.h_combine == "rotd50" else cfg.rot_percentile
        spec["H"] = R[0] if cfg.h_combine == "azimuth" else np.percentile(R, pp, axis=0)
    elif cfg.h_use is None and cfg.combine_before_smoothing:
        spec["H"] = smoothed_combined(seg["E"], seg["N"], dt, cfg.grid,
                                      lambda e, n: combine_h(e, n, cfg.h_combine), cfg.ko_b, cfg.taper,
                                      pad=cfg.fft_pad)
    return spec


def h_spectrum(spec: dict, cfg: HVSRConfig) -> np.ndarray:
    """The horizontal amplitude spectrum used in H/V (combined, rotated or one component)."""
    if cfg.h_use is not None:
        return spec[cfg.h_use]
    if "H" in spec:
        return spec["H"]
    return combine_h(spec["E"], spec["N"], cfg.h_combine)


def hv_of(spec: dict, cfg: HVSRConfig) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return h_spectrum(spec, cfg) / spec["Z"]


def pick_f0(curve, cfg: HVSRConfig, fmin=None, fmax=None, interior=False):
    """(f0, A0) = largest finite H/V in fmin..fmax. interior=True: (nan, nan) if that maximum sits on the edge
    of the usable band (the true peak is then outside the band where the curve has signal)."""
    g = cfg.grid
    fmin = cfg.peak_fmin if fmin is None else fmin
    fmax = cfg.peak_fmax if fmax is None else fmax
    band = (g >= fmin) & (g <= fmax) & np.isfinite(curve)
    if not band.any():
        return np.nan, np.nan
    k = np.flatnonzero(band)[np.argmax(curve[band])]
    if interior and (k == 0 or k == len(g) - 1 or not (band[k - 1] and band[k + 1])):
        return np.nan, np.nan
    return g[k], curve[k]


def curve_peaks(curve, cfg: HVSRConfig) -> list:
    """All clear peaks of a curve, highest first: list of dict(f, A, prom)."""
    g = cfg.grid
    ok = np.isfinite(curve) & (g >= cfg.peak_fmin) & (g <= cfg.peak_fmax) & (curve > 0)
    idx = np.flatnonzero(ok)
    out = []
    for run in (np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []):
        if len(run) < 3:
            continue
        pk, pr = find_peaks(np.log(curve[run]), prominence=np.log(cfg.peak_prom))
        out += [dict(f=g[run[p]], A=curve[run[p]], prom=float(np.exp(q)))
                for p, q in zip(pk, pr["prominences"]) if curve[run[p]] >= cfg.peak_amin]
    return sorted(out, key=lambda d: -d["A"])


def peak_summary(curve, cfg: HVSRConfig) -> dict:
    """f0 / A0 (highest clear peak), secondary peak, lowest clear peak."""
    pk = curve_peaks(curve, cfg)
    f_max, A_max = pick_f0(curve, cfg)
    if not pk:                              # flat curve (rock site): no f0
        return dict(f0_Hz=np.nan, A0=np.nan, n_peaks=0, f_max_Hz=f_max, A_max=A_max,
                    f_sec_Hz=np.nan, A_sec=np.nan, f_low_Hz=np.nan, A_low=np.nan)
    f0, A0 = pk[0]["f"], pk[0]["A"]
    sec = next((p for p in pk[1:] if abs(np.log(p["f"] / f0)) >= np.log(cfg.peak_sep)), None)
    low = min(pk, key=lambda p: p["f"])
    return dict(f0_Hz=f0, A0=A0, n_peaks=len(pk), f_max_Hz=f_max, A_max=A_max,
                f_sec_Hz=sec["f"] if sec else np.nan, A_sec=sec["A"] if sec else np.nan,
                f_low_Hz=low["f"], A_low=low["A"])


# ---------------------------------------------------------------- statistics
def log_stats(curves, min_curves: int = 3):
    """Lognormal mean and ±1σ across curves (NaN = masked); frequencies with < min_curves valid curves -> NaN.
    Returns (mean, mean·e^-σ, mean·e^+σ, σ_ln, n_valid)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        L = np.log(np.asarray(curves, float))
        n = np.isfinite(L).sum(axis=0)
        mu, sd = np.nanmean(L, axis=0), np.nanstd(L, axis=0, ddof=1)
    mu[n < min_curves], sd[n < min_curves] = np.nan, np.nan
    return np.exp(mu), np.exp(mu - sd), np.exp(mu + sd), sd, n


def normal_stats(curves, min_curves: int = 3):
    """Normal (arithmetic) mean and ±1σ across curves (NaN = masked); same return layout as log_stats():
    (mean, mean − σ, mean + σ, σ, n_valid)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        C = np.asarray(curves, float)
        n = np.isfinite(C).sum(axis=0)
        mu, sd = np.nanmean(C, axis=0), np.nanstd(C, axis=0, ddof=1)
    mu[n < min_curves], sd[n < min_curves] = np.nan, np.nan
    return mu, mu - sd, mu + sd, sd, n


def curve_stats(curves, cfg: HVSRConfig, min_curves: int | None = None):
    """Mean curve and ±1σ with the distribution chosen in cfg.curve_dist."""
    m = cfg.min_curves if min_curves is None else min_curves
    if cfg.curve_dist == "normal":
        return normal_stats(curves, m)
    if cfg.curve_dist == "lognormal":
        return log_stats(curves, m)
    raise ValueError(cfg.curve_dist)


def f0_band(fn, dist: str = "lognormal"):
    """Centre and ±1σ range of per-curve f0 values: lognormal (exp(mean ln f) ×/÷ e^σ) or normal (mean ± σ).
    Returns (centre, low, high); NaN when fewer than 2 values."""
    fn = np.asarray(fn, float)
    fn = fn[np.isfinite(fn)]
    if len(fn) < 2:
        return (float(np.exp(np.log(fn).mean())) if len(fn) else np.nan), np.nan, np.nan
    if dist == "normal":
        mu, sd = fn.mean(), fn.std(ddof=1)
        return float(mu), float(mu - sd), float(mu + sd)
    mu, sd = np.log(fn).mean(), np.log(fn).std(ddof=1)
    return float(np.exp(mu)), float(np.exp(mu - sd)), float(np.exp(mu + sd))


def fdwra(curves, cfg: HVSRConfig, max_iter: int = 50) -> np.ndarray:
    """Frequency-domain window rejection (Cox et al. 2020) on the per-curve f0. Returns a boolean keep mask.
    Curves without an interior f0 are kept (they still carry a valid band)."""
    f0 = np.array([pick_f0(c, cfg, interior=True)[0] for c in curves])
    keep = np.isfinite(f0)
    for _ in range(max_iter):
        if keep.sum() < 3:
            break
        ln = np.log(f0[keep])
        mu, sd = ln.mean(), ln.std(ddof=1)
        new = np.isfinite(f0) & (np.abs(np.log(np.where(np.isfinite(f0), f0, 1.0)) - mu) <= cfg.fdwra_n * sd + 1e-12)
        if (new == keep).all():
            break
        keep = new
    return keep | ~np.isfinite(f0)


def sesame_check(hv, hv_lo, hv_hi, curves, win_len, n_win, cfg: HVSRConfig, f0=None):
    """SESAME (2004): reliability (3/3 required) and clear peak (5 of 6 required), tested at f0.
    Returns (reliability list, clear-peak list, f0, A0); each list holds (text, passed)."""
    g = cfg.grid
    if f0 is None or not np.isfinite(f0):
        f0, A0 = pick_f0(hv, cfg)
    else:
        A0 = hv[np.argmin(abs(g - f0))]
    if not np.isfinite(f0):
        return [], [], f0, A0
    sigA = hv_hi / hv
    band = (g > 0.5 * f0) & (g < 2.0 * f0) & np.isfinite(sigA)
    max_sig = sigA[band].max() if band.any() else np.nan
    sig_lim = 2.0 if f0 > 0.5 else 3.0
    nc = win_len * n_win * f0
    rel = [(f"f0 > 10/lw ({f0:.3f} > {10 / win_len:.3f})", f0 > 10.0 / win_len),
           (f"nc = lw·nw·f0 > 200 (nc = {nc:.0f})", nc > 200),
           (f"σA < {sig_lim:.0f} in [f0/2, 2f0] (max {max_sig:.2f})", bool(max_sig < sig_lim))]
    lo_ = (g >= f0 / 4) & (g < f0) & np.isfinite(hv)
    hi_ = (g > f0) & (g <= 4 * f0) & np.isfinite(hv)
    c1 = bool(lo_.any() and (hv[lo_] < A0 / 2).any())
    c2 = bool(hi_.any() and (hv[hi_] < A0 / 2).any())
    c3 = bool(A0 > 2)
    f_up, f_dn = pick_f0(hv_hi, cfg, f0 / 2, 2 * f0)[0], pick_f0(hv_lo, cfg, f0 / 2, 2 * f0)[0]
    c4 = bool(abs(f_up - f0) <= 0.05 * f0 and abs(f_dn - f0) <= 0.05 * f0)
    f_win = np.array([pick_f0(c, cfg, f0 / 2, 2 * f0, interior=True)[0] for c in curves])
    f_win = f_win[np.isfinite(f_win)]
    sig_f = f_win.std(ddof=1) if len(f_win) > 1 else 0.0
    eps, theta = ((0.25, 3.0) if f0 < 0.2 else (0.20, 2.5) if f0 < 0.5 else (0.15, 2.0) if f0 < 1.0
                  else (0.10, 1.78) if f0 < 2.0 else (0.05, 1.58))
    eps *= f0
    c5 = bool(sig_f < eps)
    c6 = bool(sigA[np.argmin(abs(g - f0))] < theta)
    clear = [("A(f⁻) < A0/2 somewhere in [f0/4, f0]", c1), ("A(f⁺) < A0/2 somewhere in [f0, 4f0]", c2),
             (f"A0 > 2 (A0 = {A0:.2f})", c3),
             (f"peaks of mean·σ^±1 within 5% of f0 ({f_dn:.3f} / {f_up:.3f} Hz)", c4),
             (f"σf < ε(f0) ({sig_f:.3f} < {eps:.3f})", c5), (f"σA(f0) < θ(f0) (θ = {theta})", c6)]
    return rel, clear, f0, A0


# ---------------------------------------------------------------- curves from records
def stalta_ratio(x: np.ndarray, fs: float, sta_s: float, lta_s: float) -> np.ndarray:
    """STA/LTA of the absolute amplitude, both averages trailing (ending at each sample), as in SESAME (2004) and
    Geopsy's anti-trigger. x is detrended first. Samples before a full LTA is available are NaN."""
    x = detrend(np.asarray(x, float))
    ns, nl = max(1, int(round(sta_s * fs))), max(1, int(round(lta_s * fs)))
    c = np.concatenate([[0.0], np.cumsum(np.abs(x))])
    r = np.full(len(x), np.nan)
    if len(x) < nl:
        return r
    i = np.arange(nl - 1, len(x))
    sta = (c[i + 1] - c[i + 1 - ns]) / ns
    lta = (c[i + 1] - c[i + 1 - nl]) / nl
    with np.errstate(divide="ignore", invalid="ignore"):
        r[i] = np.where(lta > 0, sta / lta, np.nan)
    return r


def stalta_bad(data: dict, fs: float, a: int, b: int, cfg: HVSRConfig, comps: str | None = None):
    """Bad-sample mask between samples a and b: STA/LTA outside [cfg.stalta_min, cfg.stalta_max] on any of the
    used components, or not yet defined (first LTA seconds). Returns (bad, ratios) with ratios[c] for plotting."""
    comps = comps or ("ENZ" if cfg.h_use is None else cfg.comps)
    bad = np.zeros(b - a, bool)
    ratios = {}
    for c in comps:
        x = np.asarray(data[c][a:b], float)
        if cfg.stalta_band is not None:
            lo, hi = cfg.stalta_band
            x = bandpass(detrend(x), fs, lo, min(hi, 0.45 * fs))
        r = stalta_ratio(x, fs, cfg.sta_s, cfg.lta_s)
        ratios[c] = r
        with np.errstate(invalid="ignore"):
            bad |= ~((r >= cfg.stalta_min) & (r <= cfg.stalta_max))
    return bad, ratios


def stalta_windows(bad: np.ndarray, n_win: int, step: int) -> list[int]:
    """Place windows of n_win samples where no sample is bad (Geopsy-style): scan from the start, take the first
    clean position, move on by `step` (window length × (1 − overlap)); when a window would contain bad samples,
    jump to just after the last bad one. Returns start offsets (relative to the start of `bad`)."""
    n = len(bad)
    cb = np.concatenate([[0], np.cumsum(bad)])
    last_bad = np.where(bad, np.arange(n), -1)
    last_bad = np.maximum.accumulate(last_bad) if n else last_bad
    starts, s = [], 0
    while s + n_win <= n:
        if cb[s + n_win] - cb[s] == 0:
            starts.append(s)
            s += step
        else:
            s = int(last_bad[s + n_win - 1]) + 1
    return starts


def _quiet_windows(data: dict, fs: float, a: int, b: int, cfg: HVSRConfig):
    """Start samples of the noise windows between samples a and b that pass the anti-trigger.

    cfg.anti_trigger:
      "rms"    windows on a fixed grid; a window is rejected when its loudest 1-s RMS exceeds cfg.transient_max ×
               its median 1-s RMS on any component.
      "stalta" STA/LTA of the absolute amplitude must stay within [cfg.stalta_min, cfg.stalta_max] on every used
               component (SESAME 2004; as Geopsy); windows are placed in the clean stretches, so a short transient
               moves the next window instead of costing a whole one. n_rejected is then the number of fixed-grid
               windows that would have contained a bad sample.
      "none"   every window on the grid.
    Returns (starts, window length in samples, n_rejected)."""
    n_win = int(round(cfg.noise_win_s * fs))
    step = max(1, int(round(n_win * (1 - cfg.noise_overlap))))
    grid = range(a, b - n_win + 1, step)
    if cfg.anti_trigger == "none":
        return list(grid), n_win, 0
    if cfg.anti_trigger == "stalta":
        bad, _ = stalta_bad(data, fs, a, b, cfg)
        starts = [a + s for s in stalta_windows(bad, n_win, step)]
        cb = np.concatenate([[0], np.cumsum(bad)])
        n_rej = sum(1 for s in grid if cb[s - a + n_win] - cb[s - a] > 0)
        return starts, n_win, n_rej
    if cfg.anti_trigger != "rms":
        raise ValueError(f"anti_trigger must be 'rms', 'stalta' or 'none', not {cfg.anti_trigger!r}")
    blk = max(int(fs), 1)
    comps = "ENZ" if cfg.h_use is None else cfg.comps
    starts, n_rej = [], 0
    for s in grid:
        loud = False
        for c in comps:
            x = detrend(data[c][s:s + n_win])
            r = np.sqrt((x[:len(x) // blk * blk].reshape(-1, blk) ** 2).mean(axis=1))
            med = np.median(r)
            if med <= 0 or r.max() > cfg.transient_max * med:
                loud = True
                break
        if loud:
            n_rej += 1
        else:
            starts.append(s)
    return starts, n_win, n_rej


def noise_window_starts(data: dict, fs: float, cfg: HVSRConfig, t0: float | None = None, t1: float | None = None):
    """The noise windows mhvsr_curves() would use: (start samples, window length in samples, n_rejected)."""
    a, b = _record_range(data, fs, cfg, t0, t1)
    if b - a < cfg.noise_win_s * fs:
        return [], int(round(cfg.noise_win_s * fs)), 0
    return _quiet_windows(data, fs, a, b, cfg)


def _record_range(data: dict, fs: float, cfg: HVSRConfig, t0, t1):
    n, edge = len(data["Z"]), int(cfg.edge_s * fs)
    a = edge if t0 is None else max(edge, int(t0 * fs))
    b = n - edge if t1 is None else min(n - edge, int(t1 * fs))
    return a, b


def noise_windows(data: dict, fs: float, a: int, b: int, cfg: HVSRConfig, power: dict | None = None):
    """MHVSR: H/V curves of all transient-free windows between samples a and b.
    power: optional accumulator {"H2": sum of H², "V2": sum of V², "n": windows}, filled for
    power_ratio_hv(). Returns (curves, n_rejected_by_anti_trigger)."""
    g = cfg.grid
    low = g < cfg.noise_min_cycles / cfg.noise_win_s
    starts, n_win, n_rej = _quiet_windows(data, fs, a, b, cfg)
    curves = []
    for s in starts:
        seg = {c: data[c][s:s + n_win] for c in "ENZ"}
        spec = spectra_for_hv(seg, 1.0 / fs, cfg)
        hv = hv_of(spec, cfg)
        hv[low] = np.nan
        curves.append(hv)
        if power is not None:
            power["H2"] = power.get("H2", 0.0) + h_spectrum(spec, cfg) ** 2
            power["V2"] = power.get("V2", 0.0) + spec["Z"] ** 2
            power["n"] = power.get("n", 0) + 1
            power["low"] = low
    return curves, n_rej


def mhvsr_curves(data: dict, fs: float, cfg: HVSRConfig, t0: float | None = None, t1: float | None = None,
                 power: dict | None = None):
    """Noise windows over [t0, t1] s of a record (default: whole record minus the edges)."""
    a, b = _record_range(data, fs, cfg, t0, t1)
    if b - a < cfg.noise_win_s * fs:
        return [], 0
    return noise_windows(data, fs, a, b, cfg, power)


def power_ratio_hv(power: dict) -> np.ndarray:
    """H/V as the square root of the ratio of the window-averaged horizontal and vertical spectral powers,
    sqrt(<H²> / <V²>) (Albarello & Lunedei 2013, GJI 194, 936-951, their averaging procedure 'a'), which they
    show is far less biased than averaging the per-window H/V ratios when many (tens of) windows are used."""
    if not power or not power.get("n"):
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.sqrt(power["H2"] / power["V2"])
    r[power["low"]] = np.nan
    return r


# ---------------------------------------------------------------- azimuthal HVSR
def mhvsr_azimuthal(data: dict, fs: float, cfg: HVSRConfig, step_deg: float = 10.0,
                    t0: float | None = None, t1: float | None = None):
    """Ambient-noise H/V in every horizontal direction: the horizontals are rotated to azimuths 0, step, ...
    < 180 deg (clockwise from north) in each transient-free window. Returns (azimuths, curves, n_rejected) with
    curves of shape (n_windows, n_azimuths, n_freq); frequencies below the window's 10-cycle limit are NaN."""
    az = np.arange(0.0, 180.0, step_deg)
    g = cfg.grid
    a, b = _record_range(data, fs, cfg, t0, t1)
    if b - a < cfg.noise_win_s * fs:
        return az, np.empty((0, len(az), len(g))), 0
    starts, n_win, n_rej = _quiet_windows(data, fs, a, b, cfg)
    out = np.empty((len(starts), len(az), len(g)))
    low = g < cfg.noise_min_cycles / cfg.noise_win_s
    for k, s in enumerate(starts):
        seg = {c: data[c][s:s + n_win] for c in "ENZ"}
        z = smoothed_spectra({"Z": seg["Z"]}, 1.0 / fs, g, cfg.ko_b, cfg.taper, pad=cfg.fft_pad)["Z"]
        with np.errstate(divide="ignore", invalid="ignore"):
            hv = rotated_smoothed(seg["E"], seg["N"], 1.0 / fs, g, az, cfg.ko_b, cfg.taper,
                                  pad=cfg.fft_pad) / z[None, :]
        hv[:, low] = np.nan
        out[k] = hv
    return az, out, n_rej


def azimuthal_stats(azimuths, curves, cfg: HVSRConfig) -> dict:
    """Per azimuth: Cox et al. (2020) rejection, lognormal mean curve, f0 / A0 of the mean curve and lognormal
    statistics of the per-window f0. 'f0_all' pools the per-window f0 of every azimuth (each azimuth weighted
    equally), the azimuth-independent site frequency. curves: (n_windows, n_azimuths, n_freq)."""
    g = cfg.grid
    na = len(azimuths)
    hv = np.full((na, len(g)), np.nan)
    rows, pooled = [], []
    for j in range(na):
        cj = curves[:, j, :]
        keep = fdwra(cj, cfg) if len(cj) else np.zeros(0, bool)
        m, _, _, _, _ = curve_stats(cj[keep], cfg, min(cfg.min_curves, max(int(keep.sum()), 1))) if keep.any() else (
            np.full(len(g), np.nan),) * 5
        hv[j] = m
        pk = peak_summary(m, cfg) if np.isfinite(m).any() else dict(f0_Hz=np.nan, A0=np.nan)
        f0 = pk["f0_Hz"]
        fn = np.array([])
        if np.isfinite(f0):
            fn = np.array([pick_f0(c, cfg, f0 / 2, 2 * f0, interior=True)[0] for c in cj[keep]])
            fn = fn[np.isfinite(fn)]
            pooled.append(np.log(fn))
        rows.append(dict(azimuth_deg=float(azimuths[j]), f0_Hz=f0, A0=pk["A0"], n_kept=int(keep.sum()),
                         f0_lnmean_Hz=float(np.exp(np.log(fn).mean())) if len(fn) else np.nan,
                         f0_sigma_ln=float(np.log(fn).std(ddof=1)) if len(fn) > 1 else np.nan))
    allf = np.concatenate(pooled) if pooled else np.array([])
    w = np.concatenate([np.full(len(p), 1.0 / len(p)) for p in pooled]) if pooled else np.array([])
    if len(allf) > 1:
        mu = float(np.sum(w * allf) / w.sum())
        sd = float(np.sqrt(np.sum(w * (allf - mu) ** 2) / w.sum()))
        f0_all = dict(f0_lnmean_Hz=float(np.exp(mu)), f0_sigma_ln=sd, T0_lnmean_s=float(np.exp(-mu)))
    else:
        f0_all = dict(f0_lnmean_Hz=np.nan, f0_sigma_ln=np.nan, T0_lnmean_s=np.nan)
    return dict(freqs=g, azimuths=np.asarray(azimuths, float), hv=hv, table=rows, f0_all=f0_all)


def ehvsr_curves(data: dict, fs: float, tp: float, ts: float, cfg: HVSRConfig):
    """Earthquake H/V of one record: one curve per window in cfg.eq_windows (S, S + coda), masked where the
    spectral SNR against the pre-P noise is below cfg.snr_min. Times tp, ts in s from the record start.
    Returns ({window: curve}, info)."""
    g = cfg.grid
    n, edge = len(data["Z"]), int(cfg.edge_s * fs)
    curves, info = {}, {}
    n0, n1 = edge, int((tp - cfg.p_pad_s) * fs)
    if n1 - n0 < cfg.noise_min_s * fs:
        info["note"] = (f"pre-P noise only {(n1 - n0) / fs:.0f} s (need {cfg.noise_min_s:g} s; triggered records "
                        "such as K-NET/KiK-net: lower the minimum pre-P noise to 5 s and the gap before P to 1 s)")
        return curves, info
    nspec = smoothed_spectra({c: data[c][n0:n1] for c in "ENZ"}, 1.0 / fs, g, cfg.ko_b, cfg.taper,
                             pad=cfg.fft_pad)
    for w, dur in cfg.eq_windows.items():
        s0 = max(int((ts - cfg.s_pre_s) * fs), edge)
        s1 = n - edge if dur is None else min(s0 + int(dur * fs), n - edge)
        T = (s1 - s0) / fs
        if T < cfg.s_min_s:
            info[f"{w}_note"] = f"window only {T:.0f} s"
            continue
        spec = spectra_for_hv({c: data[c][s0:s1] for c in "ENZ"}, 1.0 / fs, cfg)
        with np.errstate(divide="ignore", invalid="ignore"):
            snr = np.min([spec[c] / nspec[c] for c in cfg.comps], axis=0)
        valid = (snr >= cfg.snr_min) & (g >= cfg.eq_min_cycles / T) & (g >= 3.0 / ((n1 - n0) / fs))
        hv = hv_of(spec, cfg)
        hv[~valid] = np.nan
        info[f"{w}_win_s"] = round(T, 1)
        if valid.sum() < 5:
            info[f"{w}_note"] = f"SNR < {cfg.snr_min:g} almost everywhere"
            continue
        info[f"{w}_band_Hz"] = f"{g[valid].min():.2f}-{g[valid].max():.2f}"
        curves[w] = hv
    return curves, info


def _eq_window_h(data: dict, fs: float, tp: float, ts: float, cfg: HVSRConfig, window: str):
    """Smoothed horizontal spectrum of one record in an EHVSR window and the frequencies where every horizontal
    component has SNR >= cfg.snr_min against the pre-P noise. Returns (H, valid, T, note)."""
    g = cfg.grid
    n, edge = len(data["Z"]), int(cfg.edge_s * fs)
    n0, n1 = edge, int((tp - cfg.p_pad_s) * fs)
    if n1 - n0 < cfg.noise_min_s * fs:
        return None, None, 0.0, f"pre-P noise only {(n1 - n0) / fs:.0f} s"
    dur = cfg.eq_windows[window]
    s0 = max(int((ts - cfg.s_pre_s) * fs), edge)
    s1 = n - edge if dur is None else min(s0 + int(dur * fs), n - edge)
    T = (s1 - s0) / fs
    if T < cfg.s_min_s:
        return None, None, T, f"window only {T:.0f} s"
    nspec = smoothed_spectra({c: data[c][n0:n1] for c in "ENZ"}, 1.0 / fs, g, cfg.ko_b, cfg.taper, pad=cfg.fft_pad)
    spec = spectra_for_hv({c: data[c][s0:s1] for c in "ENZ"}, 1.0 / fs, cfg)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = np.min([spec[c] / nspec[c] for c in "EN"], axis=0)
    valid = (snr >= cfg.snr_min) & (g >= cfg.eq_min_cycles / T) & (g >= 3.0 / ((n1 - n0) / fs))
    return h_spectrum(spec, cfg), valid, T, ""


def spectral_ratio(num: dict, den: dict, fs: float, t_num: tuple, t_den: tuple, cfg: HVSRConfig,
                   window: str = "S_coda"):
    """Horizontal spectral ratio of two records of the same event, e.g. KiK-net surface / borehole (SBSR): the
    smoothed horizontal spectrum (combined as for H/V) of each record in the same kind of S window, each masked
    where its own SNR against its pre-P noise is below cfg.snr_min. t_num, t_den = (P, S) in s from each record's
    start. Returns (ratio or None, info)."""
    hn, vn, tn, note_n = _eq_window_h(num, fs, *t_num, cfg, window)
    hd, vd, td, note_d = _eq_window_h(den, fs, *t_den, cfg, window)
    if hn is None or hd is None:
        return None, dict(note="; ".join(x for x in (note_n and f"numerator: {note_n}",
                                                       note_d and f"denominator: {note_d}") if x))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = hn / hd
    ok = vn & vd & np.isfinite(r) & (r > 0)
    r[~ok] = np.nan
    info = dict(win_s=round(min(tn, td), 1), n_valid=int(ok.sum()))
    if ok.sum() < 5:
        info["note"] = f"SNR < {cfg.snr_min:g} almost everywhere"
        return None, info
    g = cfg.grid
    info["band_Hz"] = f"{g[ok].min():.2f}-{g[ok].max():.2f}"
    return r, info


# ---------------------------------------------------------------- one curve type at one site
def site_stats(curves, win_len: float, cfg: HVSRConfig):
    """Mean curve, peaks, per-curve f0 statistics and SESAME for one curve type (z05 `station_stats`).
    Returns (summary dict, detail dict) or None when no curve has a finite value."""
    curves = np.array(curves, float)
    if curves.ndim != 2 or not len(curves):
        return None
    keep = fdwra(curves, cfg)
    hv, lo, hi, sd, n = curve_stats(curves[keep], cfg)
    if not np.isfinite(hv).any():
        return None
    pk = peak_summary(hv, cfg)
    f0 = pk["f0_Hz"] if np.isfinite(pk["f0_Hz"]) else pk["f_max_Hz"]
    f_near = np.array([pick_f0(c, cfg, f0 / 2, 2 * f0, interior=True)[0] for c in curves[keep]])
    fn = f_near[np.isfinite(f_near)] if np.isfinite(pk["f0_Hz"]) else np.array([])
    rel, clear, _, _ = sesame_check(hv, lo, hi, curves[keep], win_len, int(keep.sum()), cfg, f0)
    n_rel, n_clear = sum(p for _, p in rel), sum(p for _, p in clear)
    summary = dict(n_curves=len(curves), n_kept=int(keep.sum()), n_f0_curves=len(fn), window_s=win_len, **pk,
                   T0_s=1 / pk["f0_Hz"] if np.isfinite(pk["f0_Hz"]) else np.nan,
                   f0_curves_lnmean_Hz=np.exp(np.log(fn).mean()) if len(fn) else np.nan,
                   f0_curves_sigma_ln=np.log(fn).std(ddof=1) if len(fn) > 1 else np.nan,
                   # same per-curve f0 values as period, and with a normal distribution (SESAME 2004 uses normal)
                   T0_curves_lnmean_s=np.exp(-np.log(fn).mean()) if len(fn) else np.nan,
                   f0_curves_mean_Hz=fn.mean() if len(fn) else np.nan,
                   f0_curves_std_Hz=fn.std(ddof=1) if len(fn) > 1 else np.nan,
                   T0_curves_mean_s=(1 / fn).mean() if len(fn) else np.nan,
                   T0_curves_std_s=(1 / fn).std(ddof=1) if len(fn) > 1 else np.nan,
                   f0_band_Hz=f0_band(fn, cfg.f0_dist), f0_dist=cfg.f0_dist, curve_dist=cfg.curve_dist,
                   sesame_reliable=f"{n_rel}/3", sesame_clear=f"{n_clear}/6",
                   reliable=n_rel == 3, clear_peak=n_clear >= 5)
    # peak of every curve (kept and rejected), searched where the per-curve f0 statistics search it:
    # within [f0/2, 2 f0] of the mean curve's f0, or over the whole peak band when the mean has no clear peak
    lo_f, hi_f = (f0 / 2, 2 * f0) if np.isfinite(pk["f0_Hz"]) else (None, None)
    pks = np.array([pick_f0(c, cfg, lo_f, hi_f, interior=True) for c in curves], float).reshape(-1, 2)
    detail = dict(freqs=cfg.grid, curves=curves, keep=keep, hv=hv, lo=lo, hi=hi, sigma_ln=sd, n=n,
                  reliability=rel, clear=clear, curve_f0=pks[:, 0], curve_A0=pks[:, 1])
    return summary, detail


def depth_from_f0(f0: float, vs: float) -> float:
    """Single layer over half-space: H = Vs / (4 f0)."""
    return vs / (4.0 * f0)


# ---------------------------------------------------------------- export
def geopsy_hv_text(summary: dict, detail: dict, title: str = "") -> str:
    """H/V result in the layout of Geopsy's .hv output (version 1.1 header lines starting with '#', then
    tab-separated Frequency, Average, Min, Max with Min/Max = mean ÷/× e^σ for lognormal statistics or
    mean ∓ σ for normal). 'f0 from windows' is the per-curve f0 centre and its ±1σ range."""
    f0c, f0lo, f0hi = summary.get("f0_band_Hz", (np.nan, np.nan, np.nan))
    fmt = lambda v: "nan" if v is None or not np.isfinite(v) else f"{v:.6g}"  # noqa: E731
    lines = ["# GEOPSY output version 1.1",
             f"# Number of windows = {summary['n_kept']}",
             f"# f0 from average\t{fmt(summary['f0_Hz'])}",
             f"# Number of windows for f0 = {summary['n_f0_curves']}",
             f"# f0 from windows\t{fmt(f0c)}\t{fmt(f0lo)}\t{fmt(f0hi)}",
             f"# Peak amplitude\t{fmt(summary['A0'])}",
             "# Position\t0 0 0",
             "# Category\tDefault",
             f"# Written by seismoanalytic; {title}; statistics {summary.get('curve_dist', 'lognormal')}"
             .replace("; ; ", "; "),
             "# Frequency\tAverage\tMin\tMax"]
    for f, a, lo, hi in zip(detail["freqs"], detail["hv"], detail["lo"], detail["hi"]):
        if np.isfinite(a):
            lines.append(f"{f:.6g}\t{a:.6g}\t{fmt(lo)}\t{fmt(hi)}")
    return "\n".join(lines) + "\n"



def read_geopsy_hv(text: str, name: str = "") -> dict:
    """Read an H/V curve file: Geopsy's .hv output ('#' header lines, then Frequency, Average[, Min, Max]), the same
    layout written by geopsy_hv_text(), or a plain table/CSV whose first two numeric columns are frequency and
    H/V (optional 3rd/4th columns = lower/upper curve). Returns dict(freq, hv, lo, hi, meta, name); meta holds the
    header values found: n_windows, f0_average, f0_windows (centre, low, high), peak_amplitude, header (raw)."""
    meta, rows, header = {}, [], []
    for ln in text.splitlines():
        t = ln.strip()
        if not t:
            continue
        if t.startswith("#"):
            body = t.lstrip("#").strip()
            header.append(body)
            key, vals = (body.split("=", 1) if "=" in body else (re.split(r"\t|\s{2,}", body, maxsplit=1) + [""])[:2])
            key = key.strip().lower()
            nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?|nan", vals)
                    if x != ""] if vals else []
            if key.startswith("number of windows for f0"):
                meta["n_windows_f0"] = int(nums[0]) if nums else None
            elif key.startswith("number of windows"):
                meta["n_windows"] = int(nums[0]) if nums else None
            elif key.startswith("f0 from average") and nums:
                meta["f0_average"] = nums[0]
            elif key.startswith("f0 from windows") and nums:
                meta["f0_windows"] = tuple(nums[:3])
            elif key.startswith("peak amplitude") and nums:
                meta["peak_amplitude"] = nums[0]
            continue
        parts = re.split(r"[,;\t ]+", t)
        try:
            vals = [float(x) for x in parts]
        except ValueError:
            continue                                    # a column-name row of a CSV
        if len(vals) >= 2:
            rows.append(vals[:4] + [np.nan] * (4 - len(vals[:4])))
    if not rows:
        raise ValueError(f"{name}: no frequency / H/V rows found")
    a = np.array(rows, float)
    a = a[np.isfinite(a[:, 0]) & (a[:, 0] > 0)]
    a = a[np.argsort(a[:, 0])]
    meta["header"] = header
    return dict(freq=a[:, 0], hv=a[:, 1], lo=a[:, 2], hi=a[:, 3], meta=meta, name=name)


def compare_curves(f, hv, ref: dict, fmin: float | None = None, fmax: float | None = None) -> dict:
    """Difference of an H/V curve (f, hv) from a reference curve (read_geopsy_hv), on the common frequency band:
    the reference is interpolated in log-log space onto f. Returns the median and maximum |relative difference|
    (%), the peak of each curve (highest point of the common band) and their difference (%)."""
    f, hv = np.asarray(f, float), np.asarray(hv, float)
    rf, rh = ref["freq"], ref["hv"]
    ok_r = np.isfinite(rh) & (rh > 0)
    lo = max(rf[ok_r].min(), fmin or 0)
    hi = min(rf[ok_r].max(), fmax or np.inf)
    sel = np.isfinite(hv) & (hv > 0) & (f >= lo) & (f <= hi)
    if sel.sum() < 3:
        return dict(n=int(sel.sum()))
    r = np.exp(np.interp(np.log(f[sel]), np.log(rf[ok_r]), np.log(rh[ok_r])))
    rel = 100 * (hv[sel] / r - 1)
    i, j = np.argmax(hv[sel]), np.argmax(r)
    return dict(n=int(sel.sum()), band=(float(f[sel][0]), float(f[sel][-1])),
                median_abs_diff_pct=float(np.median(np.abs(rel))), max_abs_diff_pct=float(np.max(np.abs(rel))),
                mean_diff_pct=float(np.mean(rel)), f0=float(f[sel][i]), f0_ref=float(f[sel][j]),
                f0_diff_pct=float(100 * (f[sel][i] / f[sel][j] - 1)), A0=float(hv[sel][i]), A0_ref=float(r[j]),
                A0_diff_pct=float(100 * (hv[sel][i] / r[j] - 1)))


# ---------------------------------------------------------------- diffuse-field H/V (Sánchez-Sesma et al. 2011)
def diffuse_field_hv(records: list, cfg: HVSRConfig) -> dict | None:
    """Diffuse-field H/V of ambient noise: H/V(f) = sqrt((<P_E> + <P_N>) / <P_Z>), with <P> the Konno-Ohmachi
    smoothed power spectra averaged over all transient-free windows of all records (Sánchez-Sesma et al. 2011,
    GJI 186, 221-225: directional energy densities, proportional to the imaginary part of Green's function).
    The horizontal is the SUM of the two energies, so random noise without a site effect gives sqrt(2), not 1.
    records: list of (data, fs). Also returns the per-window curves sqrt((p_E + p_N) / p_Z) for their spread.
    Returns None when no window passes."""
    g = cfg.grid
    low = g < cfg.noise_min_cycles / cfg.noise_win_s
    acc = {c: 0.0 for c in "ENZ"}
    curves, n_rej = [], 0
    for data, fs in records:
        a, b = _record_range(data, fs, cfg, None, None)
        if b - a < cfg.noise_win_s * fs:
            continue
        starts, n_win, nr = _quiet_windows(data, fs, a, b, cfg)
        n_rej += nr
        for s0 in starts:
            p = smoothed_power({c: data[c][s0:s0 + n_win] for c in "ENZ"}, 1.0 / fs, g, cfg.ko_b, cfg.taper,
                               pad=cfg.fft_pad)
            for c in "ENZ":
                acc[c] = acc[c] + p[c]
            with np.errstate(divide="ignore", invalid="ignore"):
                cv = np.sqrt((p["E"] + p["N"]) / p["Z"])
            cv[low] = np.nan
            curves.append(cv)
    if not curves:
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        hv = np.sqrt((acc["E"] + acc["N"]) / acc["Z"])
    hv[low] = np.nan
    curves = np.array(curves)
    _, lo, hi, sd, n = log_stats(curves, min(cfg.min_curves, len(curves)))
    pk = peak_summary(hv, cfg)
    return dict(freqs=g, hv=hv, lo=lo, hi=hi, sigma_ln=sd, n=n, curves=curves, n_windows=len(curves),
                n_rejected=n_rej, **pk)
