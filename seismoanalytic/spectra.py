"""Fourier amplitude spectra and Konno-Ohmachi (1998) smoothing onto a log-spaced grid (from z05 §1)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.signal import detrend
from scipy.signal.windows import bartlett, hamming, hann, tukey

TAPERS = ("Cosine (Tukey)", "Hann (Hanning)", "Hamming", "Linear (Bartlett)", "None (boxcar)")


def taper_window(n: int, kind: str = "Cosine (Tukey)", fraction: float = 0.05) -> np.ndarray:
    """Taper of length n.

    Cosine (Tukey): flat in the middle; `fraction` of the window is tapered in total, half at each end
    (fraction=1 gives a Hann window, 0 a boxcar). Hann, Hamming and Bartlett taper the whole window.
    """
    if kind.startswith("Cosine"):
        return tukey(n, fraction)
    if kind.startswith("Hann"):
        return hann(n, sym=False)
    if kind.startswith("Hamming"):
        return hamming(n, sym=False)
    if kind.startswith("Linear"):
        return bartlett(n, sym=False)
    return np.ones(n)


def log_grid(fmin: float, fmax: float, n: int) -> np.ndarray:
    return np.logspace(np.log10(fmin), np.log10(fmax), n)


@lru_cache(maxsize=32)
def _ko_matrix_cached(n_samples: int, dt: float, grid_key: tuple, b: float):
    grid = np.array(grid_key)
    f = np.fft.rfftfreq(n_samples, dt)[1:]
    nb = int(np.searchsorted(f, 3 * grid[-1]))
    x = b * np.log10(f[None, :nb] / grid[:, None])
    with np.errstate(divide="ignore", invalid="ignore"):
        W = np.where(np.abs(x) < 1e-9, 1.0, (np.sin(x) / x) ** 4)
    return W / W.sum(axis=1, keepdims=True), nb


def fft_length(n: int, pad: bool) -> int:
    """FFT length for an n-sample window: n (no padding), or zero-padded to the next power of two, at least 2**15
    (the choice of hvsrpy). Zero-padding interpolates the spectrum; it adds no information but changes which values
    the Konno-Ohmachi window averages, so single-window curves differ by ~1-2 % (mean curves much less)."""
    return int(max(2 ** 15, 1 << (int(n) - 1).bit_length())) if pad else int(n)


def ko_matrix(n_samples: int, dt: float, grid: np.ndarray, b: float = 20.0):
    """Konno-Ohmachi weights from the FFT bins of an n_samples window to `grid` (rows sum to 1).
    Bins above 3 x grid max carry no weight and are dropped."""
    return _ko_matrix_cached(int(n_samples), round(float(dt), 12), tuple(np.round(grid, 12)), float(b))


def smoothed_spectra(seg: dict, dt: float, grid: np.ndarray, b: float = 20.0, taper: float = 0.05,
                     window: str = "Cosine (Tukey)", energy_correct: bool = False, pad: bool = False) -> dict:
    """Konno-Ohmachi smoothed amplitude spectra of each component on `grid`, normalised by sqrt(window length)
    so that windows of different length are comparable (used for spectral SNR).

    window / taper: taper shape and, for the cosine taper, the tapered fraction (default: 5 % Tukey).
    energy_correct: divide by the RMS of the window, so different tapers give the same level for
    stationary noise (Hann alone would otherwise read about 0.61 of the boxcar level)."""
    n = len(next(iter(seg.values())))
    nf = fft_length(n, pad)
    W, nb = ko_matrix(nf, dt, grid, b)
    tap, T = taper_window(n, window, taper), n * dt
    if energy_correct:
        tap = tap / np.sqrt(np.mean(tap ** 2))
    return {c: W @ (np.abs(np.fft.rfft(detrend(x) * tap, nf))[1:nb + 1] * dt / np.sqrt(T)) for c, x in seg.items()}


def rotated_smoothed(e: np.ndarray, n: np.ndarray, dt: float, grid: np.ndarray, azimuths_deg, b: float = 20.0,
                     taper: float = 0.05, window: str = "Cosine (Tukey)", pad: bool = False) -> np.ndarray:
    """Konno-Ohmachi smoothed amplitude spectra of the horizontal motion rotated to each azimuth.

    Azimuth is measured clockwise from north: h(az) = N cos(az) + E sin(az), so 0 deg = N-S and 90 deg = E-W
    (azimuths 180 deg apart give the same amplitude). Detrend, taper and FFT are linear, so the rotated spectrum
    is cos(az) FFT(N) + sin(az) FFT(E): one FFT per component instead of one per azimuth.
    Same normalisation as smoothed_spectra(). Returns an array of shape (n_azimuths, len(grid))."""
    m = len(e)
    nf = fft_length(m, pad)
    W, nb = ko_matrix(nf, dt, grid, b)
    tap, T = taper_window(m, window, taper), m * dt
    FE = np.fft.rfft(detrend(np.asarray(e, float)) * tap, nf)[1:nb + 1]
    FN = np.fft.rfft(detrend(np.asarray(n, float)) * tap, nf)[1:nb + 1]
    az = np.deg2rad(np.atleast_1d(np.asarray(azimuths_deg, float)))
    A = np.abs(np.cos(az)[:, None] * FN[None, :] + np.sin(az)[:, None] * FE[None, :]) * dt / np.sqrt(T)
    return A @ W.T


def smoothed_power(seg: dict, dt: float, grid: np.ndarray, b: float = 20.0, taper: float = 0.05,
                   window: str = "Cosine (Tukey)", pad: bool = False) -> dict:
    """Konno-Ohmachi smoothed POWER spectra |FFT|² of each component (same normalisation as smoothed_spectra(),
    squared). Used for the diffuse-field H/V, which is built from energy densities."""
    n = len(next(iter(seg.values())))
    nf = fft_length(n, pad)
    W, nb = ko_matrix(nf, dt, grid, b)
    tap, T = taper_window(n, window, taper), n * dt
    return {c: W @ ((np.abs(np.fft.rfft(detrend(np.asarray(x, float)) * tap, nf))[1:nb + 1] * dt / np.sqrt(T)) ** 2)
            for c, x in seg.items()}


def smoothed_combined(e: np.ndarray, n: np.ndarray, dt: float, grid: np.ndarray, combine, b: float = 20.0,
                      taper: float = 0.05, window: str = "Cosine (Tukey)", pad: bool = False) -> np.ndarray:
    """Horizontal spectrum combined from the RAW amplitude spectra of E and N, then Konno-Ohmachi smoothed
    (combine-then-smooth, the order used by hvsrpy). combine(e_amp, n_amp) -> h_amp. Same normalisation as
    smoothed_spectra()."""
    m = len(e)
    nf = fft_length(m, pad)
    W, nb = ko_matrix(nf, dt, grid, b)
    tap, T = taper_window(m, window, taper), m * dt
    A = {k: np.abs(np.fft.rfft(detrend(np.asarray(x, float)) * tap, nf))[1:nb + 1] * dt / np.sqrt(T)
         for k, x in (("E", e), ("N", n))}
    return W @ combine(A["E"], A["N"])


def fourier(x: np.ndarray, dt: float, taper: float = 0.05):
    """Raw one-sided Fourier amplitude spectrum (units x s), DC dropped."""
    x = detrend(np.asarray(x, float)) * tukey(len(x), taper)
    f = np.fft.rfftfreq(len(x), dt)[1:]
    return f, np.abs(np.fft.rfft(x))[1:] * dt


def ko_smooth(freqs: np.ndarray, amp: np.ndarray, bandwidth: float = 40.0, n_points: int = 300,
              f_min: float | None = None, f_max: float | None = None, chunk: int = 16):
    """Konno & Ohmachi (1998) smoothing of a raw amplitude spectrum, evaluated on a log-spaced grid.

    Same definition as smooth_konno_ohmachi() in the PYM notebook: at each output frequency fc the window
    W = [sin(b log10(f/fc)) / (b log10(f/fc))]^4 over all FFT bins, normalised to sum 1. Computed in chunks
    of output frequencies so memory stays small on long records."""
    freqs, amp = np.asarray(freqs, float), np.asarray(amp, float)
    pos = freqs > 0
    freqs, amp = freqs[pos], amp[pos]
    f_min = freqs[0] if f_min is None else f_min
    f_max = freqs[-1] if f_max is None else f_max
    out_f = np.logspace(np.log10(f_min), np.log10(f_max), int(n_points))
    lf = np.log10(freqs)
    out = np.empty(len(out_f))
    for i in range(0, len(out_f), chunk):
        fc = out_f[i:i + chunk, None]
        x = bandwidth * (lf[None, :] - np.log10(fc))
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(np.abs(x) < 1e-12, 1.0, (np.sin(x) / x) ** 4)
        s = w.sum(axis=1)
        out[i:i + chunk] = np.where(s > 0, (w @ amp) / np.where(s > 0, s, 1.0), 0.0)
    return out_f, out


def thin_loglog(f: np.ndarray, a: np.ndarray, n_bins: int = 3000):
    """Reduce a long spectrum for plotting on log axes: per log-frequency bin keep the min and max point,
    so peaks and troughs survive. Values are for display only."""
    if len(f) <= 2 * n_bins:
        return f, a
    edges = np.logspace(np.log10(f[0]), np.log10(f[-1]), n_bins + 1)
    idx = np.clip(np.searchsorted(edges, f, side="right") - 1, 0, n_bins - 1)
    keep = []
    starts = np.r_[0, np.flatnonzero(np.diff(idx)) + 1]
    ends = np.r_[starts[1:], len(f)]
    for s0, s1 in zip(starts, ends):
        seg = a[s0:s1]
        i0, i1 = s0 + int(np.argmin(seg)), s0 + int(np.argmax(seg))
        keep.extend(sorted({i0, i1}))
    keep = np.asarray(keep)
    return f[keep], a[keep]


SMOOTHERS = {
    # name: (parameter label, default, min, max, help)
    "Konno–Ohmachi": ("Bandwidth b", 40.0, 5.0, 200.0,
                      "Konno & Ohmachi (1998): constant width on a log-frequency axis. Lower b = more smoothing."),
    "Parzen": ("Bandwidth (Hz)", 0.4, 0.01, 10.0,
               "Parzen spectral window, constant width in Hz (Osaki; common in Japanese strong-motion practice)."),
    "Moving average": ("Width (Hz)", 0.2, 0.005, 10.0, "Boxcar running mean of constant width in Hz."),
    "Hann window": ("Width (Hz)", 0.4, 0.01, 10.0, "Cosine-squared (Hann) running window of constant width in Hz."),
    "Fractional octave": ("1/n octave: n", 3.0, 1.0, 24.0,
                          "Boxcar of constant width in log2(f): n = 3 gives 1/3-octave smoothing."),
}


def smooth_spectrum(freqs: np.ndarray, amp: np.ndarray, method: str = "Konno–Ohmachi", param: float = 40.0,
                    n_points: int = 300, f_min: float | None = None, f_max: float | None = None,
                    chunk: int = 16):
    """Smooth a raw amplitude spectrum with one of SMOOTHERS, evaluated on a log-spaced grid of n_points.

    Every method is a normalised weighted mean over all FFT bins; where a narrow linear window catches no
    bin (low frequencies), the raw spectrum is interpolated instead."""
    if method == "Konno–Ohmachi":
        return ko_smooth(freqs, amp, param, n_points, f_min, f_max, chunk)
    freqs, amp = np.asarray(freqs, float), np.asarray(amp, float)
    pos = freqs > 0
    freqs, amp = freqs[pos], amp[pos]
    f_min = freqs[0] if f_min is None else f_min
    f_max = freqs[-1] if f_max is None else f_max
    out_f = np.logspace(np.log10(f_min), np.log10(f_max), int(n_points))
    out = np.empty(len(out_f))
    for i in range(0, len(out_f), chunk):
        fc = out_f[i:i + chunk, None]
        df = freqs[None, :] - fc
        if method == "Parzen":
            u = 280.0 / (151.0 * param)                       # Parzen: bandwidth b (Hz) -> u
            x = np.pi * u * df / 2.0
            with np.errstate(divide="ignore", invalid="ignore"):
                w = np.where(np.abs(x) < 1e-12, 1.0, (np.sin(x) / x) ** 4)
        elif method == "Moving average":
            w = (np.abs(df) <= param / 2.0).astype(float)
        elif method == "Hann window":
            w = np.where(np.abs(df) <= param / 2.0, np.cos(np.pi * df / param) ** 2, 0.0)
        elif method == "Fractional octave":
            w = (np.abs(np.log2(freqs[None, :] / fc)) <= 1.0 / (2.0 * param)).astype(float)
        else:
            raise ValueError(f"unknown smoothing method {method!r}")
        s = w.sum(axis=1)
        sm = (w @ amp) / np.where(s > 0, s, 1.0)
        out[i:i + chunk] = np.where(s > 0, sm, np.interp(fc[:, 0], freqs, amp))
    return out_f, out
