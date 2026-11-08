"""Signal conditioning: calibration, detrend, zero-phase bandpass, despiking (from _PYM_Ground_Motion_Combined §3)."""
from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.signal.windows import tukey


def default_band(prefix: str) -> tuple[float, float]:
    """Instrument-aware bandpass (Hz) from the SEED band and instrument codes."""
    band, inst = (prefix + "  ")[:2]
    if inst == "N":                       # accelerometer
        return 0.1, 40.0
    if band in ("H", "B"):                # broadband velocimeter
        return 0.1, 25.0
    if band in ("E", "S"):                # short-period velocimeter: ~1 Hz corner
        return 0.75, 25.0
    return 0.1, 25.0


def detrend(x: np.ndarray, kind: str = "linear") -> np.ndarray:
    return signal.detrend(np.asarray(x, float), type=kind)


def bandpass(x: np.ndarray, fs: float, f_low: float, f_high: float, order: int = 4, taper: float = 0.05) -> np.ndarray:
    """Zero-phase Butterworth bandpass (forward + backward, so the magnitude response is |H|^2)."""
    f_high = min(f_high, 0.45 * fs)
    sos = signal.butter(order, [f_low, f_high], btype="bandpass", fs=fs, output="sos")
    x = detrend(x) * tukey(len(x), taper)
    return signal.sosfiltfilt(sos, x)


def hampel(x: np.ndarray, window: int = 7, n_sigmas: float = 5.0) -> np.ndarray:
    """Replace isolated spikes by the local median (vectorised Hampel filter)."""
    from numpy.lib.stride_tricks import sliding_window_view
    x = np.asarray(x, float).copy()
    k = window // 2
    if len(x) <= window:
        return x
    w = sliding_window_view(x, window)
    med = np.median(w, axis=1)
    mad = np.median(np.abs(w - med[:, None]), axis=1)
    centre = x[k:len(x) - k]
    bad = (mad > 0) & (np.abs(centre - med) > n_sigmas * 1.4826 * mad)
    centre[bad] = med[bad]
    x[k:len(x) - k] = centre
    return x


def process(data: dict, fs: float, calib: float = 1.0, do_detrend: bool = True, band: tuple | None = None,
            order: int = 4, despike: bool = False) -> dict:
    """Apply the chain to every component: calibration -> detrend -> (bandpass) -> (despike)."""
    out = {}
    for c, x in data.items():
        y = np.asarray(x, float) * calib
        if do_detrend:
            y = detrend(y)
        if band:
            y = bandpass(y, fs, band[0], band[1], order)
        if despike:
            y = hampel(y)
        out[c] = y
    return out
