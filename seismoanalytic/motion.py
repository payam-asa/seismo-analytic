"""Acceleration, velocity and displacement from one recorded quantity.

Integration amplifies long-period noise and any offset, so each step is followed by a
linear detrend and a zero-phase high-pass (baseline correction). Differentiation uses
central differences.
"""
from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.integrate import cumulative_trapezoid
from scipy.signal.windows import tukey

QUANTITIES = ("acceleration", "velocity", "displacement")


def recorded_quantity(prefix: str) -> str:
    """Guess what the sensor records from the SEED instrument code (2nd letter)."""
    inst = (prefix + "  ")[1]
    return "acceleration" if inst in ("N", "G") else "velocity"


def _highpass(x: np.ndarray, fs: float, f_hp: float | None, order: int = 4) -> np.ndarray:
    y = signal.detrend(np.asarray(x, float))
    if f_hp and f_hp > 0:
        sos = signal.butter(order, f_hp, btype="highpass", fs=fs, output="sos")
        y = signal.sosfiltfilt(sos, y * tukey(len(y), 0.05))
    return y


def _integrate(x, fs, f_hp):
    return _highpass(cumulative_trapezoid(x, dx=1.0 / fs, initial=0.0), fs, f_hp)


def _diff(x, fs):
    return np.gradient(np.asarray(x, float), 1.0 / fs)


def motion(x: np.ndarray, fs: float, recorded: str = "velocity", f_hp: float | None = 0.1) -> dict:
    """Return {'acceleration', 'velocity', 'displacement'} from a trace of the recorded quantity."""
    x = _highpass(x, fs, f_hp)
    if recorded == "acceleration":
        a = x
        v = _integrate(a, fs, f_hp)
        d = _integrate(v, fs, f_hp)
    elif recorded == "velocity":
        v = x
        a = _diff(v, fs)
        d = _integrate(v, fs, f_hp)
    elif recorded == "displacement":
        d = x
        v = _diff(d, fs)
        a = _diff(v, fs)
    else:
        raise ValueError(f"unknown quantity {recorded!r}")
    return {"acceleration": a, "velocity": v, "displacement": d}


def units(recorded: str, calibrated: bool) -> dict:
    """Axis units. Uncalibrated data stay in counts (scaled by s^n)."""
    if calibrated:
        return {"acceleration": "m/s²", "velocity": "m/s", "displacement": "m"}
    p = QUANTITIES.index(recorded)
    lab = {0: "counts", 1: "counts·s", 2: "counts·s²", -1: "counts/s", -2: "counts/s²"}
    return {q: lab[i - p] for i, q in enumerate(QUANTITIES)}


# ---------------------------------------------------------------- horizontal combinations
def gm_by_angle(x: np.ndarray, y: np.ndarray, step_deg: float = 1.0) -> np.ndarray:
    """Geometric mean of the two rotated components' peaks, for each angle 0 <= theta < 90 deg
    (Boore, Watson-Lamprey & Abrahamson 2006). Same convention as get_gmrot_timeseries()."""
    n = min(len(x), len(y))
    x, y = np.asarray(x[:n], float), np.asarray(y[:n], float)
    out = []
    for ang in np.arange(0.0, 90.0, step_deg):
        th = np.deg2rad(ang)
        a1 = np.cos(th) * x + np.sin(th) * y
        a2 = -np.sin(th) * x + np.cos(th) * y
        out.append(np.sqrt(np.max(np.abs(a1)) * np.max(np.abs(a2))))
    return np.asarray(out)


def horizontal_measures(ns: dict, ew: dict, step_deg: float = 1.0) -> dict:
    """Horizontal PGA/PGV/PGD by three definitions.

    ns, ew: {'acceleration', 'velocity', 'displacement'} time series of the two horizontals.
    Returns {definition: {quantity: value}} plus the GMRotI50 angle.

    GMRotI50: one angle for all quantities, the one minimising the mean squared misfit
    (GM(theta)/GMRotD50 - 1)^2 (Boore et al. 2006). Boore et al. pick the angle across
    response-spectral periods; here it is picked across PGA, PGV and PGD.
    """
    gm_as, d50, curves = {}, {}, {}
    for q in QUANTITIES:
        gm_as[q] = float(np.sqrt(np.max(np.abs(ns[q])) * np.max(np.abs(ew[q]))))
        curves[q] = gm_by_angle(ns[q], ew[q], step_deg)
        d50[q] = float(np.percentile(curves[q], 50.0))
    penalty = sum((curves[q] / d50[q] - 1.0) ** 2 for q in QUANTITIES if d50[q] > 0) / len(QUANTITIES)
    k = int(np.argmin(penalty))
    i50 = {q: float(curves[q][k]) for q in QUANTITIES}
    return {"Geometric mean (as recorded)": gm_as, "GMRotD50": d50, "GMRotI50": i50,
            "_angle_deg": k * step_deg}
