"""Ground-motion intensity measures from an acceleration time series.

Response spectra: Nigam & Jennings (1969) exact piecewise-linear recurrence, run as an IIR
filter per period (scipy.signal.lfilter), so long records are fast.
Durations: bracketed (Bolt 1973), uniform, significant (Trifunac & Brady 1975).
Energy: Arias (1970) intensity, CAV (EPRI 1988), CAV5 (Kramer & Mitchell 2006), RMS acceleration.
Spectrum intensities: Housner (1952) SI from PSV, ASI (Von Thun et al. 1988) from PSA.
Horizontal spectra: geometric mean, envelope, GMRotD50 and GMRotI50 (Boore et al. 2006).
"""
from __future__ import annotations

import numpy as np
from scipy import signal

G = 9.80665


def default_periods(t_min: float = 0.01, t_max: float = 10.0, n: int = 100) -> np.ndarray:
    return np.logspace(np.log10(t_min), np.log10(t_max), int(n))


# ---------------------------------------------------------------- Nigam-Jennings
def _nj_filters(T: float, dt: float, xi: float):
    """IIR coefficients (b_u, b_v, b_abs, a) of the Nigam-Jennings recurrence for one period.

    The recurrence  [u, v]_{i+1} = M [u, v]_i + N [p_i, p_{i+1}]  is a 2nd-order linear system;
    its transfer functions from p = -a_g to relative displacement u, relative velocity v and
    absolute acceleration (-2 xi wn v - wn^2 u) share the denominator a.
    """
    wn = 2.0 * np.pi / T
    wd = wn * np.sqrt(1.0 - xi ** 2)
    w2 = wn ** 2
    e = np.exp(-xi * wn * dt)
    s, c = np.sin(wd * dt), np.cos(wd * dt)
    r = np.sqrt(1.0 - xi ** 2)
    A = e * ((xi / r) * s + c)
    B = e * (s / wd)
    C = (1.0 / w2) * ((2.0 * xi) / (wn * dt) + e * ((((1.0 - 2.0 * xi ** 2) / (wd * dt)) - (xi / r)) * s
                                                   - (1.0 + (2.0 * xi) / (wn * dt)) * c))
    D = (1.0 / w2) * (1.0 - (2.0 * xi) / (wn * dt)
                      + e * (((2.0 * xi ** 2 - 1.0) / (wd * dt)) * s + (2.0 * xi / (wn * dt)) * c))
    Ap = -e * ((wn / r) * s)
    Bp = e * (c - (xi / r) * s)
    Cp = (1.0 / w2) * (-1.0 / dt + e * (((wn / r) + (xi / (dt * r))) * s + (1.0 / dt) * c))
    Dp = (1.0 / (w2 * dt)) * (1.0 - e * ((xi / r) * s + c))

    den = np.array([1.0, -(A + Bp), A * Bp - B * Ap])                     # z^2 - (A+Bp) z + det
    nu = np.array([D, C - D * Bp + B * Dp, B * Cp - C * Bp])
    nv = (np.polysub(np.polymul([1.0, -A], nu), np.polymul([D, C], den)) / B)[-3:]   # cubic term cancels
    na = -2.0 * xi * wn * nv - w2 * nu
    return nu, nv, na, den, wn, (C, D, Cp, Dp)


def response_spectra(acc: np.ndarray, dt: float, periods: np.ndarray, damping: float = 0.05,
                     keep_abs_history: bool = False) -> dict:
    """SD, SV, SA (true peaks) and PSV, PSA for every period, 5 % damping by default.

    keep_abs_history=True also returns 'AbsAccelHistory' (n_samples, n_periods, float32),
    needed for GMRotD/GMRotI.
    """
    p = -np.asarray(acc, float)
    periods = np.asarray(periods, float)
    n, m = len(p), len(periods)
    sd, sv, sa, wns = np.empty(m), np.empty(m), np.empty(m), np.empty(m)
    hist = np.empty((n, m), np.float32) if keep_abs_history else None
    for j, T in enumerate(periods):
        nu, nv, na, den, wn, (C, D, Cp, Dp) = _nj_filters(T, dt, damping)
        # start from rest exactly like the loop version: y[0] = 0 and y[1] from the first step
        u1 = C * p[0] + D * p[1]
        v1 = Cp * p[0] + Dp * p[1]
        a1 = -2.0 * damping * wn * v1 - wn ** 2 * u1
        zi = lambda b, y1: np.array([-b[0] * p[0], y1 - b[0] * p[1] - b[1] * p[0]])  # noqa: E731
        u, _ = signal.lfilter(nu, den, p, zi=zi(nu, u1))
        v, _ = signal.lfilter(nv, den, p, zi=zi(nv, v1))
        aa, _ = signal.lfilter(na, den, p, zi=zi(na, a1))
        sd[j], sv[j], sa[j], wns[j] = np.abs(u).max(), np.abs(v).max(), np.abs(aa).max(), wn
        if keep_abs_history:
            hist[:, j] = aa
    out = {"Periods": periods, "SD": sd, "SV": sv, "SA": sa, "PSV": sd * wns, "PSA": sd * wns ** 2}
    if keep_abs_history:
        out["AbsAccelHistory"] = hist
    return out


# ---------------------------------------------------------------- horizontal spectra
def gmrot(hist_x: np.ndarray, hist_y: np.ndarray, periods: np.ndarray, percentile: float = 50.0,
          n_angles: int = 180, period_range: tuple | None = None, block: int = 15):
    """GMRotDpp and GMRotIpp (Boore, Watson-Lamprey & Abrahamson 2006) from the absolute-acceleration
    histories of two horizontal components (same as the notebook's get_gmrot).
    Returns gmrotd, gmroti, best_angle_deg, gm (n_angles, n_periods)."""
    if hist_x.shape != hist_y.shape:
        raise ValueError(f"histories differ in shape: {hist_x.shape} vs {hist_y.shape}")
    n_periods = hist_x.shape[1]
    thetas = np.radians(np.arange(n_angles) * 180.0 / n_angles)
    cs, sn = np.cos(thetas)[:, None], np.sin(thetas)[:, None]
    sa1 = np.zeros((n_angles, n_periods))
    for j in range(n_periods):
        X, Y = hist_x[:, j].astype(float), hist_y[:, j].astype(float)
        for k in range(0, n_angles, block):
            rot = cs[k:k + block] * X + sn[k:k + block] * Y
            sa1[k:k + block, j] = np.maximum(rot.max(axis=1), -rot.min(axis=1))
    sa2 = np.roll(sa1, -n_angles // 2, axis=0)            # orthogonal component = theta + 90 deg
    gm = np.sqrt(sa1 * sa2)
    gmrotd = np.percentile(gm, percentile, axis=0)
    sel = np.ones(n_periods, bool)
    if period_range is not None:
        sel = (periods >= period_range[0]) & (periods <= period_range[1])
    penalty = np.sum(((gm[:, sel] - gmrotd[sel]) / gmrotd[sel]) ** 2, axis=1)
    best = int(np.argmin(penalty))
    return gmrotd, gm[best], float(np.degrees(thetas[best])), gm


def horizontal_spectra(acc_ns: np.ndarray, acc_ew: np.ndarray, dt: float, periods: np.ndarray,
                       damping: float = 0.05, with_gmrot: bool = True) -> dict:
    """Spectra of both horizontals plus geometric mean, envelope and (optionally) GMRotD50/I50 of SA."""
    n = min(len(acc_ns), len(acc_ew))
    sN = response_spectra(acc_ns[:n], dt, periods, damping, keep_abs_history=with_gmrot)
    sE = response_spectra(acc_ew[:n], dt, periods, damping, keep_abs_history=with_gmrot)
    keys = ("SD", "SV", "SA", "PSV", "PSA")
    out = {"North-South": {k: sN[k] for k in keys}, "East-West": {k: sE[k] for k in keys},
           "Geometric mean": {k: np.sqrt(sN[k] * sE[k]) for k in keys},
           "Envelope": {k: np.maximum(sN[k], sE[k]) for k in keys}}
    if with_gmrot:
        d50, i50, ang, _ = gmrot(sN["AbsAccelHistory"], sE["AbsAccelHistory"], periods, 50.0)
        out["GMRotD50"], out["GMRotI50"], out["_angle_deg"] = {"SA": d50}, {"SA": i50}, ang
    return out


# ---------------------------------------------------------------- time-domain IMs
def arias_buildup(acc: np.ndarray, dt: float) -> np.ndarray:
    """Cumulative Arias intensity (m/s for acc in m/s^2), trapezoidal."""
    inc = (np.pi / (2 * G)) * np.asarray(acc, float) ** 2
    return np.concatenate(([0.0], np.cumsum((inc[1:] + inc[:-1]) / 2.0 * dt)))


def significant_duration(acc, dt, lo=0.05, hi=0.95):
    """Trifunac & Brady (1975): time between lo and hi of the Arias build-up. Returns (D, t_lo, t_hi)."""
    ia = arias_buildup(acc, dt)
    if ia[-1] <= 0:
        return 0.0, np.nan, np.nan
    frac, t = ia / ia[-1], np.arange(len(ia)) * dt
    t0, t1 = np.interp(lo, frac, t), np.interp(hi, frac, t)
    return t1 - t0, t0, t1


def bracketed_uniform(acc, dt, threshold):
    """Bracketed (Bolt 1973: first to last exceedance) and uniform (total time above) duration."""
    idx = np.where(np.abs(acc) >= threshold)[0]
    if len(idx) == 0:
        return 0.0, 0.0, np.nan, np.nan
    return (idx[-1] - idx[0]) * dt, len(idx) * dt, idx[0] * dt, idx[-1] * dt


def cav(acc, dt, threshold=None):
    """CAV (EPRI 1988); with threshold (m/s^2) -> CAV5-type: |a| integrated only where |a| >= threshold."""
    a = np.abs(np.asarray(acc, float))
    if threshold is None:
        return float(np.sum((a[1:] + a[:-1]) / 2.0 * dt))
    return float(np.sum(a[a >= threshold]) * dt)


def time_domain_ims(acc, dt, bracket_thr, cav_thr):
    acc = np.asarray(acc, float)
    d595, t5, t95 = significant_duration(acc, dt, 0.05, 0.95)
    d575, _, _ = significant_duration(acc, dt, 0.05, 0.75)
    br, un, tb0, tb1 = bracketed_uniform(acc, dt, bracket_thr)
    i0, i1 = (int(t5 / dt), int(t95 / dt) + 1) if np.isfinite(t5) else (0, len(acc))
    return {"Bracketed duration": br, "Uniform duration": un,
            "Significant duration D5-95": d595, "Significant duration D5-75": d575,
            "Arias intensity": float(arias_buildup(acc, dt)[-1]),
            "CAV": cav(acc, dt), "CAV5": cav(acc, dt, cav_thr),
            "Arms (whole record)": float(np.sqrt(np.mean(acc ** 2))),
            "Arms (D5-95 window)": float(np.sqrt(np.mean(acc[i0:i1] ** 2))) if i1 > i0 else np.nan,
            "_t5": t5, "_t95": t95, "_tb0": tb0, "_tb1": tb1}


# ---------------------------------------------------------------- spectrum intensities
def spectrum_integral(periods, values, t_min, t_max, n=400):
    """Integral of a spectrum over [t_min, t_max] s (log interpolation onto a fine grid)."""
    periods = np.asarray(periods, float)
    if t_min < periods.min() * 0.999 or t_max > periods.max() * 1.001:
        return np.nan
    tt = np.logspace(np.log10(t_min), np.log10(t_max), n)
    y = np.interp(np.log(tt), np.log(periods), np.asarray(values, float))
    return float(np.sum((y[1:] + y[:-1]) / 2.0 * np.diff(tt)))


def housner_si(periods, psv, t_min=0.1, t_max=2.5):
    return spectrum_integral(periods, psv, t_min, t_max)


def asi(periods, psa, t_min=0.1, t_max=0.5):
    return spectrum_integral(periods, psa, t_min, t_max)
