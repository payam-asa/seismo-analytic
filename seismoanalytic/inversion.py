"""Inversion of an H/V curve for a layered Vs profile and a Vs30 range (ported from the author's z03 notebook).

Forward model: diffuse-field theory for earthquake body waves (Kawase, Sánchez-Sesma & Matsushima 2011, BSSA
101(5), 2001-2014):  H/V(f) = sqrt(alpha_HS / beta_HS) |TF_S(f)| / |TF_P(f)|, with TF_S and TF_P the 1-D transfer
functions of vertically incident S and P waves (Thomson-Haskell, with damping) and alpha_HS, beta_HS the half-space
Vp and Vs. This is the theory of EARTHQUAKE H/V (S-wave windows). Ambient-noise H/V also contains surface waves, so
for an MHVSR curve only f0 (not the amplitude) is reliably fitted.

Parameter space: N layers over a half-space (N = len(bounds["h"]), 3 by default); thickness, Vs and density ranges
per f0 group from Table 1 of
Pornsopin et al. (2024, Prog. Appl. Sci. Technol. 14(1), 42-53; central plain of Thailand); Vp from Vs and a
Poisson ratio sampled per layer. Search: uniform random models, then a neighbourhood refinement whose parents are
drawn from all acceptable models, so the search spreads over the region of equally good models. Every model with
misfit <= max(accept_misfit, (1 + accept_tol) * best) is accepted; their Vs30 distribution is the Vs30 range.

Misfit: weighted RMS over frequency of (ln HV_obs - ln HV_mod) / sigma, sigma = sqrt(sigma_ln^2 + sigma_model^2)
(sigma_ln floored at sigma_floor; sigma_model = error of the 1-D forward model itself, e.g. at non-1-D sites); the
peak band [f0/2, 2 f0] counts peak_weight times. HVSR inversion is non-unique: report the range, not the best Vs30
alone. run_pooled() repeats the inversion for several parametrisations (e.g. 3, 4 and 5 layers) and pools the
accepted models of those that fit about as well as the best, so the range also covers the choice of layering.
"""
from __future__ import annotations

import copy
from functools import lru_cache
from dataclasses import dataclass, field, replace

import numpy as np

N_LAY = 3                                   # default number of layers above the half-space
N_PAR = N_LAY + 3 * (N_LAY + 1)             # h(3) + vs(4) + rho(4) + nu(4) = 15 for the default

# Table 1 of Pornsopin et al. (2024): per f0 group, 3 layers (thickness m) and 3 layers + half-space (Vs m/s,
# density kg/m3). Vp is not taken from the table: it follows from Vs and the Poisson ratio range 0.2-0.45.
TABLE1_PORNSOPIN2024 = {
    "<0.4":     {"h": [(10, 30), (20, 60), (30, 80)],
                 "vs": [(30, 400), (80, 500), (100, 600), (200, 800)],
                 "rho": [(900, 1800), (1200, 2000), (1500, 2500), (1500, 3000)]},
    "0.4-0.65": {"h": [(10, 30), (20, 60), (30, 80)],
                 "vs": [(50, 580), (120, 700), (150, 800), (300, 900)],
                 "rho": [(900, 2200), (1200, 2500), (1500, 2800), (1500, 3000)]},
    "0.65-3.0": {"h": [(10, 30), (20, 60), (30, 80)],
                 "vs": [(100, 650), (300, 760), (300, 900), (300, 1200)],
                 "rho": [(1000, 2500), (1200, 2500), (1500, 2800), (1500, 3000)]},
    ">3.0":     {"h": [(10, 30), (20, 60), (30, 80)],
                 "vs": [(150, 760), (400, 850), (420, 1200), (400, 1800)],
                 "rho": [(1000, 2600), (1200, 2700), (1500, 2800), (1500, 3000)]},
}
# NEHRP site classes by Vs30 (class F is defined by soil type, not by Vs30, so it is not assigned here)
NEHRP = [("E", 0, 180), ("D", 180, 360), ("C", 360, 760), ("B", 760, 1500), ("A", 1500, 1e9)]


def group_for(f0: float) -> str:
    if f0 < 0.4:
        return "<0.4"
    if f0 < 0.65:
        return "0.4-0.65"
    if f0 <= 3.0:
        return "0.65-3.0"
    return ">3.0"


def nehrp(v: float) -> str:
    return next(c for c, lo, hi in NEHRP if lo <= v < hi)


@dataclass
class InvConfig:
    bounds: dict = field(default_factory=lambda: copy.deepcopy(TABLE1_PORNSOPIN2024["0.65-3.0"]))
    fit_fmin: float = 0.2
    fit_fmax: float = 20.0
    sigma_floor: float = 0.10
    sigma_model: float = 0.0       # ln-error of the 1-D forward model, added in quadrature to the data sigma
    peak_weight: float = 4.0
    n_random: int = 20000
    n_iter: int = 15
    n_parents: int = 200
    n_child: int = 20
    step0: float = 0.08
    step1: float = 0.01
    accept_misfit: float = 1.0
    accept_tol: float = 0.10
    min_accept: int = 50
    damp_soil: float = 0.02
    damp_hs: float = 0.005
    nu_range: tuple = (0.20, 0.45)
    force_increasing_vs: bool = False
    sensor_z: float = 0.0          # sensor depth (m); 0 = surface. A borehole sensor sees down-going waves too.
    kind: str = "hv"               # curve fitted: "hv" = earthquake H/V at sensor_z; "sbsr" = surface / borehole
    #                                horizontal spectral ratio, with the borehole sensor at sensor_z
    ko_b: float = 0.0              # Konno-Ohmachi b with which the OBSERVED curve was smoothed; > 0 smooths the
    #                                forward model the same way before the misfit (else peaks are compared with
    #                                smoothed peaks: the inversion then lowers the impedance contrast, Vs30 too high)
    seed: int = 0

    @property
    def n_lay(self) -> int:
        """Layers above the half-space, from the bounds."""
        return len(self.bounds["h"])

    @property
    def n_par(self) -> int:
        return self.n_lay + 3 * (self.n_lay + 1)

    @property
    def damp(self) -> np.ndarray:
        return np.array([self.damp_soil] * self.n_lay + [self.damp_hs])


def _limits(cfg: InvConfig):
    b = cfg.bounds
    lo = np.array([r[0] for r in b["h"]] + [r[0] for r in b["vs"]] + [r[0] for r in b["rho"]]
                  + [cfg.nu_range[0]] * (cfg.n_lay + 1), float)
    hi = np.array([r[1] for r in b["h"]] + [r[1] for r in b["vs"]] + [r[1] for r in b["rho"]]
                  + [cfg.nu_range[1]] * (cfg.n_lay + 1), float)
    return lo, hi


def unpack(U: np.ndarray, cfg: InvConfig) -> dict:
    """Map unit-cube samples U (M, cfg.n_par) to layered models inside cfg.bounds."""
    lo, hi = _limits(cfg)
    P = lo + np.atleast_2d(U) * (hi - lo)
    n = cfg.n_lay
    h, vs, rho, nu = np.split(P, np.cumsum([n, n + 1, n + 1]), axis=1)
    vp = vs * np.sqrt((2 - 2 * nu) / (1 - 2 * nu))
    return dict(h=h, vs=vs, vp=vp, rho=rho, nu=nu)


def tf_vertical(h, v, rho, damp, f, z: float = 0.0) -> np.ndarray:
    """|motion at depth z / incident| for vertically incident plane waves on a layered half-space (z = 0: free
    surface). h (M, L-1), v and rho (M, L), damp (L,), f (F,) -> (M, F). Thomson-Haskell, v* = v (1 + i D)."""
    w = 2 * np.pi * np.asarray(f, float)[None, :]
    vc = v * (1 + 1j * damp[None, :])
    A = np.ones((v.shape[0], w.shape[1]), complex)
    B = np.ones_like(A)
    z_top = np.zeros(v.shape[0])
    u_z = np.zeros_like(A)
    for j in range(h.shape[1] + 1):
        k = w / vc[:, j, None]
        last = j == h.shape[1]
        inside = (z >= z_top) if last else (z >= z_top) & (z < z_top + h[:, j])
        zeta = (z - z_top)[:, None]
        u_z = np.where(inside[:, None], A * np.exp(1j * k * zeta) + B * np.exp(-1j * k * zeta), u_z)
        if last:
            break
        a = (rho[:, j] * vc[:, j] / (rho[:, j + 1] * vc[:, j + 1]))[:, None]
        e = np.exp(1j * k * h[:, j, None])
        A, B = 0.5 * (A * (1 + a) * e + B * (1 - a) / e), 0.5 * (A * (1 - a) * e + B * (1 + a) / e)
        z_top = z_top + h[:, j]
    return np.abs(u_z) / np.abs(A)


def forward_hv(m: dict, f, cfg: InvConfig) -> np.ndarray:
    """Theoretical earthquake H/V (Kawase et al. 2011) for a batch of models at frequencies f -> (M, F)."""
    tf_s = tf_vertical(m["h"], m["vs"], m["rho"], cfg.damp, f, cfg.sensor_z)
    tf_p = tf_vertical(m["h"], m["vp"], m["rho"], cfg.damp, f, cfg.sensor_z)
    return np.sqrt(m["vp"][:, -1] / m["vs"][:, -1])[:, None] * tf_s / tf_p


@lru_cache(maxsize=16)
def _ko_operator(f_key: tuple, b: float, per_decade: int = 80, ext: float = 1.8):
    """Konno-Ohmachi smoothing of a function sampled on a fine log grid onto the frequencies f_key. The observed
    spectra are smoothed over linearly spaced FFT bins, so each fine log-grid point is weighted by its frequency
    (bin density) as well as by the KO window [sin(b log10(f/fc)) / (b log10(f/fc))]^4."""
    f = np.asarray(f_key, float)
    n = int(np.ceil(per_decade * np.log10(f.max() * ext / (f.min() / ext)))) + 1
    ff = np.geomspace(f.min() / ext, f.max() * ext, n)
    x = b * np.log10(ff[None, :] / f[:, None])
    with np.errstate(divide="ignore", invalid="ignore"):
        W = np.where(np.abs(x) < 1e-9, 1.0, (np.sin(x) / x) ** 4) * ff[None, :]
    return ff, W / W.sum(axis=1, keepdims=True)


def model_hv(m: dict, f, cfg: InvConfig) -> np.ndarray:
    """Forward H/V as it would be OBSERVED: forward_hv() smoothed with the observed curve's Konno-Ohmachi b
    (cfg.ko_b > 0), assuming a source spectrum that is smooth within the smoothing window (then the ratio of
    smoothed spectra equals the smoothed ratio)."""
    f = np.asarray(f, float)
    if not cfg.ko_b or cfg.ko_b <= 0:
        return forward_hv(m, f, cfg)
    ff, W = _ko_operator(tuple(np.round(f, 10)), float(cfg.ko_b))
    return forward_hv(m, ff, cfg) @ W.T


def forward_sbsr(m: dict, f, cfg: InvConfig, smooth: bool = True) -> np.ndarray:
    """Surface-to-borehole spectral ratio of vertically incident S waves: |TF_S(0)| / |TF_S(z_b)| with the borehole
    sensor at cfg.sensor_z (Thomson-Haskell, as tf_vertical). Observed ratios are a smoothed surface spectrum over a
    smoothed borehole spectrum, so with cfg.ko_b > 0 the two transfer functions are smoothed separately (assuming a
    source spectrum that is smooth within the window) before dividing; the borehole notches (down-going waves)
    are then filled in as they are in the data. -> (M, F)"""
    f = np.asarray(f, float)
    if cfg.sensor_z <= 0:
        raise ValueError("surface/borehole ratio needs the borehole depth (cfg.sensor_z > 0)")
    if smooth and cfg.ko_b and cfg.ko_b > 0:
        ff, W = _ko_operator(tuple(np.round(f, 10)), float(cfg.ko_b))
    else:
        ff, W = f, None
    ts0 = tf_vertical(m["h"], m["vs"], m["rho"], cfg.damp, ff, 0.0)
    tsb = tf_vertical(m["h"], m["vs"], m["rho"], cfg.damp, ff, cfg.sensor_z)
    if W is not None:
        ts0, tsb = ts0 @ W.T, tsb @ W.T
    return ts0 / tsb


def model_curve(m: dict, f, cfg: InvConfig) -> np.ndarray:
    """The curve cfg.kind as it would be observed: H/V (model_hv) or surface/borehole ratio (forward_sbsr)."""
    return forward_sbsr(m, f, cfg) if cfg.kind == "sbsr" else model_hv(m, f, cfg)


def vs30_of(h: np.ndarray, vs: np.ndarray) -> np.ndarray:
    """Time-averaged Vs over the top 30 m (the half-space fills whatever is left)."""
    h = np.atleast_2d(h)
    vs = np.atleast_2d(vs)
    z_top = np.concatenate([np.zeros((len(h), 1)), np.cumsum(h, axis=1)], axis=1)
    z_bot = np.concatenate([np.cumsum(h, axis=1), np.full((len(h), 1), np.inf)], axis=1)
    thk = np.clip(np.minimum(z_bot, 30.0) - np.minimum(z_top, 30.0), 0, None)
    return 30.0 / (thk / vs).sum(axis=1)


def evaluate(U, f, ln_obs, w, wt, cfg: InvConfig, chunk: int = 10000) -> np.ndarray:
    """Misfit of every model in U: sqrt(sum(wt * ((ln mod - ln obs) * w)^2) / sum(wt))."""
    out = np.empty(len(U))
    for k in range(0, len(U), chunk):
        m = unpack(U[k:k + chunk], cfg)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            r = (np.log(model_curve(m, f, cfg)) - ln_obs[None, :]) * w[None, :]
        mis = np.sqrt((wt[None, :] * r ** 2).sum(axis=1) / wt.sum())
        if cfg.force_increasing_vs:
            mis[(np.diff(m["vs"], axis=1) < 0).any(axis=1)] = np.inf
        out[k:k + chunk] = np.where(np.isfinite(mis), mis, np.inf)
    return out


def accepted_set(mis: np.ndarray, cfg: InvConfig) -> np.ndarray:
    """Indices of the accepted models, best first."""
    order = np.argsort(mis)
    thr = max(cfg.accept_misfit, mis[order[0]] * (1 + cfg.accept_tol))
    return order[:max(int((mis <= thr).sum()), cfg.min_accept)]


def _observation(f, hv_obs, sigma_ln, f0: float, cfg: InvConfig) -> tuple:
    f, hv_obs = np.asarray(f, float), np.asarray(hv_obs, float)
    sd = np.maximum(np.nan_to_num(np.asarray(sigma_ln, float), nan=cfg.sigma_floor), cfg.sigma_floor)
    w = 1.0 / np.sqrt(sd ** 2 + cfg.sigma_model ** 2)
    wt = np.where((f >= f0 / 2) & (f <= 2 * f0), cfg.peak_weight, 1.0)
    return f, np.log(hv_obs), w, wt


def _joint_misfit(U, obs: list, cfgs: list) -> np.ndarray:
    """Misfit over several curves (e.g. surface and borehole H/V of one site): the weighted RMS over all their
    frequencies together, each curve with its own sensor depth and smoothing (its InvConfig)."""
    num, den = 0.0, 0.0
    for (f, ln_obs, w, wt), c in zip(obs, cfgs):
        m_ = evaluate(U, f, ln_obs, w, wt, c)
        num = num + m_ ** 2 * wt.sum()
        den += wt.sum()
    return np.sqrt(num / den)


def invert(f, hv_obs, sigma_ln, f0: float, cfg: InvConfig, progress=None, extra: list | None = None):
    """Random search + neighbourhood refinement. Returns all evaluated unit-cube models and their misfits.
    progress: optional callable(fraction) for a progress bar.
    extra: further curves of the same site fitted jointly, as a list of (f, hv, sigma_ln, f0, InvConfig) - e.g.
    the borehole H/V of a KiK-net station with its sensor depth, or its surface/borehole ratio (InvConfig.kind
    "sbsr"), which ties the travel time between the two sensors and so the depth of the velocity contrasts. A
    borehole curve fixes absolute velocities: a surface H/V alone is unchanged when all thicknesses and velocities
    are scaled by the same factor."""
    rng = np.random.default_rng(cfg.seed)
    obs = [_observation(f, hv_obs, sigma_ln, f0, cfg)]
    cfgs = [cfg]
    for fx, hx, sx, f0x, cx in extra or []:
        obs.append(_observation(fx, hx, sx, f0x, cx))
        cfgs.append(cx)
    if len(obs) == 1:
        fun = lambda U_: evaluate(U_, *obs[0], cfg)  # noqa: E731
    else:
        fun = lambda U_: _joint_misfit(U_, obs, cfgs)  # noqa: E731
    U = rng.random((cfg.n_random, cfg.n_par))
    allU, allM = [U], [fun(U)]
    for it, step in enumerate(np.geomspace(cfg.step0, cfg.step1, cfg.n_iter)):
        if progress:
            progress((it + 1) / (cfg.n_iter + 1))
        Ucat, Mcat = np.concatenate(allU), np.concatenate(allM)
        ok = accepted_set(Mcat, cfg)
        if len(ok) <= cfg.n_parents:                       # few acceptable models yet: refine the best ones
            par = Ucat[np.argsort(Mcat)[:cfg.n_parents]]
        else:                                              # many: spread over the whole acceptable region
            par = Ucat[rng.choice(ok, cfg.n_parents, replace=False)]
        kids = np.repeat(par, cfg.n_child, axis=0) + rng.normal(0, step, (len(par) * cfg.n_child, cfg.n_par))
        kids = np.clip(1 - np.abs(1 - np.abs(kids)), 0, 1)   # reflect back into [0, 1]
        allU.append(kids)
        allM.append(fun(kids))
    if progress:
        progress(1.0)
    return np.concatenate(allU), np.concatenate(allM)


def vs30_summary(v: np.ndarray) -> dict:
    """Percentiles, NEHRP class of the median and class shares of a set of Vs30 values."""
    v = np.asarray(v, float)
    p = np.percentile(v, [5, 16, 50, 84, 95])
    classes = sorted({nehrp(x) for x in v}, key="EDCBA".index)
    return dict(vs30_p05=p[0], vs30_p16=p[1], vs30_median=p[2], vs30_p84=p[3], vs30_p95=p[4],
                nehrp_median=nehrp(p[2]), nehrp_share={c: float(np.mean([nehrp(x) == c for x in v]))
                                                       for c in classes})


def widen_vs30(v, sigma: float, n: int = 20000, seed: int = 0) -> np.ndarray:
    """Vs30 samples of the inversion (v) times a lognormal model error exp(N(0, sigma)): the epistemic error of
    Vs30 from a 1-D inversion (non-1-D sites, layering, H/V theory), which the misfit of the curves cannot measure.
    sigma is calibrated on sites with measured Vs30 (12 KiK-net sites with PS logging, Nov 2026: 0.30 in ln units
    with surface + borehole H/V and surface/borehole ratio, 0.40 with surface H/V only; surface-only errors are
    heavy-tailed: RMS 0.21 at 10 sites, but 2-3x too high at two very soft sites with 50-80 m/s top layers)."""
    rng = np.random.default_rng(seed)
    v = np.asarray(v, float)
    return rng.choice(v, n, replace=True) * np.exp(rng.normal(0.0, sigma, n)) if sigma > 0 else v


def run_inversion(f, hv, sigma_ln, f0: float, cfg: InvConfig, progress=None, extra: list | None = None,
                  tols: tuple = ()) -> dict:
    """Invert the curve inside [fit_fmin, fit_fmax] and summarise. Returns models (accepted, best first), misfits,
    Vs30 percentiles, NEHRP classes, best-model f0 and the fitted band. extra: curves fitted jointly, see invert().
    tols: further acceptance tolerances to report (the acceptance is applied after the search, so this is free):
    vs30_by_tol[tol] = accepted Vs30 values and by_tol[tol] = vs30_summary of them, for calibrating accept_tol."""
    f, hv, sigma_ln = (np.asarray(x, float) for x in (f, hv, sigma_ln))
    sel = np.isfinite(hv) & (hv > 0) & (f >= cfg.fit_fmin) & (f <= cfg.fit_fmax)
    ex = []
    for fx, hx, sx, f0x, cx in extra or []:
        fx, hx, sx = (np.asarray(x, float) for x in (fx, hx, sx))
        k = np.isfinite(hx) & (hx > 0) & (fx >= cx.fit_fmin) & (fx <= cx.fit_fmax)
        ex.append((fx[k], hx[k], sx[k], f0x, cx))
    U, mis = invert(f[sel], hv[sel], sigma_ln[sel], f0, cfg, progress, ex)
    acc = accepted_set(mis, cfg)
    models = unpack(U, cfg)
    vs30 = vs30_of(models["h"], models["vs"])
    v_acc = vs30[acc]
    p = np.percentile(v_acc, [5, 16, 50, 84, 95])
    best = acc[0]
    with np.errstate(over="ignore", invalid="ignore"):
        hv_best = model_hv({k: v[[best]] for k, v in models.items()}, f[sel], cfg)[0]
    f0_mod = float(f[sel][np.argmax(hv_best)])
    classes = sorted({nehrp(v) for v in v_acc}, key="EDCBA".index)
    share = {c: float(np.mean([nehrp(v) == c for v in v_acc])) for c in classes}
    rnd = np.random.default_rng(0).choice(len(mis), min(len(mis), 20000), replace=False)
    by_v = {float(t): vs30[accepted_set(mis, replace(cfg, accept_tol=float(t)))] for t in tols}
    return dict(vs30_by_tol=by_v, by_tol={t: vs30_summary(v) for t, v in by_v.items()},models={k: v[acc] for k, v in models.items()}, misfit=mis[acc], vs30=v_acc,
                n_models=len(U), n_accepted=len(acc), misfit_best=float(mis[best]), vs30_best=float(vs30[best]),
                vs30_p05=p[0], vs30_p16=p[1], vs30_median=p[2], vs30_p84=p[3], vs30_p95=p[4],
                vs30_min=float(v_acc.min()), vs30_max=float(v_acc.max()), nehrp_median=nehrp(p[2]),
                nehrp_share=share, f0_best_model_Hz=f0_mod, f_fit=f[sel],
                cloud_vs30=vs30[rnd], cloud_misfit=mis[rnd])


def run_pooled(f, hv, sigma_ln, f0: float, cfgs: list, progress=None, extra: list | None = None,
               pool_tol: float = 0.25, n_draw: int = 4000, seed: int = 0, parallel: bool = True,
               tols: tuple = ()) -> dict:
    """run_inversion for several parametrisations (cfgs, e.g. 3, 4 and 5 layers: different bounds) and pool them.
    A parametrisation is kept when its best misfit is within (1 + pool_tol) of the best of all; the accepted models
    of the kept ones are pooled with EQUAL weight (n_draw Vs30 values drawn from each), so the Vs30 range also
    covers the choice of layering. extra curves are fitted jointly as in invert(); their own sensor depth, kind and
    smoothing are kept and the layering of each parametrisation is applied to them.
    Returns the run_inversion keys of the best parametrisation, with the Vs30 percentiles, NEHRP classes and shares
    replaced by the pooled ones, plus model_sets [(models, weight)] and runs (one summary per parametrisation).
    parallel: run the parametrisations in separate processes (they are independent); falls back to one by one."""
    from dataclasses import replace as _replace
    jobs = [(c, [(fx, hx, sx, f0x, _replace(c, sensor_z=cx.sensor_z, kind=cx.kind, ko_b=cx.ko_b,
                                            fit_fmin=cx.fit_fmin, fit_fmax=cx.fit_fmax))
                 for fx, hx, sx, f0x, cx in extra or []]) for c in cfgs]
    runs = None
    if parallel and len(cfgs) > 1 and progress is None:
        try:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=len(cfgs)) as ex_:
                futs = [ex_.submit(run_inversion, f, hv, sigma_ln, f0, c, None, ex, tols) for c, ex in jobs]
                runs = [fu.result() for fu in futs]
        except Exception:  # noqa: BLE001  (no process support, e.g. some notebooks / restricted hosts)
            runs = None
    if runs is None:
        runs = []
        for k, (c, ex) in enumerate(jobs):
            sub = (lambda x, k=k: progress((k + x) / len(cfgs))) if progress else None
            runs.append(run_inversion(f, hv, sigma_ln, f0, c, sub, ex, tols))
    best_mis = min(r["misfit_best"] for r in runs)
    keep = [r["misfit_best"] <= best_mis * (1 + pool_tol) for r in runs]
    rng = np.random.default_rng(seed)
    pooled = np.concatenate([rng.choice(r["vs30"], n_draw, replace=True) for r, k in zip(runs, keep) if k])
    ib = int(np.argmin([r["misfit_best"] for r in runs]))
    out = dict(runs[ib])
    pool_t = {t: np.concatenate([rng.choice(r["vs30_by_tol"][t], n_draw, replace=True)
                                 for r, k in zip(runs, keep) if k]) for t in runs[ib]["vs30_by_tol"]}
    out.update(vs30_by_tol=pool_t, by_tol={t: vs30_summary(v) for t, v in pool_t.items()})
    p = np.percentile(pooled, [5, 16, 50, 84, 95])
    classes = sorted({nehrp(v) for v in pooled}, key="EDCBA".index)
    out.update(vs30=pooled, vs30_p05=p[0], vs30_p16=p[1], vs30_median=p[2], vs30_p84=p[3], vs30_p95=p[4],
               vs30_min=float(pooled.min()), vs30_max=float(pooled.max()), nehrp_median=nehrp(p[2]),
               nehrp_share={c: float(np.mean([nehrp(v) == c for v in pooled])) for c in classes},
               n_accepted=int(sum(r["n_accepted"] for r, k in zip(runs, keep) if k)),
               model_sets=[(r["models"], 1.0 / sum(keep)) for r, k in zip(runs, keep) if k],
               runs=[dict(n_lay=c.n_lay, misfit_best=r["misfit_best"], vs30_median=r["vs30_median"],
                          vs30_p05=r["vs30_p05"], vs30_p95=r["vs30_p95"], n_accepted=r["n_accepted"], kept=k)
                     for c, r, k in zip(cfgs, runs, keep)],
               best_n_lay=cfgs[ib].n_lay)
    return out


def envelope(bounds: dict, key: str, nu_range=(0.2, 0.45), zmax: float = 200.0, dz: float = 0.5):
    """Lower / upper limit of Vs, Vp or density with depth, over all thicknesses allowed by the bounds (red lines)."""
    hmin = np.array([r[0] for r in bounds["h"]], float)
    hmax = np.array([r[1] for r in bounds["h"]], float)
    rg = bounds["vs"] if key in ("vs", "vp") else bounds["rho"]
    lo_i, hi_i = np.array([r[0] for r in rg], float), np.array([r[1] for r in rg], float)
    if key == "vp":
        r = lambda nu: np.sqrt((2 - 2 * nu) / (1 - 2 * nu))  # noqa: E731
        lo_i, hi_i = lo_i * r(nu_range[0]), hi_i * r(nu_range[1])
    top_min = np.concatenate([[0], np.cumsum(hmin)])
    bot_max = np.concatenate([np.cumsum(hmax), [np.inf]])
    z = np.arange(0, zmax + dz, dz)
    lo, hi = np.empty_like(z), np.empty_like(z)
    for k, zk in enumerate(z):
        ok = (zk >= top_min) & (zk < bot_max)
        lo[k], hi[k] = lo_i[ok].min(), hi_i[ok].max()
    return z, lo, hi


def step_profile(h, v, zmax: float):
    """Step-plot coordinates (values, depths) of one layered profile down to zmax."""
    z = np.concatenate([[0], np.repeat(np.cumsum(h), 2), [zmax]])
    return np.repeat(v, 2), z
