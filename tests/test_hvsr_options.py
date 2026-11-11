"""Known-answer tests for the horizontal combinations of Albarello & Lunedei (2013), RotDpp, the normal / lognormal
choices and the power-ratio H/V. Run: python -m pytest -q"""
from dataclasses import replace

import numpy as np
import pytest

from seismoanalytic.hvsr import (HVSRConfig, combine_h, curve_stats, f0_band, mhvsr_curves, power_ratio_hv,
                                 site_stats)
from seismoanalytic.spectra import ko_matrix
from seismoanalytic.synthetic import noise_with_resonance, resonance

CFG = HVSRConfig(f_min=0.2, f_max=10.0, n_freq=120)


@pytest.fixture(scope="module")
def rec():
    return noise_with_resonance(f0=1.0, a0=4.0, duration_s=1500, seed=5)


def test_paper_definitions():
    e, n = np.array([3.0, 1.0]), np.array([4.0, 2.0])
    assert np.allclose(combine_h(e, n, "arithmetic"), [3.5, 1.5])
    assert np.allclose(combine_h(e, n, "geometric"), np.sqrt(e * n))
    assert np.allclose(combine_h(e, n, "quadratic"), np.sqrt((e ** 2 + n ** 2) / 2))   # = squared average
    assert np.allclose(combine_h(e, n, "total"), [5.0, np.sqrt(5.0)])                   # = vector summation
    assert np.allclose(combine_h(e, n, "maximum"), [4.0, 2.0])


def test_rotdpp_percentiles(rec):
    c50 = np.nanmedian(mhvsr_curves(rec.data, rec.fs, replace(CFG, h_combine="rotdpp"))[0], axis=0)
    old = np.nanmedian(mhvsr_curves(rec.data, rec.fs, replace(CFG, h_combine="rotd50"))[0], axis=0)
    c100 = np.nanmedian(mhvsr_curves(rec.data, rec.fs, replace(CFG, h_combine="rotdpp", rot_percentile=100))[0],
                        axis=0)
    c0 = np.nanmedian(mhvsr_curves(rec.data, rec.fs, replace(CFG, h_combine="rotdpp", rot_percentile=0))[0], axis=0)
    ok = np.isfinite(c50)
    assert np.allclose(c50[ok], old[ok])                                   # RotD50 alias unchanged
    assert np.all(c100[ok] >= c50[ok] - 1e-12) and np.all(c0[ok] <= c50[ok] + 1e-12)


def test_maximum_is_at_least_every_mean(rec):
    curves = {m: np.nanmedian(mhvsr_curves(rec.data, rec.fs, replace(CFG, h_combine=m))[0], axis=0)
              for m in ("maximum", "quadratic", "arithmetic", "geometric")}
    ok = np.isfinite(curves["maximum"])
    for m in ("quadratic", "arithmetic", "geometric"):
        assert np.all(curves["maximum"][ok] >= curves[m][ok] - 1e-9)


def test_normal_and_lognormal_mean_curves():
    curves = np.array([[1.0, 2.0], [4.0, 8.0], [2.0, 4.0]])
    m, lo, hi, sd, n = curve_stats(curves, replace(CFG, curve_dist="normal"))
    assert np.allclose(m, curves.mean(axis=0)) and np.allclose(hi - m, curves.std(axis=0, ddof=1))
    m, lo, hi, sd, n = curve_stats(curves, CFG)
    assert np.allclose(m, np.exp(np.log(curves).mean(axis=0)))
    assert np.allclose(hi / m, m / lo)                                     # ×/÷ e^σ is symmetric in log


def test_f0_band():
    fn = np.array([0.8, 1.0, 1.25])
    c, lo, hi = f0_band(fn, "lognormal")
    assert c == pytest.approx(1.0) and lo * hi == pytest.approx(1.0)
    c, lo, hi = f0_band(fn, "normal")
    assert c == pytest.approx(fn.mean()) and hi - c == pytest.approx(fn.std(ddof=1))
    assert np.isnan(f0_band([1.0])[1])


def test_power_ratio_recovers_resonance(rec):
    power = {}
    curves, _ = mhvsr_curves(rec.data, rec.fs, CFG, power=power)
    pw = power_ratio_hv(power)
    assert power["n"] == len(curves)
    n_win = int(CFG.noise_win_s * rec.fs)
    W, nb = ko_matrix(n_win, 1 / rec.fs, CFG.grid, CFG.ko_b)
    a_smooth = (W @ resonance(np.fft.rfftfreq(n_win, 1 / rec.fs)[1:nb + 1], 1.0, 4.0))
    k = np.argmin(abs(CFG.grid - 1.0))
    assert pw[k] == pytest.approx(a_smooth[k], rel=0.15)
    far = (CFG.grid > 4) & np.isfinite(pw)
    assert np.nanmedian(pw[far]) == pytest.approx(1.0, rel=0.15)
    assert power_ratio_hv({}) is None


def test_site_stats_reports_choices(rec):
    cfg = replace(CFG, curve_dist="normal", f0_dist="normal")
    s, _ = site_stats(mhvsr_curves(rec.data, rec.fs, cfg)[0], cfg.noise_win_s, cfg)
    assert s["curve_dist"] == "normal" and s["f0_dist"] == "normal"
    c, lo, hi = s["f0_band_Hz"]
    assert c == pytest.approx(s["f0_curves_mean_Hz"]) and lo < c < hi
