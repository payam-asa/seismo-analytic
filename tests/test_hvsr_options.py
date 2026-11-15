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


def test_combine_before_smoothing_order(rec):
    """Combine-then-smooth (hvsrpy order) reads lower than smooth-then-combine on random noise: for Rayleigh
    amplitudes E[sqrt(A_E A_N)] / E[A] = Γ(1.25)² · 2^0.5 / sqrt(π/2) ≈ 0.927."""
    from math import gamma, pi, sqrt
    cfg = replace(CFG, combine_before_smoothing=True)
    a = np.nanmedian(mhvsr_curves(rec.data, rec.fs, CFG)[0], axis=0)
    b = np.nanmedian(mhvsr_curves(rec.data, rec.fs, cfg)[0], axis=0)
    far = (CFG.grid > 4) & np.isfinite(a)
    ratio = np.median(b[far] / a[far])
    assert ratio == pytest.approx(gamma(1.25) ** 2 * sqrt(2) / sqrt(pi / 2), rel=0.02)


def test_geopsy_hv_export(rec):
    from seismoanalytic.hvsr import geopsy_hv_text
    s, d = site_stats(mhvsr_curves(rec.data, rec.fs, CFG)[0], CFG.noise_win_s, CFG)
    txt = geopsy_hv_text(s, d, "MHVSR")
    head = [ln for ln in txt.splitlines() if ln.startswith("#")]
    rows = np.array([[float(x) for x in ln.split("\t")] for ln in txt.splitlines() if not ln.startswith("#")])
    assert head[0] == "# GEOPSY output version 1.1" and head[-1] == "# Frequency\tAverage\tMin\tMax"
    assert f"# Number of windows = {s['n_kept']}" in head
    assert float(head[2].split("\t")[1]) == pytest.approx(s["f0_Hz"], rel=1e-5)
    ok = np.isfinite(d["hv"])
    assert np.allclose(rows[:, 0], d["freqs"][ok], rtol=1e-5) and np.allclose(rows[:, 1], d["hv"][ok], rtol=1e-5)
    assert np.all(rows[:, 2] <= rows[:, 1]) and np.all(rows[:, 3] >= rows[:, 1])


def test_fft_padding_length_and_effect():
    """fft_pad: power of two >= 2**15 (as hvsrpy); mean H/V changes only slightly, f0 not at all."""
    from dataclasses import replace

    from seismoanalytic.hvsr import HVSRConfig, log_stats, mhvsr_curves, peak_summary
    from seismoanalytic.spectra import fft_length
    from seismoanalytic.synthetic import noise_with_resonance
    assert fft_length(10000, False) == 10000
    assert fft_length(10000, True) == 32768 and fft_length(40000, True) == 65536 and fft_length(32768, True) == 32768
    rec = noise_with_resonance(f0=2.0, a0=4.0, fs=100.0, duration_s=1200, seed=3)
    cfg = HVSRConfig(f_min=0.2, f_max=20.0, n_freq=150, ko_b=40.0, noise_win_s=60.0, anti_trigger="none")
    out = {}
    for pad in (False, True):
        c = replace(cfg, fft_pad=pad)
        curves = mhvsr_curves(rec.data, rec.fs, c)[0]
        mean = log_stats(curves, 1)[0]
        out[pad] = (mean, peak_summary(mean, c)["f0_Hz"])
    ok = np.isfinite(out[False][0]) & np.isfinite(out[True][0])
    assert np.median(np.abs(out[True][0][ok] / out[False][0][ok] - 1)) < 0.01
    assert abs(out[True][1] / out[False][1] - 1) < 0.03
