"""Known-answer tests for the horizontal combinations (arithmetic, RotD50, single azimuth), azimuthal HVSR and
the f0 / T0 statistics. Run: python -m pytest -q"""
from dataclasses import replace

import numpy as np
import pytest

from seismoanalytic.hvsr import (HVSRConfig, azimuthal_stats, combine_h, mhvsr_azimuthal, mhvsr_curves,
                                 site_stats)
from seismoanalytic.spectra import ko_matrix, log_grid, rotated_smoothed, smoothed_spectra
from seismoanalytic.synthetic import noise_with_resonance, resonance


def _directional_record(f0=1.0, a0=4.0, fs=50.0, minutes=20, seed=3):
    """E-W shaped by a resonance, N-S and Z plain white noise: a strongly directional site."""
    rng = np.random.default_rng(seed)
    n = int(fs * minutes * 60)
    f = np.fft.rfftfreq(n, 1 / fs)
    data = {c: rng.standard_normal(n) for c in "ENZ"}
    data["E"] = np.fft.irfft(np.fft.rfft(data["E"]) * resonance(f, f0, a0), n)
    return data, fs


def _smoothed_a0(cfg, fs, f0=1.0, a0=4.0):
    """The true resonance seen through the same Konno-Ohmachi smoothing as the H/V curves."""
    n_win = int(cfg.noise_win_s * fs)
    W, nb = ko_matrix(n_win, 1 / fs, cfg.grid, cfg.ko_b)
    f_bins = np.fft.rfftfreq(n_win, 1 / fs)[1:nb + 1]
    return (W @ resonance(f_bins, f0, a0))[np.argmin(abs(cfg.grid - f0))]


def test_arithmetic_combination():
    assert combine_h(3.0, 5.0, "arithmetic") == pytest.approx(4.0)


def test_rotated_spectrum_equals_component_spectrum():
    """Azimuth 0 deg is N-S and 90 deg is E-W, exactly (rotation is linear)."""
    data, fs = _directional_record(minutes=2)
    g = log_grid(0.2, 10, 60)
    seg = {c: v[:5000] for c, v in data.items()}
    s = smoothed_spectra(seg, 1 / fs, g)
    R = rotated_smoothed(seg["E"], seg["N"], 1 / fs, g, [0.0, 90.0])
    assert np.allclose(R[0], s["N"], rtol=1e-9)
    assert np.allclose(R[1], s["E"], rtol=1e-9)


def test_single_azimuth_sees_directional_resonance():
    data, fs = _directional_record()
    cfg = HVSRConfig(f_min=0.2, f_max=10.0, n_freq=120)
    hv_e = np.nanmean(mhvsr_curves(data, fs, replace(cfg, h_combine="azimuth", azimuth_deg=90.0))[0], axis=0)
    hv_n = np.nanmean(mhvsr_curves(data, fs, replace(cfg, h_combine="azimuth", azimuth_deg=0.0))[0], axis=0)
    k = np.argmin(abs(cfg.grid - 1.0))
    assert hv_e[k] == pytest.approx(_smoothed_a0(cfg, fs), rel=0.15)
    assert np.nanmax(hv_n) < 1.6                                   # N-S has no resonance


def test_rotd50_matches_geometric_on_isotropic_noise():
    rec = noise_with_resonance(f0=1.0, a0=4.0, duration_s=1200, seed=2)
    cfg = HVSRConfig(f_min=0.2, f_max=10.0, n_freq=120)
    g_ = np.nanmedian(mhvsr_curves(rec.data, rec.fs, cfg)[0], axis=0)
    r_ = np.nanmedian(mhvsr_curves(rec.data, rec.fs, replace(cfg, h_combine="rotd50"))[0], axis=0)
    k = np.argmin(abs(cfg.grid - 1.0))
    assert r_[k] == pytest.approx(g_[k], rel=0.1)


def test_azimuthal_hvsr_finds_direction():
    data, fs = _directional_record()
    cfg = HVSRConfig(f_min=0.2, f_max=10.0, n_freq=120)
    az, curves, n_rej = mhvsr_azimuthal(data, fs, cfg, step_deg=15.0)
    assert list(az) == list(np.arange(0, 180, 15.0))
    assert curves.shape[1:] == (len(az), len(cfg.grid)) and curves.shape[0] > 10
    st = azimuthal_stats(az, curves, cfg)
    rows = {r["azimuth_deg"]: r for r in st["table"]}
    assert rows[90.0]["f0_Hz"] == pytest.approx(1.0, rel=0.1)
    assert rows[90.0]["A0"] == pytest.approx(_smoothed_a0(cfg, fs), rel=0.15)
    assert not np.isfinite(rows[0.0]["f0_Hz"])                   # no clear peak along N-S
    assert st["f0_all"]["f0_lnmean_Hz"] == pytest.approx(1.0, rel=0.1)


def test_f0_statistics_in_frequency_and_period():
    rec = noise_with_resonance(f0=2.0, a0=5.0, duration_s=1200, seed=4)
    cfg = HVSRConfig(f_min=0.2, f_max=10.0, n_freq=150)
    s, _ = site_stats(mhvsr_curves(rec.data, rec.fs, cfg)[0], cfg.noise_win_s, cfg)
    assert s["T0_curves_lnmean_s"] == pytest.approx(1 / s["f0_curves_lnmean_Hz"])
    assert s["f0_curves_mean_Hz"] == pytest.approx(2.0, rel=0.1)
    assert 0 < s["f0_curves_std_Hz"] < 0.5
    assert s["T0_curves_mean_s"] == pytest.approx(0.5, rel=0.1)
