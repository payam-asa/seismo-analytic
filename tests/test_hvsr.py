"""Tests with known answers. Run: python -m pytest -q"""
import numpy as np
import pytest

from seismoanalytic.hvsr import (HVSRConfig, combine_h, ehvsr_curves, log_stats, mhvsr_curves, pick_f0,
                                 sesame_check, site_stats)
from seismoanalytic.io import read_text_columns
from seismoanalytic.processing import bandpass, hampel
from seismoanalytic.spectra import ko_matrix, log_grid
from seismoanalytic.synthetic import noise_with_resonance, resonance


def test_combine_h_modes():
    assert combine_h(3.0, 3.0, "geometric") == pytest.approx(3.0)
    assert combine_h(3.0, 3.0, "quadratic") == pytest.approx(3.0)
    assert combine_h(3.0, 3.0, "total") == pytest.approx(3.0 * np.sqrt(2))


def test_ko_rows_sum_to_one():
    W, nb = ko_matrix(5000, 0.01, log_grid(0.1, 20, 50), 20.0)
    assert np.allclose(W.sum(axis=1), 1.0)
    assert nb > 0


def test_identical_components_give_hv_one():
    rec = noise_with_resonance(f0=1.0, a0=1.0, duration_s=900, seed=1)   # a0 = 1: no resonance
    data = {"E": rec.data["Z"], "N": rec.data["Z"], "Z": rec.data["Z"]}
    cfg = HVSRConfig()
    curves, _ = mhvsr_curves(data, rec.fs, cfg)
    hv = np.array(curves)
    assert np.nanmax(np.abs(hv - 1.0)) < 1e-9


@pytest.mark.parametrize("f0,a0", [(1.0, 4.0), (0.3, 5.0), (5.0, 3.0)])
def test_mhvsr_recovers_known_resonance(f0, a0):
    rec = noise_with_resonance(f0=f0, a0=a0, duration_s=1800, seed=2)
    cfg = HVSRConfig()
    curves, _ = mhvsr_curves(rec.data, rec.fs, cfg)
    s, d = site_stats(curves, cfg.noise_win_s, cfg)
    # expected amplitude = the true resonance seen through the same Konno-Ohmachi smoothing
    n_win = int(cfg.noise_win_s * rec.fs)
    W, nb = ko_matrix(n_win, 1 / rec.fs, cfg.grid, cfg.ko_b)
    f_bins = np.fft.rfftfreq(n_win, 1 / rec.fs)[1:nb + 1]
    a_smooth = (W @ resonance(f_bins, f0, a0))[np.argmin(abs(cfg.grid - f0))]
    assert s["f0_Hz"] == pytest.approx(f0, rel=0.06)
    assert s["A0"] == pytest.approx(a_smooth, rel=0.15)
    assert s["clear_peak"] and s["reliable"]


def test_anti_trigger_rejects_transients():
    rec = noise_with_resonance(f0=1.0, a0=4.0, duration_s=1800, seed=3, transients=6)
    curves, n_rej = mhvsr_curves(rec.data, rec.fs, HVSRConfig())
    assert n_rej >= 4


def test_low_frequency_mask():
    rec = noise_with_resonance(duration_s=900, seed=4)
    cfg = HVSRConfig()
    curves, _ = mhvsr_curves(rec.data, rec.fs, cfg)
    g = cfg.grid
    assert np.isnan(np.array(curves)[:, g < cfg.noise_min_cycles / cfg.noise_win_s]).all()


def test_log_stats_is_geometric():
    c = np.array([[1.0, 2.0], [4.0, 8.0], [16.0, 32.0]])
    m, lo, hi, sd, n = log_stats(c, 3)
    assert m[0] == pytest.approx(4.0) and m[1] == pytest.approx(8.0)
    assert hi[0] / m[0] == pytest.approx(m[0] / lo[0])


def test_sesame_flat_curve_fails_clear_peak():
    cfg = HVSRConfig()
    flat = np.ones((20, cfg.n_freq))
    s, d = site_stats(flat, 100.0, cfg)
    assert not s["clear_peak"] and np.isnan(s["f0_Hz"])


def test_ehvsr_masks_low_snr():
    rng = np.random.default_rng(5)
    fs, n = 50.0, int(50 * 300)
    data = {c: 0.01 * rng.standard_normal(n) for c in "ENZ"}
    ts = 120.0
    i0 = int(ts * fs)
    for c in "ENZ":                                   # strong broadband S + coda after ts
        data[c][i0:] += rng.standard_normal(n - i0) * np.exp(-np.arange(n - i0) / (40 * fs))
    curves, info = ehvsr_curves(data, fs, tp=100.0, ts=ts, cfg=HVSRConfig())
    assert "S" in curves and "S_coda" in curves
    assert np.isfinite(curves["S"]).sum() > 50


def test_text_reader_with_time_column():
    t = np.arange(0, 10, 0.01)
    txt = "time,E,N,Z\n" + "\n".join(f"{a},{1},{2},{3}" for a in t)
    rec = read_text_columns(txt)
    assert rec.fs == pytest.approx(100.0) and rec.n == len(t)


def test_bandpass_and_hampel():
    fs = 100.0
    t = np.arange(0, 60, 1 / fs)
    x = np.sin(2 * np.pi * 2 * t) + np.sin(2 * np.pi * 30 * t)
    y = bandpass(x, fs, 0.5, 10.0)
    mid = slice(1000, -1000)
    assert np.std(y[mid] - np.sin(2 * np.pi * 2 * t)[mid]) < 0.05
    z = np.random.default_rng(0).standard_normal(200); z[100] = 100.0
    assert abs(hampel(z)[100]) < 5.0


def test_picker_on_synthetic_event():
    from seismoanalytic.picking import pick_ps
    rng = np.random.default_rng(7)
    fs, n = 100.0, 100 * 180
    t = np.arange(n) / fs
    data = {c: rng.standard_normal(n) for c in "ENZ"}
    burst = lambda t0, amp: amp * np.where(t >= t0, np.exp(-(t - t0) / 15.0), 0.0) * np.sin(2 * np.pi * 4 * t)  # noqa: E731
    data["Z"] += burst(40.0, 20.0)                      # P strongest on Z
    for c in "EN":
        data[c] += burst(40.0, 5.0) + burst(70.0, 60.0)  # S strongest on the horizontals
    p = pick_ps(data, fs)
    assert p.p == pytest.approx(40.0, abs=1.0)
    assert p.s == pytest.approx(70.0, abs=1.0)
    assert p.quality == "good"


def test_theoretical_times_offline():
    from seismoanalytic.picking import theoretical_ps
    tt = theoretical_ps("2020-01-01T00:00:00", "2020-01-01T00:00:10", 18.0, 98.0, 10.0, 21.0, 98.0)
    assert 300 < tt["dist_km"] < 340
    assert 10 + 35 < tt["P"] < 10 + 55 and tt["S"] > tt["P"]


def test_two_events_give_two_records():
    """E, N, Z of two events days apart must become two records, not one trace spanning the gap."""
    import io as _io
    from obspy import Stream, Trace, UTCDateTime
    from seismoanalytic.io import read_obspy_files
    files = []
    for k, t0 in enumerate([UTCDateTime("2020-02-28T18:12:55"), UTCDateTime("2026-08-05T00:11:56")]):
        for c in "ENZ":
            tr = Trace(np.random.default_rng(k).standard_normal(30000).astype("float32"),
                       header=dict(network="TM", station="CMAI", location="00", channel=f"HH{c}",
                                   sampling_rate=100.0, starttime=t0))
            buf = _io.BytesIO()
            Stream([tr]).write(buf, format="MSEED")
            files.append((f"ev{k}_{c}.mseed", buf.getvalue()))
    recs = read_obspy_files(files)
    assert len(recs) == 2
    assert all(r.n == 30000 for r in recs)
