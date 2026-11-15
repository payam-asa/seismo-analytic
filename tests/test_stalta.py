"""STA/LTA anti-trigger (SESAME 2004; as Geopsy) and the window placement around transients."""
import numpy as np
import pytest

from seismoanalytic.hvsr import (HVSRConfig, mhvsr_curves, noise_window_starts, stalta_bad, stalta_ratio,
                                 stalta_windows)
from seismoanalytic.synthetic import noise_with_resonance

FS = 100.0


def _noise(seconds=600, seed=1):
    rng = np.random.default_rng(seed)
    return {c: rng.standard_normal(int(seconds * FS)) for c in "ENZ"}


def test_ratio_near_one_for_stationary_noise_and_nan_before_full_lta():
    r = stalta_ratio(_noise()["Z"], FS, 1.0, 30.0)
    assert np.isnan(r[:int(30 * FS) - 1]).all() and np.isfinite(r[int(30 * FS) - 1])
    ok = r[np.isfinite(r)]
    assert 0.6 < ok.min() and ok.max() < 1.6 and abs(np.median(ok) - 1) < 0.05


def test_burst_is_high_and_dropout_is_low():
    d = _noise()
    d["Z"][250 * 100:252 * 100] *= 20
    d["E"][420 * 100:440 * 100] = 0.0
    rz = stalta_ratio(d["Z"], FS, 1.0, 30.0)
    re_ = stalta_ratio(d["E"], FS, 1.0, 30.0)
    assert np.nanmax(rz[25000:25300]) > 5
    assert np.nanmin(re_[42200:44000]) < 0.05


def test_windows_avoid_bad_samples_and_respect_step():
    bad = np.zeros(1000, bool)
    bad[250:260] = True
    s = stalta_windows(bad, 100, 100)
    assert s == [0, 100, 260, 360, 460, 560, 660, 760, 860]
    assert all(not bad[x:x + 100].any() for x in s)
    assert stalta_windows(bad, 100, 50)[:6] == [0, 50, 100, 150, 260, 310]


def test_stalta_finds_dropout_that_rms_check_misses():
    d = _noise()
    d["E"][420 * 100:440 * 100] = 0.0           # 20-s drop-out on E
    win = 100 * 100
    for kind in ("rms", "stalta"):
        cfg = HVSRConfig(anti_trigger=kind, noise_win_s=100.0, noise_overlap=0.0, edge_s=0.0)
        starts, n_win, n_rej = noise_window_starts(d, FS, cfg)
        hits = [s for s in starts if s < 440 * 100 and s + win > 420 * 100]
        if kind == "rms":
            assert hits                               # the burst-only check keeps the window with the gap
        else:
            assert not hits and n_rej >= 1


def test_burst_costs_less_data_with_stalta():
    d = _noise(1200, seed=2)
    for t in (150, 470, 820):
        d["Z"][t * 100:(t + 2) * 100] *= 30
    n = {}
    for kind in ("rms", "stalta"):
        cfg = HVSRConfig(anti_trigger=kind, noise_win_s=100.0, noise_overlap=0.0, edge_s=0.0, lta_s=30.0)
        n[kind] = len(noise_window_starts(d, FS, cfg)[0])
    assert n["stalta"] >= n["rms"]


def test_filtered_copy_and_none_and_bad_name():
    d = _noise(300)
    cfg = HVSRConfig(anti_trigger="stalta", stalta_band=(0.5, 20.0))
    bad, ratios = stalta_bad(d, FS, 0, len(d["Z"]), cfg)
    assert set(ratios) == set("ENZ") and bad[int(40 * FS):].mean() < 0.01
    cfg = HVSRConfig(anti_trigger="none", noise_win_s=50.0, noise_overlap=0.0, edge_s=0.0)
    assert len(noise_window_starts(d, FS, cfg)[0]) == 6
    with pytest.raises(ValueError):
        noise_window_starts(d, FS, HVSRConfig(anti_trigger="sta"))


def test_hvsr_still_finds_f0_with_stalta():
    rec = noise_with_resonance(f0=2.0, a0=4.0, duration_s=1200, seed=5, transients=6)
    curves, n_rej = mhvsr_curves(rec.data, rec.fs, HVSRConfig(anti_trigger="stalta"))
    from seismoanalytic.hvsr import site_stats
    s, _ = site_stats(curves, 100.0, HVSRConfig())
    assert len(curves) >= 5 and n_rej >= 1
    assert s["f0_Hz"] == pytest.approx(2.0, rel=0.08)
