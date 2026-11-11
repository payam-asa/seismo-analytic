"""Known-answer tests for the diffuse-field H/V (Sánchez-Sesma et al. 2011) and the Voronoi-weighted spatial f0
statistics (after Cheng et al. 2021). Run: python -m pytest -q"""
import numpy as np
import pytest

from seismoanalytic.hvsr import HVSRConfig, diffuse_field_hv
from seismoanalytic.spatial import local_xy_km, spatial_f0, voronoi_weights
from seismoanalytic.spectra import ko_matrix
from seismoanalytic.synthetic import noise_with_resonance, resonance

CFG = HVSRConfig(f_min=0.2, f_max=10.0, n_freq=120)


@pytest.fixture(scope="module")
def rec():
    return noise_with_resonance(f0=1.0, a0=4.0, duration_s=1500, seed=5)


def test_diffuse_field_known_answer(rec):
    """E and N amplified by r(f), Z white: H/V_DF = sqrt(2) * sqrt(KO-smoothed r^2)."""
    d = diffuse_field_hv([(rec.data, rec.fs)], CFG)
    n_win = int(CFG.noise_win_s * rec.fs)
    W, nb = ko_matrix(n_win, 1 / rec.fs, CFG.grid, CFG.ko_b)
    r = resonance(np.fft.rfftfreq(n_win, 1 / rec.fs)[1:nb + 1], 1.0, 4.0)
    expect = np.sqrt(2 * (W @ r ** 2))
    k = np.argmin(abs(CFG.grid - 1.0))
    assert d["f0_Hz"] == pytest.approx(1.0, rel=0.05)
    assert d["hv"][k] == pytest.approx(expect[k], rel=0.15)
    far = (CFG.grid > 4) & np.isfinite(d["hv"])
    assert np.nanmedian(d["hv"][far]) == pytest.approx(np.sqrt(2), rel=0.1)
    assert d["n_windows"] == d["curves"].shape[0] > 5


def test_diffuse_field_pools_records(rec):
    one = diffuse_field_hv([(rec.data, rec.fs)], CFG)
    two = diffuse_field_hv([(rec.data, rec.fs), (rec.data, rec.fs)], CFG)
    assert two["n_windows"] == 2 * one["n_windows"]
    ok = np.isfinite(one["hv"])
    assert np.allclose(one["hv"][ok], two["hv"][ok])
    assert diffuse_field_hv([], CFG) is None


def test_voronoi_weights_symmetric():
    w, pts, owner, poly = voronoi_weights(np.array([[0, 0], [1, 0], [0, 1], [1, 1]]))
    assert w.sum() == pytest.approx(1.0) and np.allclose(w, 0.25, atol=0.02)
    w2, *_ = voronoi_weights(np.array([[0, 0], [1, 0]]))
    assert np.allclose(w2, 0.5, atol=0.02)
    # collinear stations: a rectangle padded by 10 % of the length; cells end half-way between stations
    w3, *_ = voronoi_weights(np.array([[0, 0], [1, 0], [3, 0]]))
    assert np.allclose(w3, np.array([0.8, 1.5, 1.3]) / 3.6, atol=0.01)


def test_spatial_f0_mixture():
    s = spatial_f0([0.0, np.log(4.0)], [0.0, 0.0], [0.5, 0.5])
    assert s["f0_Hz"] == pytest.approx(2.0) and s["sigma_ln"] == pytest.approx(np.log(2.0))
    s = spatial_f0([np.log(2.0)] * 3, [0.2] * 3, [0.2, 0.3, 0.5])
    assert s["f0_Hz"] == pytest.approx(2.0) and s["sigma_ln"] == pytest.approx(0.2)
    d = spatial_f0([np.log(2.0)] * 3, [0.2] * 3, [0.2, 0.3, 0.5], statistical=False)
    assert d["sigma_ln"] == pytest.approx(0.0)
    s = spatial_f0([0.0, np.nan], [0.1, 0.1], [0.5, 0.5])
    assert s["n_stations"] == 1 and s["f0_Hz"] == pytest.approx(1.0)


def test_local_projection():
    xy = local_xy_km([13.0, 13.0], [100.0, 101.0])
    assert abs(xy[1, 0] - xy[0, 0]) == pytest.approx(111.19 * np.cos(np.deg2rad(13.0)), rel=1e-3)
