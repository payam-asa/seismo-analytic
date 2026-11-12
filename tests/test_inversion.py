"""Tests of the H/V inversion (Kawase et al. 2011 forward model, Table 1 of Pornsopin et al. 2024)."""
import copy
from dataclasses import replace

import numpy as np
import pytest

from seismoanalytic.inversion import (TABLE1_PORNSOPIN2024, InvConfig, envelope, forward_hv, group_for, nehrp,
                                      run_inversion, tf_vertical, unpack, vs30_of)

F = np.logspace(-1, np.log10(25), 300)


def _model(h, vs, vp, rho):
    return dict(h=np.array([h], float), vs=np.array([vs], float), vp=np.array([vp], float),
                rho=np.array([rho], float))


def test_uniform_half_space():
    """No contrast: surface motion = 2 x incident at every frequency, so H/V = sqrt(Vp/Vs)."""
    cfg = InvConfig(damp_soil=0.0, damp_hs=0.0)
    m = _model([10, 20, 30], [400] * 4, [800] * 4, [2000] * 4)
    assert np.allclose(tf_vertical(m["h"], m["vs"], m["rho"], cfg.damp, F), 2.0)
    assert np.allclose(forward_hv(m, F, cfg), np.sqrt(2.0))


def test_layer_resonance_and_amplitude():
    """Soft layer (Vs 200 m/s, 25 m) on stiff rock: S resonance at Vs/(4H) = 2 Hz, undamped peak 2 x impedance."""
    cfg = InvConfig(damp_soil=0.0, damp_hs=0.0)
    m = _model([25, 0.001, 0.001], [200, 800, 800, 800], [400, 1600, 1600, 1600], [1800, 2200, 2200, 2200])
    ff = np.linspace(1.0, 3.0, 4001)
    tf = tf_vertical(m["h"], m["vs"], m["rho"], cfg.damp, ff)[0]
    assert ff[np.argmax(tf)] == pytest.approx(2.0, rel=1e-3)
    assert tf.max() == pytest.approx(2 * 2200 * 800 / (1800 * 200), rel=1e-3)
    hv = forward_hv(m, ff, cfg)[0]
    assert ff[np.argmax(hv)] == pytest.approx(2.0, rel=0.03)      # TF_P slope shifts the H/V peak slightly


def test_borehole_sensor_has_notch():
    """At depth z in a uniform medium the up- and down-going S waves cancel at f = Vs/(4z)."""
    cfg = InvConfig(damp_soil=0.0, damp_hs=0.0)
    m = _model([10, 20, 30], [400] * 4, [800] * 4, [2000] * 4)
    ff = np.linspace(2.0, 8.0, 3001)
    tf = tf_vertical(m["h"], m["vs"], m["rho"], cfg.damp, ff, z=20.0)[0]
    assert ff[np.argmin(tf)] == pytest.approx(400 / 80, rel=1e-3) and tf.min() < 1e-6


def test_vs30_and_classes():
    assert vs30_of(np.array([[10, 10, 10]]), np.array([[100, 200, 300, 900]]))[0] == pytest.approx(
        30 / (0.1 + 0.05 + 10 / 300))
    assert vs30_of(np.array([[40, 10, 10]]), np.array([[250, 1, 1, 1]]))[0] == pytest.approx(250)
    assert [nehrp(v) for v in (150, 200, 500, 1000, 2000)] == ["E", "D", "C", "B", "A"]
    assert [group_for(f) for f in (0.3, 0.5, 1.0, 5.0)] == ["<0.4", "0.4-0.65", "0.65-3.0", ">3.0"]


def test_unpack_respects_bounds():
    cfg = InvConfig()
    m = unpack(np.random.default_rng(0).random((500, 15)), cfg)
    b = cfg.bounds
    for j, (lo, hi) in enumerate(b["vs"]):
        assert np.all((m["vs"][:, j] >= lo) & (m["vs"][:, j] <= hi))
    ratio = m["vp"] / m["vs"]
    assert ratio.min() >= np.sqrt(1.6 / 0.6) - 1e-9 and ratio.max() <= np.sqrt(1.1 / 0.1) + 1e-9
    z, lo, hi = envelope(b, "vs")
    assert lo[0] == b["vs"][0][0] and hi[-1] == b["vs"][3][1]


def test_synthetic_inversion_recovers_vs30():
    """A model inside the 0.65-3.0 Hz group, 10 % noise: the true Vs30 lies inside the accepted range."""
    g = "0.65-3.0"
    cfg = InvConfig(bounds=copy.deepcopy(TABLE1_PORNSOPIN2024[g]), n_random=8000, n_iter=8)
    rng = np.random.default_rng(42)
    for _ in range(1000):
        m = unpack(rng.random((1, 15)), cfg)
        hv = forward_hv(m, F, cfg)[0]
        if group_for(F[np.argmax(hv)]) == g:
            break
    obs = hv * np.exp(rng.normal(0, 0.10, len(F)))
    f0 = F[np.argmax(hv)]
    res = run_inversion(F, obs, np.full(len(F), 0.15), f0, cfg)
    truth = vs30_of(m["h"], m["vs"])[0]
    assert res["vs30_min"] <= truth <= res["vs30_max"]
    assert res["misfit_best"] < 1.5 and res["n_accepted"] >= cfg.min_accept
    assert abs(np.log(res["f0_best_model_Hz"] / f0)) < np.log(1.15)
    assert sum(res["nehrp_share"].values()) == pytest.approx(1.0)
