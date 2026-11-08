"""Known-answer tests for the ground-motion side: calibration, A/V/D, response spectra, GMRot,
durations, energy and spectral smoothing. Run: python -m pytest -q"""
import numpy as np
import pytest
from scipy import signal

from seismoanalytic.intensity import (G, arias_buildup, bracketed_uniform, cav, gmrot, horizontal_spectra,
                                      response_spectra, significant_duration, spectrum_integral)
from seismoanalytic.motion import gm_by_angle, horizontal_measures, motion, units
from seismoanalytic.processing import process
from seismoanalytic.spectra import ko_smooth, smooth_spectrum

FS = 200.0
DT = 1.0 / FS


def _sine(f=2.0, amp=1.0, dur=10.0):
    t = np.arange(int(dur * FS)) * DT
    return t, amp * np.sin(2 * np.pi * f * t)


# ---------------------------------------------------------------- calibration and units
def test_calibration_divides_counts_by_factor():
    counts = {c: np.array([3e9, -6e9, 1.5e9]) for c in "ENZ"}
    out = process(counts, 100.0, calib=1.0 / 3e9, do_detrend=False)
    assert np.allclose(out["Z"], [1.0, -2.0, 0.5])


def test_units_labels():
    assert units("velocity", True)["acceleration"] == "m/s²"
    assert units("velocity", False) == {"acceleration": "counts/s", "velocity": "counts", "displacement": "counts·s"}
    assert units("acceleration", False)["displacement"] == "counts·s²"


# ---------------------------------------------------------------- acceleration / velocity / displacement
def _packet(f=2.0, dur=40.0):
    """Gaussian-enveloped cosine: starts and ends at rest, like an earthquake record."""
    t = np.arange(int(dur * FS)) * DT
    w, env = 2 * np.pi * f, np.exp(-((t - dur / 2) / 3.0) ** 2)
    x = env * np.cos(w * t)
    dx = env * (-w * np.sin(w * t)) + np.cos(w * t) * env * (-2 * (t - dur / 2) / 9.0)
    return t, x, dx


def test_motion_from_velocity_packet():
    t, v, dv = _packet()
    m = motion(v, FS, "velocity", f_hp=0.1)
    disp = np.concatenate(([0.0], np.cumsum((v[1:] + v[:-1]) / 2 * DT)))
    assert np.max(np.abs(m["velocity"])) == pytest.approx(np.max(np.abs(v)), rel=1e-2)
    assert np.max(np.abs(m["acceleration"])) == pytest.approx(np.max(np.abs(dv)), rel=1e-2)
    assert np.max(np.abs(m["displacement"])) == pytest.approx(np.max(np.abs(disp)), rel=2e-2)


def test_motion_from_acceleration_packet():
    t, a, _ = _packet()
    m = motion(a, FS, "acceleration", f_hp=0.1)
    vel = np.concatenate(([0.0], np.cumsum((a[1:] + a[:-1]) / 2 * DT)))
    assert np.max(np.abs(m["acceleration"])) == pytest.approx(np.max(np.abs(a)), rel=1e-2)
    assert np.max(np.abs(m["velocity"])) == pytest.approx(np.max(np.abs(vel)), rel=2e-2)


# ---------------------------------------------------------------- response spectra
def test_response_spectrum_matches_exact_sdof_solution():
    """Nigam-Jennings is exact for piecewise-linear input; scipy's lsim (linear interpolation) is too."""
    rng = np.random.default_rng(3)
    acc = signal.sosfiltfilt(signal.butter(4, 15.0, fs=FS, output="sos"), rng.standard_normal(4000))
    t = np.arange(len(acc)) * DT
    xi = 0.05
    periods = np.array([0.05, 0.2, 1.0, 3.0])
    rs = response_spectra(acc, DT, periods, xi)
    for j, T in enumerate(periods):
        wn = 2 * np.pi / T
        sys_ = signal.StateSpace([[0, 1], [-wn ** 2, -2 * xi * wn]], [[0], [-1]], [[1, 0], [0, 1]], [[0], [0]])
        _, y, _ = signal.lsim(sys_, acc, t)
        u, v = y[:, 0], y[:, 1]
        a_abs = -2 * xi * wn * v - wn ** 2 * u
        assert rs["SD"][j] == pytest.approx(np.abs(u).max(), rel=1e-4)
        assert rs["SV"][j] == pytest.approx(np.abs(v).max(), rel=1e-4)
        assert rs["SA"][j] == pytest.approx(np.abs(a_abs).max(), rel=1e-4)
        assert rs["PSA"][j] == pytest.approx(rs["SD"][j] * wn ** 2)


def test_short_period_sa_equals_pga():
    t, a = _sine(f=1.0, dur=10.0)
    rs = response_spectra(a, DT, np.array([0.01]), 0.05)
    assert rs["SA"][0] == pytest.approx(1.0, rel=1e-2)


# ---------------------------------------------------------------- horizontal combinations
def test_circular_motion_is_rotation_invariant():
    t = np.arange(int(20 * FS)) * DT
    x, y = np.cos(2 * np.pi * t), np.sin(2 * np.pi * t)
    assert np.allclose(gm_by_angle(x, y), 1.0, atol=1e-3)
    quantities = {"acceleration": x, "velocity": x, "displacement": x}
    hm = horizontal_measures(quantities, {"acceleration": y, "velocity": y, "displacement": y})
    for d in ("GMRotD50", "GMRotI50"):
        assert hm[d]["acceleration"] == pytest.approx(1.0, abs=1e-3)


def test_gmrot_spectra_rotation_invariant_and_equal_d50_i50():
    t = np.arange(int(20 * FS)) * DT
    env = np.exp(-((t - 10) / 3) ** 2)
    x, y = env * np.cos(2 * np.pi * 2 * t), env * np.sin(2 * np.pi * 2 * t)
    periods = np.array([0.1, 0.5, 2.0])
    hs = horizontal_spectra(x, y, DT, periods)
    assert np.allclose(hs["GMRotD50"]["SA"], hs["Geometric mean"]["SA"], rtol=2e-2)
    assert np.allclose(hs["GMRotD50"]["SA"], hs["GMRotI50"]["SA"], rtol=2e-2)


def test_gmrot_shape_error():
    with pytest.raises(ValueError):
        gmrot(np.zeros((10, 2)), np.zeros((11, 2)), np.array([0.1, 1.0]))


# ---------------------------------------------------------------- durations and energy
def test_arias_of_sine():
    t, a = _sine(f=2.0, amp=2.0, dur=10.0)
    ia = arias_buildup(a, DT)[-1]
    assert ia == pytest.approx(np.pi / (2 * G) * 2.0 ** 2 / 2 * 10.0, rel=1e-3)


def test_significant_duration_of_steady_sine():
    t, a = _sine(f=5.0, dur=20.0)
    d, t5, t95 = significant_duration(a, DT, 0.05, 0.95)
    assert d == pytest.approx(0.9 * 20.0, abs=0.1)
    assert t5 == pytest.approx(1.0, abs=0.1)


def test_bracketed_and_uniform_duration():
    a = np.zeros(1000)
    a[100], a[300], a[301] = 1.0, -1.0, 0.2
    br, un, tb0, tb1 = bracketed_uniform(a, 0.01, 0.5)
    assert br == pytest.approx(2.0)
    assert un == pytest.approx(0.02)
    assert bracketed_uniform(a, 0.01, 5.0)[0] == 0.0     # threshold never reached


def test_cav_of_sine():
    t, a = _sine(f=1.0, amp=3.0, dur=10.0)
    assert cav(a, DT) == pytest.approx(2 * 3.0 / np.pi * 10.0, rel=1e-3)
    assert cav(a, DT, threshold=10.0) == 0.0


def test_spectrum_integral_of_constant():
    p = np.logspace(-2, 1, 50)
    assert spectrum_integral(p, np.full(50, 2.0), 0.1, 2.5) == pytest.approx(2.0 * 2.4, rel=1e-6)
    assert np.isnan(spectrum_integral(p, np.ones(50), 0.001, 1.0))


# ---------------------------------------------------------------- spectral smoothing
@pytest.mark.parametrize("method,param", [("Konno–Ohmachi", 40.0), ("Parzen", 0.4), ("Moving average", 0.2),
                                          ("Hann window", 0.4), ("Fractional octave", 3.0)])
def test_smoothers_preserve_a_flat_spectrum(method, param):
    f = np.fft.rfftfreq(20000, DT)[1:]
    fo, ao = smooth_spectrum(f, np.full(len(f), 7.0), method, param, 100)
    assert np.allclose(ao, 7.0)
    assert fo[0] == pytest.approx(f[0]) and fo[-1] == pytest.approx(f[-1])


def test_ko_smooth_peak_stays_near_its_frequency():
    f = np.fft.rfftfreq(20000, DT)[1:]
    amp = 1.0 + 10.0 * np.exp(-0.5 * (np.log(f / 3.0) / 0.05) ** 2)
    fo, ao = ko_smooth(f, amp, 40.0, 400)
    assert fo[np.argmax(ao)] == pytest.approx(3.0, rel=0.03)
