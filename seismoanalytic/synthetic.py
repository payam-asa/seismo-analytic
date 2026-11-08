"""Synthetic test records (clearly labelled as synthetic): ambient noise with a known H/V resonance."""
from __future__ import annotations

import numpy as np

from .io import Record


def resonance(f, f0: float, a0: float, q: float = 4.0):
    """Smooth amplification curve: 1 at low and high frequency, a0 at f0."""
    f = np.asarray(f, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = q * (f / f0 - f0 / np.where(f > 0, f, np.inf))
    return 1.0 + (a0 - 1.0) / (1.0 + x ** 2)


def noise_with_resonance(f0: float = 1.0, a0: float = 4.0, fs: float = 50.0, duration_s: float = 1800.0,
                         seed: int = 0, transients: int = 0) -> Record:
    """Independent white noise on E, N, Z; E and N shaped by `resonance(f0, a0)`. True H/V = resonance curve.
    `transients` adds that many short loud bursts (to exercise the anti-trigger)."""
    rng = np.random.default_rng(seed)
    n = int(fs * duration_s)
    f = np.fft.rfftfreq(n, 1 / fs)
    r = resonance(f, f0, a0)
    data = {}
    for c in "ENZ":
        X = np.fft.rfft(rng.standard_normal(n))
        if c in "EN":
            X *= r
        data[c] = np.fft.irfft(X, n)
    for _ in range(transients):
        i = rng.integers(0, n - int(2 * fs))
        for c in "ENZ":
            data[c][i:i + int(2 * fs)] += 30 * rng.standard_normal(int(2 * fs))
    return Record(data, fs, station="SYNTH", prefix="--", starttime="synthetic", source=["synthetic"])
