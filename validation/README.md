# Validation against hvsrpy

Seismo Analytic's ambient-noise HVSR was compared with **hvsrpy 2.1** (Vantassel 2025, *Seismological Research
Letters* 96(4), 2671–2682, https://doi.org/10.1785/0220240395), an independent, widely used open-source code.
hvsrpy is GPL-licensed and only used here as an external reference; it is not part of Seismo Analytic.

Reproduce: `pip install hvsrpy ipython` and run `python scripts/validate_hvsrpy.py`
(or `python scripts/validate_hvsrpy.py E.mseed N.mseed Z.mseed --label STATION` for a real record).

## Set-up

Four synthetic 60-min records at 100 Hz with a known resonance (f0 = 0.5, 1, 3, 8 Hz; A0 = 3–5) and white noise
elsewhere, so the true H/V away from the peak is exactly 1. Both codes: 100-s windows without overlap, linear
detrend, 10 % Tukey taper, Konno–Ohmachi b = 40, the same 200 log-spaced frequencies (0.2–20 Hz), geometric-mean
horizontal, lognormal statistics; once without window rejection and once with Cox et al. (2020), n = 2.
Seismo Analytic's transient anti-trigger was switched off so both codes use the same windows.

## Results (`hvsrpy_comparison.csv`, `hvsrpy_comparison.png`)

The codes differ in one processing choice: hvsrpy combines the raw E and N amplitude spectra and then smooths
(combine → smooth); Seismo Analytic by default smooths E and N and then combines (smooth → combine), as Geopsy
does. Seismo Analytic offers both (HVSR settings: "Combine E, N before smoothing (hvsrpy order)").

| | Seismo Analytic, combine → smooth (= hvsrpy order) | Seismo Analytic default, smooth → combine |
|---|---|---|
| f0 difference to hvsrpy | -2.29 to 0.00 % | -2.29 to 0.00 % |
| A0 difference to hvsrpy | -1.57 to 2.40 % | 5.32 to 15.91 % |
| Mean curve, median difference (0.3–10 Hz) | 0.24 to 0.59 % | 7.43 to 8.01 % |
| Mean curve, maximum difference (0.3–10 Hz) | 1.69 to 3.99 % | 8.53 to 15.95 % |
| H/V level away from the peak (true value 1) | 0.92 to 0.95 (hvsrpy 0.93 to 0.95) | 1.00 to 1.02 |

* With the same processing order the two codes agree to a fraction of a per cent over the band; f0 is identical
  except one rejection case (0.5 Hz: one grid step). The remaining small differences come from details such as
  the Konno–Ohmachi normalisation near the band edges and how the peak of each window is located.
* The ~7.7 % offset between the two orders is not a code difference but statistics: for random noise the
  amplitudes are Rayleigh-distributed and E[√(A_E·A_N)] / E[A] = 2^0.5·Γ(1.25)² / √(π/2) ≈ 0.927 (unit test
  `test_combine_before_smoothing_order`). Away from the resonance, smooth → combine gives 1.00–1.02, combine →
  smooth 0.93–0.95, against a true value of 1. Albarello & Lunedei (2013, GJI 194, 936–951) discuss related
  biases of H/V estimators.
* With Cox et al. (2020) rejection the number of rejected windows can differ slightly (e.g. 26 vs 32 of 36 at
  0.5 Hz in the default order), because the per-window peak search is not identical.

Next: the same comparison on real TMD ambient-noise records, and against Geopsy.
