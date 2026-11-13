# Validation against hvsrpy

Seismo Analytic's ambient-noise HVSR is compared with **hvsrpy 2.1** (Vantassel 2025, *Seismological Research
Letters* 96(4), 2671–2682, https://doi.org/10.1785/0220240395), an independent, widely used open-source code.
hvsrpy is GPL-licensed and only used here as an external reference; it is not part of Seismo Analytic.

Two data sets:

1. **Synthetic** records with a known resonance (`scripts/validate_hvsrpy.py`).
2. **Real, open data**: three ambient-noise records of station UT.STN11 from the CentrePort survey in Wellington,
   New Zealand (Cox & Vantassel 2018, DesignSafe-CI, https://doi.org/10.17603/DS24M6J)
   (`scripts/validate_centreport.py`). The script downloads the three files from hvsrpy's repository at a fixed
   commit and checks their SHA-256; the data are not stored in this repository.

Reproduce:

```bash
pip install hvsrpy ipython matplotlib
python scripts/validate_hvsrpy.py
python scripts/validate_centreport.py
```

## Set-up

Both codes: 100-s windows without overlap, linear detrend, 10 % Tukey taper, Konno–Ohmachi b = 40, the same 200
log-spaced frequencies (0.2–20 Hz), geometric-mean horizontal, lognormal statistics; once without window rejection
and once with the frequency-domain rejection of Cox et al. (2020), n = 2. Seismo Analytic's transient anti-trigger
is switched off so both codes start from the same windows.

The two codes differ in two processing choices, both of which Seismo Analytic offers as options (HVSR → Settings):

| Choice | hvsrpy | Seismo Analytic default | Seismo Analytic option |
|---|---|---|---|
| Order of combining E, N and smoothing | combine raw amplitudes → smooth | smooth E and N → combine (as Geopsy) | "Combine E, N before smoothing (hvsrpy order)" |
| FFT length of each window | zero-padded to a power of two ≥ 2¹⁵ | window length (no padding) | "Zero-pad the FFT … (as hvsrpy)" |

Seismo Analytic is run in three variants: **hvsrpy settings** (both options on), **combine → smooth without
padding**, and the **default**.

## Results

`hvsrpy_comparison.csv/.png` (synthetic, 4 records × 2 rejection cases) and `centreport_comparison.csv/.png`
(CentrePort, 3 records × 2 rejection cases). Differences are Seismo Analytic relative to hvsrpy.

| | Synthetic: hvsrpy settings | CentrePort: hvsrpy settings | CentrePort: default |
|---|---|---|---|
| Windows kept by Cox et al. (2020) rejection | identical in 8 / 8 cases | identical in 6 / 6 cases | identical in 4 / 6 |
| f0 of the mean curve | identical | identical in 5 / 6 (see below) | 0 to −4.5 % |
| Mean of the window f0 (Cox et al. 2020) | identical | ≤ 0.15 % | ≤ 4.3 % |
| A0 | −0.20 to −0.17 % | −0.46 to −0.07 % | +6.3 to +8.5 % |
| Mean curve, median difference (0.3–10 Hz) | 0.007 to 0.026 % | 0.04 to 0.06 % | 6.7 to 7.4 % |
| Mean curve, maximum difference (0.3–10 Hz) | 0.18 to 0.27 % | 0.22 to 0.53 % | 8.6 to 10.9 % |

* **With the same settings the two codes give the same result.** The windows rejected, f0 and the window f0
  statistics are identical or within 0.15 %, and the mean curves agree to a few hundredths of a per cent. A small
  constant offset of about −0.2 % in amplitude remains; hvsrpy's windows are one sample longer (10 001 vs 10 000
  samples), the most likely cause.
* **The one f0 difference (CentrePort A2_C150 with rejection: 0.731 vs 0.783 Hz) is a tie, not an error.** The
  mean curve has a flat top: its values at 0.731, 0.748, 0.765 and 0.783 Hz differ by less than 0.3 %, and the two
  codes' curves differ by about 0.3 % there, so the highest grid point falls on a different side of the plateau.
  The mean of the window f0, which Cox et al. (2020) recommend as the f0 estimate, agrees: 0.7485 vs 0.7497 Hz,
  σ_ln 0.0833 vs 0.0837. Report f0 from the window statistics when the peak is broad.
* **FFT zero-padding** interpolates the spectrum; it adds no information but changes which values the
  Konno–Ohmachi window averages. Single-window curves then differ by 1–2 % (up to ~11 % at one frequency of one
  window), mean curves by 0.2–0.6 %. When a window has two peaks of nearly equal height, this can change which one
  is its f0, and so which windows the Cox et al. (2020) rejection removes (e.g. 28 vs 31 of 36 windows for A2_C150
  without padding). Neither choice is wrong; padding makes the per-window f0 slightly more stable.
* **The ~7 % offset of the default order is statistics, not a code difference.** For random noise the
  amplitudes are Rayleigh-distributed and E[√(A_E·A_N)] / E[A] = 2^0.5·Γ(1.25)² / √(π/2) ≈ 0.927 (unit test
  `test_combine_before_smoothing_order`). Away from the resonance the default order gives 1.00–1.02 on the synthetic
  records, against a true value of 1; combine → smooth gives 0.93–0.95. Albarello & Lunedei (2013, GJI 194,
  936–951) discuss related biases of H/V estimators. On CentrePort both orders give the same f0.

Next: Geopsy on the same CentrePort records, and earthquake H/V inversion against measured Vs profiles (KiK-net).
