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
| Order of combining E, N and smoothing | combine raw amplitudes → smooth | smooth E and N → combine | "Combine E, N before smoothing (hvsrpy, Geopsy order)" |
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

## Geopsy (prepared, waiting for the Geopsy results)

`python scripts/validate_centreport.py --geopsy DIR` compares Seismo Analytic with Geopsy `.hv` results of the
same three records (Geopsy settings and file naming in the script's docstring). Geopsy 3 combines the horizontal
spectra before smoothing, like hvsrpy; Seismo Analytic is run with that order and with its default order. Geopsy's
5 % cosine taper equals a 10 % Tukey taper here. The app's HVSR tab can overlay any `.hv` file
("Reference curves to overlay").

## KiK-net: inverted Vs30 against PS logging

`scripts/validate_kiknet.py` inverts EHVSR curves of KiK-net stations (≥ 3 events each) and compares the Vs30
range with the Vs30 of each station's PS-logging profile; it also compares f0 with the theoretical H/V of the
logged profile. NIED's terms of use prohibit redistributing their data files (waveforms and hypocentre
information), so no NIED file is included here: users download the records from NIED themselves. The per-record
output files are written to `DATA/results` and `validation/kiknet_*` is git-ignored; summary statistics and
per-station Vs30 ratios are reported below and in `docs/kiknet_validation_protocol.md`, as in a paper. Data: NIED
(2019), https://doi.org/10.17598/NIED.0004.

**Stations.** `scripts/select_kiknet_stations.py` chooses them from the site database of Zhu et al. (2020)
(download it yourself; CC BY 4.0) by a fixed rule: KiK-net, logged Vs30, no Vs inversion in the profile, borehole
≥ 100 m, one significant earthquake-H/V peak between 0.8 and 12 Hz with A0 ≥ 3, ≥ 50 recordings; per NEHRP class
the three stations with the most recordings. With v1.0.0 of the database this gives

| NEHRP | Stations |
|---|---|
| B | IWTH18, TCGH14, IWTH14 |
| C | FKSH12, IBRH16, IBRH15 |
| D | IBRH11, TCGH16, IBRH13 |
| E | SZOH42, SZOH35, AICH12 (the only three class-E sites that pass) |

**Independent check.** With `--zhu DIR` (Zhu et al.'s `HVSR_D_KiK_<station>.txt` curves) the script also compares
our mean earthquake H/V and f0 with theirs (`f0_vs_zhu_pct`, `hv_vs_zhu_median_pct`), and `kiknet_hv.png` shows
our curve, the theoretical curve of the logged profile and Zhu et al.'s curve per station.

    python scripts/select_kiknet_stations.py --db ~/kik_data/site_db.xlsx --out ~/kik_data
    python scripts/validate_kiknet.py --data ~/kik_data --stations ~/kik_data/stations.csv --sensor joint --zhu ~/kik_data/zhu_hvsr

### Results on real data (development set, then a pre-registered test)

**Development (12 stations above, Nov 2026).** Real records exposed problems the synthetic test could not:
NIED header origin times are rounded to the whole minute, so theoretical P/S times were off by up to ±30 s (now P
is picked on the record with a causal filter and S = P + iasp91 S−P); a 40 m/s lower search limit biased Vs30 low
at sites with thin soft layers (back to 80 m/s); and the acceptance tolerance alone gave ranges much narrower than
the real errors, because a 1-D model cannot represent non-1-D sites. The method therefore pools 3-, 4- and 5-layer
models and adds an explicit lognormal **Vs30 model error** (`--vs30-sigma`, `widen_vs30`): σ = 0.30 (ln units) with
surface + borehole H/V and the surface/borehole ratio (joint), σ = 0.40 with surface H/V only. These values were
chosen so that about 68 % of the 12 logged Vs30 values fall inside the P16–P84 range.

**Independent test (step 5, 20 new stations, 21 Nov 2026).** The method, the two commands and the event rule were
frozen and committed in [`docs/kiknet_validation_protocol.md`](../docs/kiknet_validation_protocol.md) **before** any
test record was downloaded. Twenty stations not used in development were chosen by the same rule (6 each of NEHRP
B, C, D, plus 2 class-E sites); 15 records per station (11 and 3 where fewer exist; 284 in total). Each command was
run once (code efb6475). Results as they came out (ratio = inverted median / logged Vs30):

| | Joint (18 stations, boreholes ≤ 600 m) | Surface H/V only (20 stations) | Expected |
|---|---|---|---|
| Median ratio | 0.749 | 0.928 | ≈ 1 |
| RMS ln-error | 0.358 | 0.364 | |
| Logged Vs30 inside P16–P84 | 9 / 18 (50 %) | 17 / 20 (85 %) | ≈ 68 % |
| Logged Vs30 inside P5–P95 | 15 / 18 (83 %) | 19 / 20 (95 %) | ≈ 90 % |
| Same NEHRP class | 8 / 18 | 10 / 20 | |
| Mean probability given to the logged class | 0.46 | 0.43 | |
| f0 against Zhu et al. (2020), median difference | 2.5 % | 2.5 % | |

What this shows:

- **Surface H/V only (the case of most stations, e.g. without a borehole) generalises:** nearly unbiased, and the
  σ = 0.40 ranges are honest to conservative. This is the recommended setting.
- **The joint method did not generalise:** on new stations it is biased low (−25 %) and its σ = 0.30 ranges are too
  narrow. Its development result (median 0.92, 8/12 inside P16–P84) came from tuning on 12 stations. It is kept as an
  option, with this result stated; any recalibration is a new method and needs new test stations.
- **Known weak spots:** stiff class-B sites are underestimated by both methods (all six, by about 20–40 %), and
  surface H/V overestimates very soft sites (three of the four sites with logged Vs30 < 250 m/s, by 1.6–2.5×): thin
  soft surface layers barely affect the surface H/V curve, while they control Vs30. Where a shallow profile is
  known (MASW, borehole), it should constrain the top layers.
- **Processing reproduces published curves:** f0 within 2.5 % (median) and curves within 12.3 % of Zhu et al.
- Logged-profile theoretical f0 differs from the observed f0 by a median 27–31 %: many sites are not 1-D.

Only summary statistics are given here (NIED data policy, see above); the full protocol and the record of the test
are in `docs/kiknet_validation_protocol.md`.

### Synthetic self-test

Two findings from the synthetic self-test (`--synthetic N`, stations with known profiles written as NIED files):

1. **The forward model must be smoothed like the data.** Comparing a Konno–Ohmachi-smoothed observed curve with
   an unsmoothed model peak made the inversion lower the impedance contrast and overestimate Vs30 (factor ~2 on
   the synthetic stations). The inversion now smooths the model with the observed curve's b (`InvConfig.ko_b`,
   set automatically in the app).
2. **A surface H/V curve cannot fix the absolute velocities.** Scaling every thickness and velocity by the same
   factor leaves f0 = Vs/4H, the impedance ratios and hence the whole surface H/V unchanged (unit test
   `test_surface_hv_is_scale_invariant_but_borehole_is_not`). With wide search limits the surface-only inversion
   gave Vs30 1.7× too high with a narrow, wrong range; Vs30 from surface H/V alone reflects the search limits.
   KiK-net's borehole sensor at a known depth breaks this: inverting the surface and borehole H/V **jointly**
   (`--sensor joint`, `run_inversion(..., extra=[...])`) recovered Vs30 within 0–9 % on four synthetic stations
   (NEHRP class right at 4/4; f0 within 6.5 %). The P16–P84 ranges are narrower than the actual errors: the
   acceptance rule gives conditional ranges, not full uncertainties.

References for this section: Zhu, C., Weatherill, G., Cotton, F., Pilz, M., Kwak, D. Y., Kawase, H. (2020). An
open-source site database of strong-motion stations in Japan: K-NET and KiK-net. V. v1.0.0. GFZ Data Services.
https://doi.org/10.5880/GFZ.2.1.2020.006. NIED (2019). NIED K-NET, KiK-net. https://doi.org/10.17598/NIED.0004.
