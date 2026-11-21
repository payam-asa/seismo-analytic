# KiK-net validation protocol (fixed before the independent test)

Written on 20 Nov 2026, **before** any record of the test stations was downloaded. Nothing in this file is changed
after the test results are seen; any later change is a new, separately reported analysis.

## Purpose

The inversion method (earthquake H/V, joint surface + borehole, surface/borehole spectral ratio, 3/4/5-layer pooling,
Vs30 model error) was developed and calibrated on 12 KiK-net stations (AICH12, FKSH12, IBRH11, IBRH13, IBRH15,
IBRH16, IWTH14, IWTH18, SZOH35, SZOH42, TCGH14, TCGH16). This protocol tests it, unchanged, on stations that played no
part in developing it, against the Vs30 of their PS-logging profiles.

## 1. Stations

From the site database of Zhu et al. (2020) (doi 10.5880/GFZ.2.1.2020.006), with the rule of
`seismoanalytic.kiknet.select_kiknet_stations` (KiK-net, logged Vs30, no velocity inversion in the profile, borehole
>= 100 m, one significant H/V peak between 0.8 and 12 Hz with amplitude >= 3, >= 50 recordings; per NEHRP class the
stations with the most recordings), leaving out the 12 development stations:

    python scripts/select_kiknet_stations.py --db ~/kik_data/site_db.xlsx --out ~/kik_test --per-class 6 \
        --exclude ~/kik_data/stations.csv

(`--per-class` may be lowered before downloading starts, to limit the download work; the value used is recorded
below.) Stations whose records or soil-condition file cannot be obtained are reported as missing, not replaced.

## 2. Events per station (NIED "Download by Data Condition")

- Network KiK-net; date 2005/01/01 – 2026/11/18 (record time, JST)
- Max Acc 5 – 100 gal (enough signal; below the onset of nonlinear soil response)
- Magnitude 4.5 – 6.5; epicentral distance 0 – 150 km; depth: any
- Sort by Max Acc, largest first; take the first **15** records, skipping every record of **2011** (Tohoku sequence:
  overlapping aftershocks, contaminated pre-event noise, temporary nonlinear site changes). Fewer than 15 available:
  take all.
- No record is chosen or dropped by looking at the waveforms. Rejections happen only inside the script and are listed
  in `kiknet_events.csv` with their reason.

Same as for the 12 development stations (which used the first 10–15 records with this search).

## 3. Files

`~/kik_test/<STATION>/` with the NIED records (surface and borehole, as downloaded) and the NIED soil-condition file,
the same layout as `~/kik_data`. Zhu et al. (2020) earthquake H/V curves (for comparison only) in `~/kik_data/zhu_hvsr`
when available. NIED data and results stay outside the repository.

## 4. Frozen methods (run once each)

Joint (surface + borehole H/V, surface/borehole ratio), Vs30 model error 0.30:

    python scripts/validate_kiknet.py --data ~/kik_test --stations ~/kik_test/stations_joint.csv --sensor joint \
        --zhu ~/kik_data/zhu_hvsr --sbsr --layers 3,4,5 --accept-tol 0.1 --vs30-sigma 0.30 \
        --out ~/kik_test/results_joint

`stations_joint.csv` = the stations with a borehole at most 600 m deep (the model reaches about 420 m; a much deeper
borehole sensor sees structure the model cannot represent). Deeper ones are tested with the surface-only method only.

Surface only (as at stations without a borehole), all stations, Vs30 model error 0.40:

    python scripts/validate_kiknet.py --data ~/kik_test --stations ~/kik_test/stations.csv --sensor surface \
        --zhu ~/kik_data/zhu_hvsr --layers 3,4,5 --accept-tol 0.1 --vs30-sigma 0.40 \
        --out ~/kik_test/results_surface

Code version: the commit that adds this file (all later commits must not change these two results).

## 5. What is reported

For each method: median ratio inverted / logged Vs30, RMS ln-error, number of stations whose logged Vs30 lies inside
the 68 % (P16–P84) and 90 % (P5–P95) ranges (expected about 68 % and 90 % of the stations), same NEHRP class, mean
probability given to the logged class, and the per-event rejection counts. Results are reported as they come out,
including stations where the method fails.

## Pre-test check (done before any test data was downloaded)

Search size: three development stations (IBRH11, IBRH16, SZOH42), joint method, 3/4/5 layers, with 20,000 and 40,000
random models per parametrisation: median Vs30 209 -> 213, 397 -> 401, 273 -> 274 m/s (changes 0.4-1.9 %, far below
the Vs30 model error). The default of 20,000 is kept.

## Record

- Selection run 20 Nov 2026, before any test record was downloaded.
- Main selection: `--per-class 6` (command in section 1) -> 18 stations, 6 each of B, C, D; no class E station met
  the rules.
- Class E supplement (decided before downloading, because soft sites are the method's weak point and the target
  conditions in Thailand): same command with `--min-recordings 20 --min-a0 2 --f0-range 0.5 12`, output
  `~/kik_test_E`; ONLY its class E stations are added (IBRH07, SOYH02).
- Test stations (20), NEHRP class from the logged Vs30, borehole depth:
  - B: GNMH14 (200 m), TKYH13 (100), KNGH21 (210), YMTH03 (114), HDKH05 (100), AKTH05 (200)
  - C: IWTH27 (100), IWTH04 (106), TCGH13 (140), IBRH18 (504), FKSH17 (100), IWTH21 (100)
  - D: FKSH18 (100), FKSH14 (147), TCGH11 (200), KNGH10 (2000), IWTH08 (100), KSRH09 (100)
  - E: IBRH07 (1200), SOYH02 (100)
- Joint method: 18 stations (all except KNGH10 and IBRH07, boreholes > 600 m). Surface-only method: all 20.
- Download dates: 20-21 Nov 2026 (search end date 2026/11/18 for all stations).
- Stations with fewer than 15 records, or missing: AKTH05 11, SOYH02 3 (all records the search returned; SOYH02 kept,
  not replaced, as section 1 requires). No station missing. 284 records in total, none from 2011.
- Download check (before any run): 8 stations (TKYH13, KNGH21, IWTH27, FKSH14, TCGH11, KNGH10, IWTH08, IBRH07) had
  16 records, one more than the rule (a counting slip when ticking). The extra was identified by recomputing NIED's Max
  Acc (peak of the 3-component surface vector; reproduces the NIED list exactly, checked on GNMH14) and is the 16th
  largest at each station; it was moved out of `~/kik_test` before the runs. No record was chosen by its waveform.
- Five NIED soil files have `None` for the half-space below the borehole (HDKH05, IWTH08, IWTH21, SOYH02, YMTH03);
  the reader skips those rows and the logged profiles reach 98-112 m, so the logged Vs30 is fully measured.

## Results (run 21 Nov 2026, code efb6475, Payam's Mac, once each)

Reported as they came out. Ratio = inverted median / logged Vs30.

| | Joint (18 stations) | Surface only (20 stations) |
|---|---|---|
| Median ratio | 0.749 | 0.928 |
| RMS ln-error | 0.358 | 0.364 |
| Mean ln-error | -0.195 | +0.030 |
| Logged Vs30 inside P16-P84 (expected ~68 %) | 9 / 18 (50 %) | 17 / 20 (85 %) |
| Logged Vs30 inside P5-P95 (expected ~90 %) | 15 / 18 (83 %) | 19 / 20 (95 %) |
| Same NEHRP class | 8 / 18 | 10 / 20 |
| Mean P(logged class) | 0.46 | 0.43 |
| Median P5-P95 width (ln) | 1.00 | 1.38 |

Records used / rejected (late_pick, no_ps, short_noise, low_snr, fdwra):
- Joint: surface 223 used of 254 (8, 9, 1, 1, 12); borehole 229 (1, 9, 1, 0, 14); surface/borehole ratio 235
  (0, 17, 1, 1, 0).
- Surface only: 252 used of 284 (9, 9, 1, 1, 12).

Per station (logged NEHRP class, ratio joint / surface):
AKTH05 B 0.61 / 0.82; FKSH14 D 0.82 / 1.97; FKSH17 C 0.68 / 0.76; FKSH18 D 0.78 / 1.34; GNMH14 B 0.76 / 0.81;
HDKH05 B 0.74 / 0.77; IBRH07 E - / 1.14; IBRH18 C 0.64 / 0.79; IWTH04 C 0.70 / 0.83; IWTH08 D 0.84 / 1.05;
IWTH21 C 1.01 / 1.19; IWTH27 C 0.96 / 1.04; KNGH10 D - / 1.25; KNGH21 B 0.71 / 0.74; KSRH09 D 2.02 / 2.46;
SOYH02 E 1.29 / 1.62; TCGH11 D 1.10 / 1.48; TCGH13 C 0.56 / 0.73; TKYH13 B 0.70 / 0.69; YMTH03 B 0.70 / 0.67.

Findings (no method change follows from them inside this protocol):
- Joint: biased low on new stations (median 0.75) and its 0.30 model error is too narrow (50 % inside the 68 %
  range). The development result (0.92, 8/12) did not carry over.
- Surface only: nearly unbiased (median 0.93) and its 0.40 model error is, if anything, conservative (85 % / 95 %).
- Both methods underestimate stiff class B sites (all 6: joint 0.61-0.76, surface 0.67-0.82).
- Surface only overestimates three of the four softest sites (logged Vs30 < 250 m/s): KSRH09 2.46x, FKSH14 1.97x,
  SOYH02 1.62x (IBRH07 1.14x). This confirms on new stations the weak spot seen at SZOH42 and TCGH16 during
  development (thin soft surface layers). The joint method reduces it at FKSH14 (0.82) and SOYH02 (1.29), not at
  KSRH09 (2.02).
- f0 against Zhu et al. (2020): median difference 2.5 % (both runs); curves differ by a median 12.3 %.
- Printing error found in the run output: in the joint run the summary lines printed 1 for every "inside" count (two
  stations without a result turned the column into numpy booleans of object dtype, whose sum is a logical OR). The
  counts above are recomputed from `kiknet_vs30.csv`, which is correct; the surface-only printout was correct. The
  printing is fixed in a later commit with a test; no result changes.
