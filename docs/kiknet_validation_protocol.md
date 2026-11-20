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
- Download dates: _(fill in)_
- Stations with fewer than 15 records, or missing: _(fill in)_
