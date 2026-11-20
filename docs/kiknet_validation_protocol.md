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

    python scripts/validate_kiknet.py --data ~/kik_test --stations ~/kik_test/stations.csv --sensor joint \
        --zhu ~/kik_data/zhu_hvsr --sbsr --layers 3,4,5 --accept-tol 0.1 --vs30-sigma 0.30 \
        --out ~/kik_test/results_joint

Surface only (as at stations without a borehole), Vs30 model error 0.40:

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

- `--per-class` used: _(fill in before downloading)_
- Stations selected: _(paste the list printed by the selection command)_
- Download dates: _(fill in)_
