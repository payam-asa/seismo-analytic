# Changelog

## 0.2.0 (2026-12-07)

First public release.

- App, tabs 4 and 5: when KiK-net surface and borehole records are both uploaded, only the surface records are
  selected by default (a borehole H/V mixed into the same curve acts as outliers and flattens the peak).
- App, tab 4 earthquake mode: K-NET/KiK-net files are recognised and 'Min pre-P noise' 5 s / 'Pre-P noise ends
  before P' 1 s become the defaults (as in the command line); when no record passes, the message names the
  actual reason (e.g. pre-P noise too short) instead of asking to fill in P and S.
- App, tab 5: 'Curve to invert' no longer stays on 'Upload a curve' after tab 4 is switched to Earthquake (the
  choice remembered while no curve existed moves to the EHVSR curve once it appears).
- App: plots follow the app's mode: Streamlit's usual chart style in light mode; a white figure background in
  dark mode only, so the black and grey curves stay readable (`chart()` helper).
- App, tab 5 inversion: **validated method as the default** (3, 4 and 5 layers pooled, wide limits, Vs30 model
  error σ = 0.40, the setting tested on 20 KiK-net sites); custom limits (Thailand Table 1, wide 3/4/5-layer presets,
  own or MASW-constrained limits) as the second option, marked as not validated. Ranges shown as 68 % and 90 %
  with the model error, NEHRP class probabilities, the fit-only spread and the pooled layerings; downloads record
  the method and σ. Accepted-model tables and plots work for any number of layers.
- App: warnings from the KiK-net test: possibly soft site (68 % range reaching below 400 m/s: surface H/V
  overestimated 3 of 4 soft sites), stiff site (class B about 25 % low), borehole curve alone and ambient-noise
  curves not validated, custom limits not validated.
- App, tab 4 earthquake mode: per-event report of every record and window (used, or rejected with the reason:
  no P/S, short pre-P noise, short window, low SNR, FDWRA), with a CSV download.
- KiK-net step 5 (pre-registered test, 20 new stations, run once each on efb6475): surface-only median ratio 0.928,
  RMS ln-error 0.364, 17/20 inside P16-P84, 19/20 inside P5-P95, NEHRP 10/20; joint median 0.749, RMS 0.358,
  9/18 and 15/18, NEHRP 8/18. Surface-only with model error 0.40 is the recommended setting; the joint method was
  biased low on new stations. Results in `docs/kiknet_validation_protocol.md`, summary in `validation/README.md`
  and the README.
- `validate_kiknet.py`: summary counts were printed as 1 when some stations had no result (object column of numpy
  booleans summed as a logical OR); `count_true` fixes the printing only.
- Step 4b, surface-only benchmark (12 KiK-net sites, 3/4/5 layers): median ratio 1.04, RMS ln-error 0.43
  (0.21 without SZOH42 and TCGH16, whose thin 50-80 m/s top layers surface H/V cannot resolve: 3.1x and 2.1x too
  high); acceptance tolerance has no effect. Calibrated Vs30 model error 0.40 (10/12 inside 68 % and 90 %).
  Frozen for step 5: joint `--sensor joint --sbsr --layers 3,4,5 --vs30-sigma 0.30`; surface-only
  `--sensor surface --layers 3,4,5 --vs30-sigma 0.40`.
- `select_kiknet_stations.py --exclude FILE|LIST`: leave out the stations used to tune the method, for the
  independent KiK-net test set (step 5).
- Vs30 model error: `inversion.widen_vs30` multiplies the accepted Vs30 values by a lognormal error exp(N(0, s));
  `validate_kiknet.py --vs30-sigma S` reports percentiles, NEHRP class and probabilities including it (inversion-only
  values kept as `vs30_inv_*`). Calibration on the 12 KiK-net stations (step-4b run: 3/4/5 layers, SBSR, joint,
  tol 0.1): mean ln-error -0.03 (no bias), RMS 0.31; acceptance tolerance alone reaches only 7/12 inside P5-P95
  (tol 1.0); with s = 0.30: 8/12 inside the 68 % range and 10/12 inside the 90 % range (nominal 8 and 11).
  Frozen setting for the independent test on new stations (step 5): `--sbsr --layers 3,4,5 --accept-tol 0.1
  --vs30-sigma 0.30`.
- Step 4 follow-up after the first real run (20 Nov): the 40 m/s top-layer floor biased Vs30 low at most
  KiK-net stations (thin soft surface layers the curves hardly resolve) -> `wide_bounds` back to >= 80 m/s and
  >= 2 m for the top layer (deeper total thickness and 4/5-layer options kept). The model-error term barely widened
  the ranges because acceptance is relative to the best misfit, so the tolerance is now calibrated instead:
  `run_inversion(..., tols=...)` / `run_pooled(..., tols=...)` report the Vs30 range for several acceptance
  tolerances from the same search (`by_tol`, `vs30_by_tol`, `inversion.vs30_summary`);
  `validate_kiknet.py --accept-tol` and `--tols` print a coverage / width / class-probability table per tolerance.
- Inversion, step 4 of the KiK-net plan (honest uncertainty):
  - the number of layers follows the bounds (`InvConfig.n_lay = len(bounds["h"])`), no longer fixed at 3;
  - `InvConfig.sigma_model`: ln-error of the 1-D forward model added in quadrature to the data sigma;
  - `inversion.run_pooled`: inverts several parametrisations (e.g. 3, 4, 5 layers), keeps those whose best misfit
    is within 25 % of the best, and pools their accepted models with equal weight (Vs30 percentiles, NEHRP class
    shares, `model_sets`, per-parametrisation `runs`); parametrisations run in parallel processes;
  - `kiknet.wide_bounds(n)` for 3, 4, 5 layers: top layer down to 40 m/s, total thickness 330-420 m (deep KiK-net
    boreholes); `WIDE_BOUNDS = wide_bounds(3)`.
  - `validate_kiknet.py --layers 3,4,5 --sigma-model 0.2`; new columns `nehrp_probs`, `p_logged_class`,
    `layers_kept`, `best_n_lay`; summary adds the mean probability of the logged class and the P5-P95 width.
  - Synthetic (4 stations, joint + SBSR): RMS ln-error 0.087 -> 0.049, truth inside P5-P95 0/4 -> 4/4.
- **Fix: P/S times of K-NET/KiK-net records.** NIED file headers give the origin time to the whole minute, so
  iasp91 arrival times computed from it were off by up to about ±30 s (P predicted 0.4–27 s into records whose
  P is at about 15 s). Events were rejected for "short pre-P noise" or "low SNR" (the noise window held the
  P and S waves) and S windows of used events were misplaced. New `picking.record_arrivals` (used by
  `validate_kiknet.py` and `seismoanalytic hvsr --picks header|auto-or-header`): with a rounded origin, P is
  picked on the record and S = P + iasp91 S-P (independent of the origin time). `picking.origin_is_rounded`.
  The synthetic test stations now write minute-rounded origins like NIED.
- Fix: the automatic picker band-passes with a causal filter; the zero-phase filter spread energy ahead of the
  onset and picked P about 2 s early on clean onsets.
- KiK-net validation, step 3 of the outlier plan: `--sbsr` fits the surface/borehole horizontal spectral ratio
  together with the H/V curves. New `inversion.forward_sbsr` (|TF_S(0)| / |TF_S(z_b)|, each transfer function
  Konno-Ohmachi smoothed before dividing, as the observed ratio of smoothed spectra), `InvConfig.kind`
  ("hv" / "sbsr") and `hvsr.spectral_ratio` (horizontal spectra of two records in the same S window, each masked
  by its own SNR). Records are paired by start time; pairs appear in `kiknet_events.csv` as position `sbsr`;
  `kiknet_sbsr.png` shows observed, logged-profile and best-model ratios. `--increasing` accepts only models with
  Vs increasing with depth. Synthetic self-test (4 stations): RMS ln-error 0.114 -> 0.082, NEHRP 3/4 -> 4/4.
  The synthetic records now use the S transfer function for H and the P one for V, so both curves are exact.
- Per-event report: new reasons `late_start` (header P predicted before the record starts) and `late_pick`
  (automatic P pick in the last 40 % of the record, i.e. on noise); column `iasp91_note` says why the header
  times were not used. `scripts/plot_kiknet_event.py` plots one record with its P, S, noise and S windows.
- KiK-net validation: per-event rejection report. `validate_kiknet.py` now writes `kiknet_events.csv` (one row
  per record and sensor: magnitude, epicentral/hypocentral distance, P/S times and how they were found, pre-P noise
  and S-window lengths, valid band, the event's own f0/A0, and `status` = used or the reason it was dropped:
  no_ps, short_noise, short_window, low_snr, narrow_band, fdwra) and prints a count per station and sensor.
  `kiknet_vs30.csv` gains `n_kept` / `n_kept_borehole` (curves left after FDWRA, which removed outliers silently
  before) and `rej_<reason>` counts. Curves with 5–10 valid frequencies were reported as "no valid band"; they are
  now `narrow_band`.
- KiK-net validation: `scripts/select_kiknet_stations.py` chooses the stations from the Zhu et al. (2020) site
  database by a fixed rule (`kiknet.read_zhu_site_database`, `kiknet.select_kiknet_stations`);
  `validate_kiknet.py --zhu DIR` compares our earthquake H/V and f0 with Zhu et al.'s curves
  (`kiknet.read_zhu_hvsr`) and draws `kiknet_hv.png` (our curve, the logged profile's theoretical curve, Zhu et al.).
- Installable package with a command line: `pip install -e ".[all]"` (extras: app, plot, test, all) gives the
  `seismoanalytic` command (`app` starts the web app; `info` lists records; `hvsr` batch-processes folders:
  ambient noise or earthquakes, per station or per record, CSV / Geopsy .hv / PNG outputs, `summary.csv`,
  `settings_used.json`; `--settings` uses a settings file saved in the app). `python -m seismoanalytic` works too.
  The app moved to `seismoanalytic/webapp/app.py` so that it is part of the package; the root `app.py` starts it,
  so `streamlit run app.py` still works. Version is read from `seismoanalytic.__version__`.
- EHVSR: "Min pre-P noise (s)" is now a setting (app, `--noise-min`); triggered K-NET/KiK-net records start ~15 s
  before the trigger and were rejected by the fixed 20-s minimum. The message says what to change.
- CI installs the package as users do (`pip install -e ".[all]"`) and runs the command.
- K-NET / KiK-net files now load: channels NS/EW/UD (K-NET) and NS1/EW1/UD1 (KiK-net borehole) /
  NS2/EW2/UD2 (surface) were not recognised before. KiK-net surface and borehole sensors become separate records
  (`Record.position`), data are converted to m/s² with the file's scale factor, and the event/station header is
  kept in `Record.meta`.
- Inversion: the forward model is now smoothed with the observed curve's Konno–Ohmachi b before the misfit
  (`InvConfig.ko_b`, `inversion.model_hv`; app: "Smoothing of the observed curve", default from the source tab).
  Without it the smoothed observed peak was fitted by an unsmoothed model peak and Vs30 came out too high.
- Inversion: joint fit of several curves of one site (`run_inversion(..., extra=[...])`), e.g. surface and
  borehole H/V; the app's inversion caption now explains that surface H/V alone does not fix absolute velocities.
- Geopsy `.hv` reader (`hvsr.read_geopsy_hv`, also plain CSV curves) and `hvsr.compare_curves`; HVSR tab
  "Reference curves to overlay" with a difference table; `scripts/validate_centreport.py --geopsy DIR`.
- `seismoanalytic/kiknet.py` (PS-log reader, Vs30 from a profile, wide search limits, synthetic NIED writer) and
  `scripts/validate_kiknet.py` (surface / borehole / joint, f0 and Vs30 against PS logging, figures,
  `--synthetic N` self-test). `.gitignore` excludes NIED waveform files.
- STA/LTA anti-trigger for ambient noise (SESAME 2004, as Geopsy), now the default in the HVSR and
  diffuse-field tabs: trailing STA/LTA of the absolute amplitude (default 1 s / 30 s) must stay within
  0.2–2.5 on E, N and Z, optionally computed on a band-pass filtered copy; windows are placed in the clean
  stretches (`hvsr.stalta_ratio`, `stalta_bad`, `stalta_windows`, `noise_window_starts`; `HVSRConfig.anti_trigger`,
  `sta_s`, `lta_s`, `stalta_min`, `stalta_max`, `stalta_band`). Unlike the 1-s RMS check, it also finds
  drop-outs. The 1-s RMS check and "none" remain as options. New plot "Anti-trigger: where the windows are".
  Library default is now "stalta"; `scripts/validate_station.py` keeps "rms" to match the z05 notebook.
- Corrected: Geopsy 3 combines the horizontal spectra before smoothing (like hvsrpy), not after.
- Validation on open, real data: `scripts/validate_centreport.py` compares Seismo Analytic with hvsrpy 2.1 on three
  CentrePort (Wellington) ambient-noise records of Cox & Vantassel (2018), downloaded at run time and checked by
  SHA-256. `validation/README.md` rewritten with both data sets.
- HVSR option "Zero-pad the FFT of each window to a power of two ≥ 2¹⁵ (as hvsrpy)" (`HVSRConfig.fft_pad`,
  `spectra.fft_length`). With it and the hvsrpy order, Seismo Analytic reproduces hvsrpy: same rejected windows,
  same f0, mean curves within 0.01–0.06 % (median). Default unchanged (no padding).
- Sidebar "Settings file": save all processing, HVSR, diffuse-field and inversion settings (incl. the edited
  inversion search limits) to JSON and load them again (`seismoanalytic/settings.py`), so an analysis can be
  repeated exactly. Record-specific choices (shown record, picks, coordinates) are not saved.
- Misfit-vs-Vs30 plot: log axis labelled 1, 2, 3, 5, 10, 20, … in full.
- Tab 5: inversion of an H/V curve for a layered Vs profile and a Vs30 range (ported from the author's z03
  notebook): Kawase et al. (2011) earthquake H/V forward model with optional sensor depth; search limits by f0 group
  from Table 1 of Pornsopin et al. (2024), editable; random search + neighbourhood refinement; Vs30 percentiles
  (P5/P16/median/P84/P95) and NEHRP class shares of all accepted models; plots of the fit, Vs / Vp / density
  profiles coloured by Vs30 with the search limits, Vs30 histogram, misfit vs Vs30; CSV downloads. Input: any tab-4
  HVSR result (EHVSR preferred), the diffuse-field curve, or an uploaded CSV.
- New tab "5 · Diffuse field & inversion": diffuse-field H/V √((⟨P_E⟩+⟨P_N⟩)/⟨P_Z⟩) from window-averaged
  Konno–Ohmachi smoothed power spectra (Sánchez-Sesma et al. 2011), per-window spread, f0/A0, CSV, depth from
  Vs / (4 f0); placeholder for the planned Vs-profile inversion.
- HVSR: spatial HVSR for two or more stations: per-station f0, Voronoi cell area weights inside the buffered convex
  hull, area-weighted lognormal f0 (deterministic or statistical, after Cheng et al. 2021), map and CSV.
- HVSR: azimuthal results as heat map or 3D surface.
- Uploaded station-coordinate CSVs now fill the latitude/longitude boxes (also for theoretical P and S).
- Validation against hvsrpy 2.1 (scripts/validate_hvsrpy.py, validation/README.md): same processing order agrees to
  0.2–0.6 % (median) on four synthetic sites; default order is less biased away from the peak (1.00–1.02 vs 0.93–0.95).
- HVSR option "Combine E, N before smoothing (hvsrpy order)".
- Geopsy-style .hv export for every HVSR result.
- Input: SESAME ASCII (SAF) and PEER .AT2 readers (g → m/s², azimuth rotation to N/E, DWN flipped); records in
  physical units bypass the counts calibration. Upload label lists all formats (GCF, GSE2, K-NET, … via ObsPy).
- HVSR: horizontal combinations named after Albarello & Lunedei (2013): maximum horizontal value max(E, N) added;
  quadratic mean (= squared average) and vector summation (= total horizontal energy) labelled with both names.
- HVSR: RotDpp with adjustable azimuthal interval and percentile (50 = RotD50, 100 = RotD100); "rotd50" kept as alias.
- HVSR: choice of normal or lognormal statistics for the mean curve and for the f0 ± 1σ band.
- MHVSR: optional reference curve sqrt(<H²>/<V²>) from window-averaged powers (Albarello & Lunedei 2013, procedure a).
- HVSR: new horizontal combinations: arithmetic mean, RotD50 (median over azimuths 0–180°) and single azimuth.
- HVSR: azimuthal H/V for ambient noise: heat map of H/V against frequency and azimuth, f0 and A0 per
  azimuth, f0 statistics pooled over all azimuths, CSV downloads.
- HVSR plots: accepted and rejected curves, bold mean on top, dashed mean ×/÷ e^σ, peak of each accepted
  curve, peak of the mean (f0, A0), shaded band of the curves' f0 ± 1σ, secondary peak; legend beside the plot.
- HVSR: f0 of the individual curves also reported in period (T0) and as normal mean ± standard deviation.
- Tests for the new options (known-answer and app click-through); README install steps for Windows, macOS, Linux.

## 0.1.0 (2026-11-08)

- First version: Data, Ground motion, Fourier spectra and HVSR tabs; MIT licence; citation file.
